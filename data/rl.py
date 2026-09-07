from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import random
import tempfile
from collections import Counter, deque
from pathlib import Path
from typing import Any, Iterable

import duckdb
import numpy as np
import pandas as pd
from datasets import Dataset, load_from_disk
from transformers import AutoTokenizer

from data.dataset import (
    TABLES,
    ParquetSink,
    check_users,
    context_paths,
    dataset_layout,
    features,
    load_users,
    row_for,
    run,
)
from training.datasets import read_interaction_table
from training.model import (
    interleave_gap_feedback_tokens,
    load_feedback_definition,
    load_feedback_sidecars,
    load_gap_definition,
    load_gap_sidecars,
)

SCHEMA_VERSION = 2
SUPPORTED_SCHEMA_VERSIONS = {1, 2}
UNIFORM_SELECTION_ALGORITHM = "python-random-sample-seed42-sequential-v1"
COVERAGE_SELECTION_ALGORITHM = "user-target-coverage-then-random-fill-seed42-v1"


def _sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_contract(path: str | os.PathLike[str]) -> dict[str, Any]:
    resolved = Path(path).resolve()
    stat = resolved.stat()
    return {
        "path": str(resolved),
        "size_bytes": stat.st_size,
        "sha256": _sha256_file(resolved),
    }


def _sample_indices(
    rng: random.Random, population: int, budget: int, name: str
) -> list[int]:
    if budget <= 0:
        raise ValueError(f"{name} budget must be positive, got {budget}")
    if population < budget:
        raise ValueError(f"{name} has only {population} candidates for budget {budget}")
    return sorted(rng.sample(range(population), budget))


def _coverage_preserving_indices(
    rng: random.Random, table: pd.DataFrame, budget: int, name: str
) -> tuple[list[int], dict[str, int]]:
    for column in ("user_id", "item_id"):
        if column not in table.columns:
            raise ValueError(f"{name} coverage selection requires {column}")
    if budget <= 0:
        raise ValueError(f"{name} budget must be positive, got {budget}")
    users = [str(value) for value in table["user_id"].tolist()]
    targets = [str(value) for value in table["item_id"].tolist()]
    user_rows: dict[str, list[int]] = {}
    target_rows: dict[str, list[int]] = {}
    for index, (user_id, target_id) in enumerate(zip(users, targets)):
        user_rows.setdefault(user_id, []).append(index)
        target_rows.setdefault(target_id, []).append(index)
    selected: set[int] = set()
    for user_id in sorted(user_rows):
        selected.add(rng.choice(user_rows[user_id]))
    covered_targets = {targets[index] for index in selected}
    for target_id in sorted(target_rows):
        if target_id not in covered_targets:
            selected.add(rng.choice(target_rows[target_id]))
            covered_targets.add(target_id)
    anchor_rows = len(selected)
    if anchor_rows > budget:
        raise ValueError(
            f"{name} needs {anchor_rows} deterministic coverage anchors, exceeding budget {budget}"
        )
    remaining = budget - anchor_rows
    if remaining:
        candidates = [index for index in range(len(table)) if index not in selected]
        if len(candidates) < remaining:
            raise ValueError(f"{name} has only {len(table)} rows for budget {budget}")
        selected.update(rng.sample(candidates, remaining))
    indices = sorted(selected)
    selected_users = {users[index] for index in indices}
    selected_targets = {targets[index] for index in indices}
    audit = {
        "anchor_rows": anchor_rows,
        "source_users": len(user_rows),
        "selected_users": len(selected_users),
        "source_targets": len(target_rows),
        "selected_targets": len(selected_targets),
    }
    if len(selected_users) != len(user_rows) or len(selected_targets) != len(
        target_rows
    ):
        raise RuntimeError(f"{name} coverage invariant failed")
    return (indices, audit)


def _selection_indices(
    rng: random.Random, table: pd.DataFrame, budget: int, name: str, policy: str
) -> tuple[list[int], dict[str, int]]:
    if policy == "coverage":
        return _coverage_preserving_indices(rng, table, budget, name)
    if policy != "uniform":
        raise ValueError(f"unsupported {name} selection policy: {policy}")
    indices = _sample_indices(rng, len(table), budget, name)
    return (
        indices,
        {
            "anchor_rows": 0,
            "source_users": int(table["user_id"].astype(str).nunique()),
            "selected_users": int(table.iloc[indices]["user_id"].astype(str).nunique()),
            "source_targets": int(table["item_id"].astype(str).nunique()),
            "selected_targets": int(
                table.iloc[indices]["item_id"].astype(str).nunique()
            ),
        },
    )


def _parse_list(value: Any, field: str) -> list[Any]:
    if isinstance(value, list):
        return value
    if not isinstance(value, str):
        raise TypeError(
            f"{field} must be a list literal or list, got {type(value).__name__}"
        )
    parsed = ast.literal_eval(value)
    if not isinstance(parsed, list):
        raise TypeError(f"{field} did not parse to a list")
    return parsed


def _normalize_description(value: Any) -> str:
    description = "" if value is None else str(value)
    if description.startswith("['") and description.endswith("']"):
        try:
            parsed = ast.literal_eval(description)
            if isinstance(parsed, list) and parsed:
                description = str(parsed[0])
        except (SyntaxError, ValueError):
            pass
    return description


def _identity_digest(table: pd.DataFrame, indices: Iterable[int]) -> str:
    columns = [
        name
        for name in ("user_id", "item_id", "history_item_id")
        if name in table.columns
    ]
    if not columns:
        raise ValueError("interaction table lacks physical identity columns")
    digest = hashlib.sha256()
    for index in indices:
        row = table.iloc[index]
        record = [str(row[name]) for name in columns]
        digest.update(
            json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode(
                "utf-8"
            )
        )
        digest.update(b"\n")
    return digest.hexdigest()


def _alignment_maps(
    item_meta_path: str | os.PathLike[str], sid_index_path: str | os.PathLike[str]
) -> tuple[dict[str, str], dict[str, str]]:
    with open(item_meta_path, "r", encoding="utf-8") as handle:
        item_meta = json.load(handle)
    with open(sid_index_path, "r", encoding="utf-8") as handle:
        sid_index = json.load(handle)
    title_to_item: dict[str, str] = {}
    description_to_item: dict[str, str] = {}
    for item_id in sorted(sid_index, key=str):
        sids = sid_index[item_id]
        if item_id not in item_meta or len(sids) < 3:
            continue
        title = str(item_meta[item_id].get("title", ""))
        description = _normalize_description(item_meta[item_id].get("description", ""))
        if not title.strip() or not description.strip():
            continue
        title_to_item[title] = str(item_id)
        description_to_item[description] = str(item_id)
    return (title_to_item, description_to_item)


def build_manifest(
    *,
    manifest_path: str,
    train_file: str,
    eval_file: str,
    item_meta_path: str,
    sid_index_path: str,
    seed: int = 42,
    next_sid_budget: int = 80000,
    title_budget: int = 3258,
    description_budget: int = 3258,
    sequence_budget: int = 22000,
    eval_budget: int = 718,
    next_sid_selection: str = "coverage",
    sequence_selection: str = "coverage",
) -> dict[str, Any]:
    split_path = Path(train_file).resolve().parents[1] / "user_split.parquet"
    check_users(train_file, split_path, "train")
    check_users(eval_file, split_path, "valid")
    destination = Path(manifest_path)
    if destination.exists():
        with destination.open("r", encoding="utf-8") as handle:
            existing = json.load(handle)
        expected = {
            "seed": seed,
            "next_sid": next_sid_budget,
            "title_to_sid": title_budget,
            "description_to_sid": description_budget,
            "title_sequence": sequence_budget,
            "eval_next_sid": eval_budget,
        }
        expected_policy = {
            "next_sid": next_sid_selection,
            "title_sequence": sequence_selection,
            "eval_next_sid": "uniform",
            "alignment": "uniform",
        }
        existing_policy = existing.get(
            "selection_policy",
            {
                "next_sid": "uniform",
                "title_sequence": "uniform",
                "eval_next_sid": "uniform",
                "alignment": "uniform",
            },
        )
        if (
            existing.get("schema_version") not in SUPPORTED_SCHEMA_VERSIONS
            or existing.get("budgets") != expected
            or existing_policy != expected_policy
        ):
            raise ValueError(f"existing manifest contract differs: {destination}")
        return existing
    train_table = read_interaction_table(train_file)
    eval_table = read_interaction_table(eval_file)
    (title_to_item, description_to_item) = _alignment_maps(
        item_meta_path, sid_index_path
    )
    rng = random.Random(seed)
    (next_indices, next_audit) = _selection_indices(
        rng, train_table, next_sid_budget, "next_sid", next_sid_selection
    )
    (sequence_indices, sequence_audit) = _selection_indices(
        rng, train_table, sequence_budget, "title_sequence", sequence_selection
    )
    eval_indices = _sample_indices(rng, len(eval_table), eval_budget, "eval_next_sid")
    title_candidates = sorted(
        title_to_item.items(), key=lambda pair: (pair[0], pair[1])
    )
    description_candidates = sorted(
        description_to_item.items(), key=lambda pair: (pair[0], pair[1])
    )
    title_positions = _sample_indices(
        rng, len(title_candidates), title_budget, "title_to_sid"
    )
    description_positions = _sample_indices(
        rng, len(description_candidates), description_budget, "description_to_sid"
    )
    title_item_ids = [title_candidates[index][1] for index in title_positions]
    description_item_ids = [
        description_candidates[index][1] for index in description_positions
    ]
    budgets = {
        "seed": seed,
        "next_sid": next_sid_budget,
        "title_to_sid": title_budget,
        "description_to_sid": description_budget,
        "title_sequence": sequence_budget,
        "eval_next_sid": eval_budget,
    }
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "selection_algorithm": {
            "uniform": UNIFORM_SELECTION_ALGORITHM,
            "coverage": COVERAGE_SELECTION_ALGORITHM,
        },
        "selection_policy": {
            "next_sid": next_sid_selection,
            "title_sequence": sequence_selection,
            "eval_next_sid": "uniform",
            "alignment": "uniform",
        },
        "selection_audit": {"next_sid": next_audit, "title_sequence": sequence_audit},
        "budgets": budgets,
        "sources": {
            "train_file": _source_contract(train_file),
            "eval_file": _source_contract(eval_file),
            "item_meta_path": _source_contract(item_meta_path),
            "sid_index_path": _source_contract(sid_index_path),
        },
        "source_rows": {"train": len(train_table), "eval": len(eval_table)},
        "selections": {
            "next_sid_row_indices": next_indices,
            "title_sequence_row_indices": sequence_indices,
            "eval_next_sid_row_indices": eval_indices,
            "title_to_sid_item_ids": title_item_ids,
            "description_to_sid_item_ids": description_item_ids,
        },
        "identity_sha256": {
            "next_sid": _identity_digest(train_table, next_indices),
            "title_sequence": _identity_digest(train_table, sequence_indices),
            "eval_next_sid": _identity_digest(eval_table, eval_indices),
        },
    }
    canonical = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    payload["manifest_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=destination.parent,
        prefix=destination.name,
        suffix=".tmp",
        delete=False,
    ) as handle:
        json.dump(payload, handle, ensure_ascii=False, sort_keys=True, indent=2)
        handle.write("\n")
        temporary = Path(handle.name)
    os.replace(temporary, destination)
    return payload


def _prompt(user_input: str) -> str:
    return f"### User Input: \n{user_input}\n\n### Response:\n"


def _next_sid_record(row: pd.Series, sample_key: str) -> dict[str, str]:
    history_sids = [
        str(value) for value in _parse_list(row["history_item_sid"], "history_item_sid")
    ]
    history = ", ".join(history_sids)
    target = f"{row['item_sid']}\n"
    return {
        "prompt": _prompt(
            f"The user has interacted with items {history} in chronological order. Can you predict the next possible item that the user may expect?"
        ),
        "completion": target,
        "target": target,
        "task": "next_sid",
        "sample_key": sample_key,
    }


def _title_sequence_record(row: pd.Series, sample_key: str) -> dict[str, str]:
    titles = [
        str(value)
        for value in _parse_list(row["history_item_title"], "history_item_title")
    ]
    formatted = ", ".join((f'"{title}"' for title in titles))
    target = f"{row['item_sid']}\n"
    return {
        "prompt": _prompt(
            f"Given the title sequence of user historical interactive items: {formatted}, can you recommend a suitable next item for the user?"
        ),
        "completion": target,
        "target": target,
        "task": "title_sequence",
        "sample_key": sample_key,
    }


def _alignment_records(
    item_ids: list[str],
    *,
    task: str,
    item_meta: dict[str, Any],
    sid_index: dict[str, list[str]],
) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    for position, item_id in enumerate(item_ids):
        if (
            item_id not in item_meta
            or item_id not in sid_index
            or len(sid_index[item_id]) < 3
        ):
            raise ValueError(
                f"manifest item is unavailable in current assets: {item_id}"
            )
        target = "".join(sid_index[item_id]) + "\n"
        if task == "title_to_sid":
            value = str(item_meta[item_id].get("title", ""))
            user_input = f"Which item has the title: {value}?"
        elif task == "description_to_sid":
            value = _normalize_description(item_meta[item_id].get("description", ""))
            user_input = f'An item can be described as follows: "{value}". Which item is it describing?'
        else:
            raise ValueError(f"unsupported alignment task: {task}")
        records.append(
            {
                "prompt": _prompt(user_input),
                "completion": target,
                "target": target,
                "task": task,
                "sample_key": f"{task}:{position}:{item_id}",
            }
        )
    return records


def load_manifest_records(
    *,
    manifest_path: str,
    train_file: str,
    eval_file: str,
    item_meta_path: str,
    sid_index_path: str,
) -> tuple[list[dict[str, str]], list[dict[str, str]], dict[str, Any]]:
    split_path = Path(train_file).resolve().parents[1] / "user_split.parquet"
    check_users(train_file, split_path, "train")
    check_users(eval_file, split_path, "valid")
    with open(manifest_path, "r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("schema_version") not in SUPPORTED_SCHEMA_VERSIONS:
        raise ValueError(f"unsupported KuaiRec RL manifest: {manifest_path}")
    train_table = read_interaction_table(train_file)
    eval_table = read_interaction_table(eval_file)
    selections = manifest["selections"]
    expected_rows = manifest["source_rows"]
    if (
        len(train_table) != expected_rows["train"]
        or len(eval_table) != expected_rows["eval"]
    ):
        raise ValueError(
            "current interaction row counts differ from the manifest contract"
        )
    identity = manifest["identity_sha256"]
    for name, table, indices in (
        ("next_sid", train_table, selections["next_sid_row_indices"]),
        ("title_sequence", train_table, selections["title_sequence_row_indices"]),
        ("eval_next_sid", eval_table, selections["eval_next_sid_row_indices"]),
    ):
        actual = _identity_digest(table, indices)
        if actual != identity[name]:
            raise ValueError(f"physical row identity mismatch for {name}")
    with open(item_meta_path, "r", encoding="utf-8") as handle:
        item_meta = json.load(handle)
    with open(sid_index_path, "r", encoding="utf-8") as handle:
        sid_index = json.load(handle)
    train_records = [
        _next_sid_record(train_table.iloc[index], f"next_sid:{index}")
        for index in selections["next_sid_row_indices"]
    ]
    train_records.extend(
        _alignment_records(
            selections["title_to_sid_item_ids"],
            task="title_to_sid",
            item_meta=item_meta,
            sid_index=sid_index,
        )
    )
    train_records.extend(
        _alignment_records(
            selections["description_to_sid_item_ids"],
            task="description_to_sid",
            item_meta=item_meta,
            sid_index=sid_index,
        )
    )
    train_records.extend(
        (
            _title_sequence_record(train_table.iloc[index], f"title_sequence:{index}")
            for index in selections["title_sequence_row_indices"]
        )
    )
    eval_records = [
        _next_sid_record(eval_table.iloc[index], f"eval_next_sid:{index}")
        for index in selections["eval_next_sid_row_indices"]
    ]
    task_counts: dict[str, int] = {}
    for record in train_records:
        task_counts[record["task"]] = task_counts.get(record["task"], 0) + 1
    prompt_targets: dict[str, set[str]] = {}
    for record in train_records:
        prompt_targets.setdefault(record["prompt"], set()).add(record["target"])
    audit = {
        "manifest_sha256": manifest["manifest_sha256"],
        "train_records": len(train_records),
        "eval_records": len(eval_records),
        "task_counts": task_counts,
        "unique_train_prompts": len(prompt_targets),
        "prompts_with_multiple_targets": sum(
            (len(targets) > 1 for targets in prompt_targets.values())
        ),
        "explicit_per_sample_targets": True,
    }
    return (train_records, eval_records, audit)


UINT64_SCALE = 1.8446744073709552e19


def sql_quote(path: Path) -> str:
    return "'" + str(path).replace("'", "''") + "'"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_rl_tables(
    con: duckdb.DuckDBPyConnection,
    interactions: Path,
    sft_provenance: Path,
    new_round_start: int,
    new_rounds: int,
    overlap_round_start: int,
    overlap_rounds: int,
    seed: int,
    user_split_path: Path,
) -> None:
    load_users(user_split_path)
    check_users(sft_provenance, user_split_path, "train")
    con.execute(
        f"""
        CREATE TEMP TABLE ordered AS
        SELECT user_id, video_id, timestamp, play_duration, watch_ratio,
               row_number() OVER (
                 PARTITION BY user_id
                 ORDER BY timestamp, video_id, play_duration, watch_ratio
               ) AS rn,
               count(*) OVER (PARTITION BY user_id) AS n
        FROM read_parquet({sql_quote(interactions)})
        WHERE watch_ratio > 1.0
          AND user_id IN (SELECT user_id FROM read_parquet({sql_quote(user_split_path)}) WHERE split='train')
        """
    )
    con.execute(
        f"""
        CREATE TEMP TABLE sft_keys AS
        SELECT CAST(user_id AS BIGINT) AS user_id,
               CAST(positive_rn AS BIGINT) AS rn
        FROM read_parquet({sql_quote(sft_provenance)})
        """
    )
    con.execute(
        f"""
        CREATE TEMP TABLE candidates AS
        WITH eligible AS (
          SELECT o.*,
                 CASE WHEN s.user_id IS NULL THEN 'rl_new' ELSE 'sft_overlap' END AS source,
                 count(*) OVER (PARTITION BY o.video_id) AS eligible_target_frequency
          FROM ordered o
          LEFT JOIN sft_keys s ON o.user_id=s.user_id AND o.rn=s.rn
          WHERE o.rn >= 2 AND o.rn <= o.n - 2
        ), weighted AS (
          SELECT *,
                 0.25 + 0.75 / sqrt(CAST(eligible_target_frequency AS DOUBLE)) AS sampling_weight,
                 greatest(
                   1e-18,
                   least(
                     1.0 - 1e-16,
                     (CAST(hash(user_id, rn, video_id, {int(seed)}) AS DOUBLE) + 1.0)
                       / {UINT64_SCALE}
                   )
                 ) AS stable_uniform
          FROM eligible
        ), ranked AS (
          SELECT *,
                 row_number() OVER (
                   PARTITION BY user_id, source
                   ORDER BY -ln(stable_uniform) / sampling_weight,
                            rn, video_id
                 ) AS source_round
          FROM weighted
        )
        SELECT *
        FROM ranked
        WHERE (source='rl_new'
               AND source_round BETWEEN {int(new_round_start)}
                                    AND {int(new_round_start + new_rounds - 1)})
           OR (source='sft_overlap'
               AND source_round BETWEEN {int(overlap_round_start)}
                                    AND {int(overlap_round_start + overlap_rounds - 1)})
        """
    )


def write_rl_provenance(con: duckdb.DuckDBPyConnection, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    con.execute(
        f"""
        COPY (
          SELECT user_id, rn AS positive_rn, n AS positive_count,
                 video_id AS target_video_id, timestamp AS target_timestamp,
                 play_duration, watch_ratio, source, source_round,
                 eligible_target_frequency, sampling_weight
          FROM candidates
          ORDER BY user_id, rn
        ) TO {sql_quote(path)} (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )


def write_model_table(
    con: duckdb.DuckDBPyConnection,
    sid_index: Path,
    item_meta: Path,
    output_path: Path,
    history_window: int,
) -> dict[str, int]:
    sid_map = json.loads(sid_index.read_text(encoding="utf-8"))
    items = json.loads(item_meta.read_text(encoding="utf-8"))
    titles = {
        int(item_id): str(value.get("title", f"KuaiRec video {item_id}"))
        for (item_id, value) in items.items()
    }
    selected = {
        (int(user_id), int(rn)): str(source)
        for (user_id, rn, source) in con.execute(
            "SELECT user_id, rn, source FROM candidates"
        ).fetchall()
    }
    sink = ParquetSink(output_path)
    query = con.execute(
        "SELECT user_id, video_id, rn FROM ordered ORDER BY user_id, rn"
    )
    history: deque[int] = deque(maxlen=history_window)
    current_user: int | None = None
    written = 0
    missing_sid = 0
    while True:
        batch = query.fetchmany(100000)
        if not batch:
            break
        for user_id, video_id, rn in batch:
            (user_id, video_id, rn) = (int(user_id), int(video_id), int(rn))
            if user_id != current_user:
                current_user = user_id
                history.clear()
            if (user_id, rn) in selected:
                row = row_for(list(history), video_id, titles, sid_map)
                if row is None or not history:
                    missing_sid += 1
                else:
                    row["user_id"] = f"K{user_id}"
                    sink.writerow(row)
                    written += 1
            history.append(video_id)
    sink.close()
    return {"written": written, "missing_sid": missing_sid}


def audit(
    con: duckdb.DuckDBPyConnection,
    provenance: Path,
    model_table: Path,
    overlap_hard_cap: float,
) -> dict[str, Any]:
    counts = dict(
        con.execute(
            "SELECT source, count(*) FROM candidates GROUP BY source ORDER BY source"
        ).fetchall()
    )
    total = sum((int(value) for value in counts.values()))
    overlap = int(counts.get("sft_overlap", 0))
    overlap_fraction = overlap / total if total else 0.0
    if total == 0:
        raise RuntimeError("candidate tranche is empty")
    if overlap_fraction > overlap_hard_cap + 1e-12:
        raise RuntimeError(
            f"SFT-overlap fraction {overlap_fraction:.6f} exceeds cap {overlap_hard_cap:.6f}"
        )
    duplicated = int(
        con.execute(
            """
            SELECT count(*) FROM (
              SELECT user_id, rn, count(*) AS c
              FROM candidates GROUP BY user_id, rn HAVING c != 1
            )
            """
        ).fetchone()[0]
    )
    if duplicated:
        raise RuntimeError(f"candidate identity audit found {duplicated} duplicates")
    source_errors = int(
        con.execute(
            """
            SELECT count(*)
            FROM candidates c
            LEFT JOIN sft_keys s ON c.user_id=s.user_id AND c.rn=s.rn
            WHERE (c.source='rl_new' AND s.user_id IS NOT NULL)
               OR (c.source='sft_overlap' AND s.user_id IS NULL)
            """
        ).fetchone()[0]
    )
    if source_errors:
        raise RuntimeError(f"source-label audit found {source_errors} errors")
    model_rows = int(
        duckdb.connect()
        .execute(f"SELECT count(*) FROM read_parquet({sql_quote(model_table)})")
        .fetchone()[0]
    )
    if model_rows != total:
        raise RuntimeError(f"model/provenance rows disagree: {model_rows} != {total}")
    return {
        "candidate_count": total,
        "source_counts": {str(key): int(value) for (key, value) in counts.items()},
        "sft_overlap_fraction": overlap_fraction,
        "sft_overlap_hard_cap": overlap_hard_cap,
        "identity_duplicates": duplicated,
        "source_label_errors": source_errors,
        "model_rows": model_rows,
        "provenance_sha256": sha256(provenance),
        "model_table_sha256": sha256(model_table),
    }


def candidates_main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--interactions", type=Path, required=True)
    parser.add_argument("--user-split", type=Path, required=True)
    parser.add_argument("--sft-provenance", type=Path, required=True)
    parser.add_argument("--sid-index", type=Path, required=True)
    parser.add_argument("--item-meta", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--history-window", type=int, default=50)
    parser.add_argument("--new-round-start", type=int, default=1)
    parser.add_argument("--new-rounds", type=int, default=3)
    parser.add_argument("--overlap-round-start", type=int, default=1)
    parser.add_argument("--overlap-rounds", type=int, default=2)
    parser.add_argument("--overlap-hard-cap", type=float, default=0.6)
    parser.add_argument("--seed", type=int, default=42017)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args(argv)
    if (
        min(
            args.history_window,
            args.new_round_start,
            args.new_rounds,
            args.overlap_round_start,
            args.overlap_rounds,
            args.threads,
        )
        <= 0
    ):
        parser.error("window, round and thread arguments must be positive")
    if not 0.0 <= args.overlap_hard_cap <= 1.0:
        parser.error("--overlap-hard-cap must be in [0, 1]")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    provenance = output / "provenance" / "train_candidates.parquet"
    model_table = output / "train" / "KuaiRec_tree_rl_candidates.parquet"
    report_path = output / "candidate_report.json"
    con = duckdb.connect()
    con.execute(f"PRAGMA threads={args.threads}")
    build_rl_tables(
        con,
        args.interactions.resolve(),
        args.sft_provenance.resolve(),
        args.new_round_start,
        args.new_rounds,
        args.overlap_round_start,
        args.overlap_rounds,
        args.seed,
        args.user_split,
    )
    write_rl_provenance(con, provenance)
    write_counts = write_model_table(
        con,
        args.sid_index.resolve(),
        args.item_meta.resolve(),
        model_table,
        args.history_window,
    )
    result = {
        "selection": {
            "new_round_start": args.new_round_start,
            "new_rounds": args.new_rounds,
            "overlap_round_start": args.overlap_round_start,
            "overlap_rounds": args.overlap_rounds,
            "seed": args.seed,
            "user_balanced": True,
            "without_replacement": True,
            "long_tail_weight": "0.25 + 0.75 / sqrt(eligible_target_frequency)",
        },
        "write_counts": write_counts,
        "audit": audit(con, provenance, model_table, args.overlap_hard_cap),
        "paths": {"provenance": str(provenance), "model_table": str(model_table)},
    }
    report_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


NEXT_INSTRUCTION = "Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request. \n\n### Instruction:\nCan you predict the next possible item that the user may expect?\n\n"


def stable_key(*parts: Any) -> int:
    value = "\x1f".join((str(part) for part in parts)).encode("utf-8")
    return (
        int.from_bytes(hashlib.blake2b(value, digest_size=8).digest(), "big")
        & (1 << 63) - 1
    )


def encode(tokenizer, text: str, *, bos: bool, eos: bool) -> list[int]:
    ids = tokenizer.encode(text)
    (bos_id, eos_id) = (tokenizer.bos_token_id, tokenizer.eos_token_id)
    while ids and bos_id is not None and (ids[0] == bos_id):
        ids = ids[1:]
    while ids and eos_id is not None and (ids[-1] == eos_id):
        ids = ids[:-1]
    if bos and bos_id is not None:
        ids = [bos_id] + ids
    if eos and eos_id is not None:
        ids = ids + [eos_id]
    return [int(value) for value in ids]


def split_record(
    tokenizer,
    instruction: str,
    user_input: str,
    target_sid: str,
    cutoff_len: int,
    tier_token_id: int | None = None,
) -> tuple[list[int], list[int], list[int]]:
    prompt_text = f"### User Input: \n{user_input}\n\n### Response:\n"
    prompt_ids = encode(tokenizer, instruction, bos=True, eos=False)
    prompt_ids += encode(tokenizer, prompt_text, bos=False, eos=False)
    if tier_token_id is not None:
        prompt_ids.append(int(tier_token_id))
    target_ids = encode(tokenizer, target_sid + "\n", bos=False, eos=True)
    full = prompt_ids + target_ids
    labels = [-100] * len(prompt_ids) + target_ids
    (full, labels) = (full[-cutoff_len:], labels[-cutoff_len:])
    response_start = next(
        (index for (index, value) in enumerate(labels) if value != -100), None
    )
    if response_start is None:
        raise RuntimeError("truncation removed the complete supervised response")
    kept_prompt = full[:response_start]
    kept_target = full[response_start:]
    sid_ids = encode(tokenizer, target_sid, bos=False, eos=False)
    if not kept_prompt or kept_target != target_ids:
        raise RuntimeError("prompt truncation altered the target token sequence")
    return (kept_prompt, kept_target, sid_ids)


def append_record(
    columns: dict[str, list[Any]],
    *,
    prompt_ids: list[int],
    target_ids: list[int],
    sid_ids: list[int],
    target_sid: str,
    tier_row_id: int,
    task: str,
    source: str,
    identity: str,
) -> None:
    values = {
        "prompt_ids": prompt_ids,
        "target_ids": target_ids,
        "sid_ids": sid_ids,
        "target_sid": target_sid,
        "tier_row_id": int(tier_row_id),
        "task": task,
        "source": source,
        "identity": identity,
        "profile_key": stable_key(task, source, identity),
    }
    for key, value in values.items():
        columns[key].append(value)


def records_main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--train-table", type=Path, required=True)
    parser.add_argument("--train-provenance", type=Path, required=True)
    parser.add_argument("--sid-index", type=Path, required=True)
    parser.add_argument("--item-meta", type=Path, required=True)
    parser.add_argument("--tier-has-long", type=Path, required=True)
    parser.add_argument("--gap-token-ids", type=Path, required=True)
    parser.add_argument("--gap-history-lengths", type=Path, required=True)
    parser.add_argument("--gap-definition", type=Path, required=True)
    parser.add_argument("--feedback-token-ids", type=Path, required=True)
    parser.add_argument("--skip-token-ids", type=Path, required=True)
    parser.add_argument("--feedback-history-lengths", type=Path, required=True)
    parser.add_argument("--feedback-definition", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--cutoff-len", type=int, default=512)
    parser.add_argument("--user-split", type=Path, required=True)
    args = parser.parse_args(argv)
    check_users(args.train_table, args.user_split, "train")
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    tier_token = str(getattr(tokenizer, "sid_tier_token", "<|sid_tier|>"))
    tier_token_id = int(tokenizer.convert_tokens_to_ids(tier_token))
    if tier_token_id == tokenizer.unk_token_id:
        tier_token_id = int(tokenizer.convert_tokens_to_ids("<|sid_tier|>"))
    if tier_token_id == tokenizer.unk_token_id:
        raise RuntimeError("checkpoint tokenizer has no SID-Tier token")
    (gap_tokens, _, gap_pad) = load_gap_definition(str(args.gap_definition))
    (gap_ids, gap_lengths) = load_gap_sidecars(
        str(args.gap_token_ids), str(args.gap_history_lengths), gap_tokens, gap_pad
    )
    (feedback_tokens, _, skip_tokens, _, feedback_pad) = load_feedback_definition(
        str(args.feedback_definition)
    )
    (feedback_ids, skip_ids, feedback_lengths) = load_feedback_sidecars(
        str(args.feedback_token_ids),
        str(args.skip_token_ids),
        str(args.feedback_history_lengths),
        feedback_tokens,
        skip_tokens,
        feedback_pad,
    )
    tier_has_long = np.load(args.tier_has_long, mmap_mode="r")
    table = pd.read_parquet(args.train_table)
    provenance = pd.read_parquet(args.train_provenance)
    if len(table) != len(provenance):
        raise RuntimeError("candidate model table and provenance row counts disagree")
    expected_users = provenance["user_id"].map(lambda value: f"K{int(value)}")
    if not np.array_equal(table["user_id"].to_numpy(), expected_users.to_numpy()):
        raise RuntimeError("candidate table/provenance user row order disagrees")
    if not np.array_equal(
        table["item_id"].astype(np.int64).to_numpy(),
        provenance["target_video_id"].astype(np.int64).to_numpy(),
    ):
        raise RuntimeError("candidate table/provenance target row order disagrees")
    if min(len(gap_lengths), len(feedback_lengths), len(tier_has_long)) < len(table):
        raise RuntimeError("HierOneRec sidecars do not cover every candidate row")
    columns: dict[str, list[Any]] = {
        key: []
        for key in (
            "prompt_ids",
            "target_ids",
            "sid_ids",
            "target_sid",
            "tier_row_id",
            "task",
            "source",
            "identity",
            "profile_key",
        )
    }
    for row_id, (row, provenance_row) in enumerate(
        zip(
            table.itertuples(index=False),
            provenance.itertuples(index=False),
            strict=True,
        )
    ):
        (history, _) = interleave_gap_feedback_tokens(
            row.history_item_sid,
            row_id,
            row_id,
            gap_ids,
            gap_lengths,
            gap_tokens,
            feedback_ids,
            skip_ids,
            feedback_lengths,
            feedback_tokens,
            skip_tokens,
        )
        user_input = f"The user has interacted with items {history} in chronological order. Can you predict the next possible item that the user may expect?"
        target_sid = str(row.item_sid)
        active_tier = row_id if bool(tier_has_long[row_id]) else -1
        (prompt_ids, target_ids, sid_ids) = split_record(
            tokenizer,
            NEXT_INSTRUCTION,
            user_input,
            target_sid,
            args.cutoff_len,
            tier_token_id if active_tier >= 0 else None,
        )
        sample_rank = getattr(provenance_row, "sample_rank", None)
        identity = f"K{int(provenance_row.user_id)}:{int(provenance_row.positive_rn)}"
        if sample_rank is not None:
            identity += f":draw{int(sample_rank)}"
        append_record(
            columns,
            prompt_ids=prompt_ids,
            target_ids=target_ids,
            sid_ids=sid_ids,
            target_sid=target_sid,
            tier_row_id=active_tier,
            task="next_sid",
            source=str(getattr(provenance_row, "source", "recommendation")),
            identity=identity,
        )
    dataset = Dataset.from_dict(columns)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    dataset.save_to_disk(str(args.output))
    task_counts = pd.Series(columns["task"]).value_counts().sort_index().to_dict()
    source_counts = pd.Series(columns["source"]).value_counts().sort_index().to_dict()
    prompt_lengths = np.asarray([len(value) for value in columns["prompt_ids"]])
    target_lengths = np.asarray([len(value) for value in columns["target_ids"]])
    sid_lengths = np.asarray([len(value) for value in columns["sid_ids"]])
    report = {
        "records": len(dataset),
        "task_counts": {key: int(value) for (key, value) in task_counts.items()},
        "source_counts": {key: int(value) for (key, value) in source_counts.items()},
        "next_sid_sft_overlap_fraction": float(
            np.mean(np.asarray(columns["source"][: len(table)]) == "sft_overlap")
        ),
        "prompt_length": {
            "min": int(prompt_lengths.min()),
            "mean": float(prompt_lengths.mean()),
            "max": int(prompt_lengths.max()),
        },
        "target_length_values": sorted(set(map(int, target_lengths))),
        "sid_length_values": sorted(set(map(int, sid_lengths))),
        "tier_active_next_sid": int(
            sum((value >= 0 for value in columns["tier_row_id"][: len(table)]))
        ),
        "cutoff_len": args.cutoff_len,
        "prompt_contract": "exact HierOneRec SFT instructions, BOS/EOS policy, left truncation and Tier insertion",
        "output": str(args.output),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def validation_main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--offset", type=int, required=True)
    parser.add_argument("--tier-has-long", type=Path, required=True)
    parser.add_argument("--gap-token-ids", type=Path, required=True)
    parser.add_argument("--gap-history-lengths", type=Path, required=True)
    parser.add_argument("--gap-definition", type=Path, required=True)
    parser.add_argument("--feedback-token-ids", type=Path, required=True)
    parser.add_argument("--skip-token-ids", type=Path, required=True)
    parser.add_argument("--feedback-history-lengths", type=Path, required=True)
    parser.add_argument("--feedback-definition", type=Path, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--cutoff-len", type=int, default=512)
    parser.add_argument("--user-split", type=Path, required=True)
    args = parser.parse_args(argv)
    check_users(args.table, args.user_split, "valid")
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, trust_remote_code=True)
    tier_token_id = int(tokenizer.convert_tokens_to_ids("<|sid_tier|>"))
    if tier_token_id == tokenizer.unk_token_id:
        raise RuntimeError("checkpoint tokenizer lacks SID-Tier token")
    (gap_tokens, _, gap_pad) = load_gap_definition(str(args.gap_definition))
    (gap_ids, gap_lengths) = load_gap_sidecars(
        str(args.gap_token_ids), str(args.gap_history_lengths), gap_tokens, gap_pad
    )
    (feedback_tokens, _, skip_tokens, _, feedback_pad) = load_feedback_definition(
        str(args.feedback_definition)
    )
    (feedback_ids, skip_ids, feedback_lengths) = load_feedback_sidecars(
        str(args.feedback_token_ids),
        str(args.skip_token_ids),
        str(args.feedback_history_lengths),
        feedback_tokens,
        skip_tokens,
        feedback_pad,
    )
    tier_has_long = np.load(args.tier_has_long, mmap_mode="r")
    table = pd.read_parquet(args.table)
    end = args.offset + len(table)
    if min(len(gap_lengths), len(feedback_lengths), len(tier_has_long)) < end:
        raise RuntimeError("sidecars do not cover validation offset")
    columns = {
        key: []
        for key in (
            "prompt_ids",
            "target_ids",
            "sid_ids",
            "target_sid",
            "tier_row_id",
            "task",
            "source",
            "identity",
            "profile_key",
        )
    }
    for index, row in enumerate(table.itertuples(index=False)):
        sidecar_row = args.offset + index
        (history, _) = interleave_gap_feedback_tokens(
            row.history_item_sid,
            sidecar_row,
            sidecar_row,
            gap_ids,
            gap_lengths,
            gap_tokens,
            feedback_ids,
            skip_ids,
            feedback_lengths,
            feedback_tokens,
            skip_tokens,
        )
        user_input = f"Can you predict the next possible item the user may expect, given the following chronological interaction history: {history}"
        target_sid = str(row.item_sid)
        tier_row_id = sidecar_row if bool(tier_has_long[sidecar_row]) else -1
        (prompt_ids, target_ids, sid_ids) = split_record(
            tokenizer,
            NEXT_INSTRUCTION,
            user_input,
            target_sid,
            args.cutoff_len,
            tier_token_id if tier_row_id >= 0 else None,
        )
        append_record(
            columns,
            prompt_ids=prompt_ids,
            target_ids=target_ids,
            sid_ids=sid_ids,
            target_sid=target_sid,
            tier_row_id=tier_row_id,
            task="validation_next_sid",
            source="validation",
            identity=f"validation:{index}",
        )
    dataset = Dataset.from_dict(columns)
    dataset.save_to_disk(args.output)
    report = {
        "records": len(dataset),
        "offset": args.offset,
        "tier_active": int(sum((value >= 0 for value in columns["tier_row_id"]))),
        "prompt_contract": "exact canonical SID-Tier CCE prompt",
        "test_read": False,
        "output": args.output,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def stable_order_key(record: dict) -> tuple[bytes, str]:
    identity = f"{record['task']}\x00{record['identity']}"
    digest = hashlib.sha256(identity.encode("utf-8")).digest()
    return (digest, identity)


def pool_main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--alignment", type=int, default=128)
    args = parser.parse_args(argv)
    if args.alignment <= 0:
        raise ValueError("alignment must be positive")
    source = load_from_disk(args.input)
    indices = [
        index for (index, task) in enumerate(source["task"]) if task == "next_sid"
    ]
    records = source.select(indices)
    keys = list(zip(map(str, records["task"]), map(str, records["identity"])))
    if len(keys) != len(set(keys)):
        raise RuntimeError("next-SID pool contains duplicate prompt keys")
    usable = len(records) - len(records) % args.alignment
    if usable <= 0:
        raise RuntimeError("pool is smaller than one aligned optimizer batch")
    order = sorted(
        range(len(records)), key=lambda index: stable_order_key(records[index])
    )
    chosen = order[:usable]
    omitted = order[usable:]
    output = records.select(chosen)
    output.save_to_disk(args.output)
    source_counts = Counter(map(str, output["source"]))
    omitted_sources = Counter((str(records[index]["source"]) for index in omitted))
    report = {
        "input": args.input,
        "output": args.output,
        "candidate_next_sid_records": len(records),
        "training_records": len(output),
        "optimizer_alignment": args.alignment,
        "omitted_for_full_batch_alignment": len(omitted),
        "omitted_selection": "largest stable SHA256(task, identity) keys",
        "unique_prompt_keys": len(set((keys[index] for index in chosen))),
        "task_counts": dict(Counter(map(str, output["task"]))),
        "source_counts": dict(source_counts),
        "source_fractions": {
            key: value / len(output) for (key, value) in sorted(source_counts.items())
        },
        "omitted_source_counts": dict(omitted_sources),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def record_context(root):
    paths = context_paths(root)
    return {
        "tier_has_long": paths["tier_has_long_path"],
        "gap_token_ids": paths["gap_token_ids_path"],
        "gap_history_lengths": paths["gap_history_lengths_path"],
        "gap_definition": paths["gap_token_definition_path"],
        "feedback_token_ids": paths["feedback_token_ids_path"],
        "skip_token_ids": paths["feedback_skip_token_ids_path"],
        "feedback_history_lengths": paths["feedback_history_lengths_path"],
        "feedback_definition": paths["feedback_token_definition_path"],
    }


def prepare_rl(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variant", choices=["baseline", "hieronerec"], default="hieronerec"
    )
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--interactions",
        type=Path,
        default=Path("artifacts/clean/big_matrix_clean.parquet"),
    )
    parser.add_argument(
        "--embeddings", type=Path, default=Path("artifacts/index/items.npy")
    )
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--alignment", type=int, default=128)
    args = parser.parse_args(argv)
    root = args.data_root or Path("artifacts/datasets") / args.variant
    layout = dataset_layout(root, partitions=("train", "valid"))
    root = layout["root"]
    output = root / "rl"
    output.mkdir(exist_ok=True)
    if args.variant == "baseline":
        (meta, index) = (
            root / "index/KuaiRec.item.json",
            root / "index/KuaiRec.index.json",
        )
        (titles, descriptions) = _alignment_maps(str(meta), str(index))
        build_manifest(
            manifest_path=str(output / "manifest.json"),
            train_file=str(root / TABLES["train"]),
            eval_file=str(root / TABLES["valid"]),
            item_meta_path=str(meta),
            sid_index_path=str(index),
            next_sid_budget=80000,
            sequence_budget=22000,
            title_budget=len(titles),
            description_budget=len(descriptions),
            eval_budget=layout["rows"]["valid"],
            next_sid_selection="coverage",
            sequence_selection="coverage",
        )
    else:
        checkpoint = args.checkpoint or Path("outputs/hieronerec_sft/final_checkpoint")
        run(
            candidates_main,
            interactions=args.interactions,
            sft_provenance=root / "provenance/train_400k.parquet",
            user_split=root / "user_split.parquet",
            sid_index=root / "index/KuaiRec.index.json",
            item_meta=root / "index/KuaiRec.item.json",
            output_dir=output,
            new_rounds=9,
            overlap_rounds=6,
            overlap_hard_cap=0.6,
            threads=args.threads,
        )
        train_table = output / "train/KuaiRec_tree_rl_candidates.parquet"
        provenance = output / "provenance/train_candidates.parquet"
        features(
            root,
            args.interactions,
            args.embeddings,
            args.threads,
            args.workers,
            train_table,
            provenance,
        )
        run(
            records_main,
            checkpoint=checkpoint,
            train_table=train_table,
            train_provenance=provenance,
            user_split=root / "user_split.parquet",
            sid_index=root / "index/KuaiRec.index.json",
            item_meta=root / "index/KuaiRec.item.json",
            output=output / "candidates",
            report=output / "records.json",
            **record_context(output),
        )
        run(
            pool_main,
            input=output / "candidates",
            output=output / "records",
            report=output / "pool.json",
            alignment=args.alignment,
        )
        run(
            validation_main,
            checkpoint=checkpoint,
            table=root / TABLES["valid"],
            offset=layout["offsets"]["valid"],
            user_split=root / "user_split.parquet",
            output=output / "valid",
            report=output / "validation.json",
            **record_context(root),
        )
    (output / "protocol.json").write_text(
        json.dumps(
            {
                "protocol": "user_disjoint",
                "variant": args.variant,
                "data_root": str(root),
                "checkpoint": str(
                    args.checkpoint
                    or Path("outputs") / (args.variant + "_sft") / "final_checkpoint"
                ),
            },
            indent=2,
        )
        + "\n"
    )
