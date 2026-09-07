from __future__ import annotations

import argparse
import ast
import json
import re
import shutil
from collections import Counter, deque
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.model_selection import train_test_split

ALIGNMENT_TEXT_MAX_CHARS = 320
CSV_FIELDS = (
    "user_id",
    "history_item_title",
    "item_title",
    "history_item_id",
    "item_id",
    "history_item_sid",
    "item_sid",
)
LIST_FIELDS = {"history_item_title", "history_item_id", "history_item_sid"}
PARQUET_SCHEMA = pa.schema(
    [
        ("user_id", pa.string()),
        ("history_item_title", pa.string()),
        ("item_title", pa.string()),
        ("history_item_id", pa.string()),
        ("item_id", pa.int64()),
        ("history_item_sid", pa.string()),
        ("item_sid", pa.string()),
    ]
)


class ParquetSink:
    def __init__(self, path: Path, batch_rows: int = 16384) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.batch_rows = batch_rows
        self.columns: dict[str, list[Any]] = {name: [] for name in CSV_FIELDS}
        self.writer = pq.ParquetWriter(
            path,
            PARQUET_SCHEMA,
            compression="zstd",
            use_dictionary=True,
            write_statistics=True,
        )

    def writerow(self, row: dict[str, Any]) -> None:
        for name in CSV_FIELDS:
            value = row[name]
            self.columns[name].append(repr(value) if name in LIST_FIELDS else value)
        if len(self.columns["item_id"]) >= self.batch_rows:
            self.flush()

    def flush(self) -> None:
        if not self.columns["item_id"]:
            return
        table = pa.Table.from_pydict(self.columns, schema=PARQUET_SCHEMA)
        self.writer.write_table(table)
        self.columns = {name: [] for name in CSV_FIELDS}

    def close(self) -> None:
        self.flush()
        self.writer.close()


def sql_quote(path: Path) -> str:
    return chr(39) + str(path).replace(chr(39), chr(39) * 2) + chr(39)


def valid_text(value: Any) -> str:
    if value is None:
        return ""
    text = " ".join(str(value).replace("\n", " ").split()).strip()
    if not text or text.upper() in {"UNKNOWN", "NULL", "N/A", "NONE"}:
        return ""
    return text


def write_item_files(
    con: duckdb.DuckDBPyConnection, clean_dir: Path, index_dir: Path
) -> dict[str, Any]:
    captions = clean_dir / "kuairec_caption_category_clean.parquet"
    categories = clean_dir / "video_raw_categories_multi_clean.parquet"
    rows = con.execute(
        f"""
        WITH c AS (
          SELECT *, row_number() OVER (PARTITION BY video_id ORDER BY video_id) AS rn
          FROM read_parquet({sql_quote(captions)})
        ), cat AS (
          SELECT video_id,
                 first(root_name ORDER BY prob DESC NULLS LAST, category_level) AS root_name,
                 first(parent_name ORDER BY prob DESC NULLS LAST, category_level) AS parent_name,
                 first(category_name ORDER BY prob DESC NULLS LAST, category_level) AS category_name
          FROM read_parquet({sql_quote(categories)})
          GROUP BY video_id
        )
        SELECT c.video_id, c.manual_cover_text, c.caption, c.topic_tag,
               c.first_level_category_name, c.second_level_category_name,
               c.third_level_category_name, cat.root_name, cat.parent_name, cat.category_name
        FROM c LEFT JOIN cat USING (video_id)
        WHERE c.rn = 1 ORDER BY c.video_id
        """
    ).fetchall()
    items: dict[str, dict[str, Any]] = {}
    quality = {
        "videos": len(rows),
        "manual_title": 0,
        "caption_title": 0,
        "category_fallback": 0,
        "empty_after_fallback": 0,
    }
    for row in rows:
        (
            video_id,
            manual,
            caption,
            topic,
            first,
            second,
            third,
            root,
            parent,
            category,
        ) = row
        title = valid_text(manual)
        if title:
            quality["manual_title"] += 1
        else:
            title = valid_text(caption)
            if title:
                quality["caption_title"] += 1
        if not title:
            parts = [
                valid_text(x) for x in (first, second, third, root, parent, category)
            ]
            title = " / ".join(dict.fromkeys((x for x in parts if x)))
            quality["category_fallback"] += 1
        if not title:
            title = f"KuaiRec video {video_id}"
            quality["empty_after_fallback"] += 1
        description = valid_text(caption) or title
        tags = valid_text(topic)
        if tags and tags not in description:
            description = f"{description} {tags}".strip()
        items[str(int(video_id))] = {
            "title": title,
            "description": description,
            "video_id": int(video_id),
            "source": "KuaiRec 2.0 big_matrix + caption/category metadata",
        }
    alignment_groups: dict[str, list[str]] = {}
    for item_id, item in items.items():
        title = item["title"]
        description = item["description"]
        alignment_text = (
            title if description == title else f"{title}\nDescription: {description}"
        )
        alignment_text = alignment_text[:ALIGNMENT_TEXT_MAX_CHARS].rstrip()
        item["alignment_text"] = alignment_text
        alignment_groups.setdefault(alignment_text, []).append(item_id)
    duplicate_alignment_records = sum(
        (len(group) for group in alignment_groups.values() if len(group) > 1)
    )
    for alignment_text, group in alignment_groups.items():
        if len(group) > 1:
            for item_id in group:
                items[item_id]["alignment_text"] = (
                    f"{alignment_text}\nVideo ID: {item_id}"
                )
    quality["duplicate_title_records"] = len(items) - len(
        {item["title"] for item in items.values()}
    )
    quality["duplicate_alignment_records_before_id_suffix"] = (
        duplicate_alignment_records
    )
    quality["unique_alignment_texts"] = len(
        {item["alignment_text"] for item in items.values()}
    )
    quality["alignment_text_max_chars"] = ALIGNMENT_TEXT_MAX_CHARS
    index_dir.mkdir(parents=True, exist_ok=True)
    item_path = index_dir / "KuaiRec.item.json"
    item_path.write_text(
        json.dumps(items, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {"path": str(item_path), **quality}


def row_for(
    history_ids: list[int],
    target_id: int,
    titles: dict[int, str],
    sid_map: dict[str, list[str]],
) -> dict[str, Any] | None:
    target_sid_tokens = sid_map.get(str(target_id))
    if not target_sid_tokens or len(target_sid_tokens) < 3:
        return None
    history_sid_tokens = []
    for item_id in history_ids:
        tokens = sid_map.get(str(item_id))
        if tokens and len(tokens) >= 3:
            history_sid_tokens.append("".join(tokens))
        else:
            return None
    target_sid = "".join(target_sid_tokens)
    return {
        "user_id": "",
        "history_item_title": [
            titles.get(i, f"KuaiRec video {i}") for i in history_ids
        ],
        "item_title": titles.get(target_id, f"KuaiRec video {target_id}"),
        "history_item_id": history_ids,
        "item_id": target_id,
        "history_item_sid": history_sid_tokens,
        "item_sid": target_sid,
    }


TABLES = {
    "train": "train/KuaiRec_400k.parquet",
    "valid": "valid/KuaiRec.parquet",
    "test": "test/KuaiRec.parquet",
}
PROVENANCE = {
    "train": "provenance/train_400k.parquet",
    "valid": "provenance/valid.parquet",
    "test": "provenance/test.parquet",
}


def user_ids(path):
    values = pq.read_table(path, columns=["user_id"]).column("user_id").to_pylist()
    return {int(str(value).removeprefix("K")) for value in values}


def load_users(path):
    frame = pq.read_table(path, columns=["user_id", "split"]).to_pandas()
    if frame["user_id"].duplicated().any() or set(frame["split"]) != {
        "train",
        "valid",
        "test",
    }:
        raise ValueError(
            "user_split.parquet must assign every user to exactly one of train/valid/test"
        )
    return {
        split: set(map(int, frame.loc[frame["split"] == split, "user_id"]))
        for split in TABLES
    }


def check_users(table, split_path, partition):
    actual = user_ids(table)
    allowed = load_users(split_path)[partition]
    if not actual or not actual.issubset(allowed):
        raise ValueError(
            f"{partition} table contains users outside the frozen {partition} partition"
        )


def dataset_layout(root, partitions=("train", "valid", "test")):
    root = Path(root).resolve()
    metadata = json.loads((root / "split.json").read_text())
    if metadata["protocol"]["name"] != "KuaiRec user-disjoint next-item":
        raise ValueError("Expected the frozen user-disjoint data protocol")
    users = load_users(root / "user_split.parquet")
    (rows, offsets, offset) = ({}, {}, 0)
    for split, relative in TABLES.items():
        path = root / relative
        rows[split] = pq.read_metadata(path).num_rows
        offsets[split] = offset
        offset += rows[split]
        if split in partitions:
            actual = user_ids(path)
            if actual != users[split]:
                raise ValueError(
                    f"{split} table does not match the frozen user partition"
                )
        if rows[split] != metadata["model_rows"][split]:
            raise ValueError(f"{split} row count differs from split.json")
    return {
        "root": root,
        "rows": rows,
        "offsets": offsets,
        "total": offset,
        "history_window": metadata["protocol"]["history_window"],
    }


def context_paths(root):
    root = Path(root)
    return {
        "tier_feature_path": str(root / "tier/sid_tier_features.f16.npy"),
        "tier_has_long_path": str(root / "tier/sid_tier_has_long.npy"),
        "gap_token_ids_path": str(root / "gap/gap_token_ids.u8.npy"),
        "gap_history_lengths_path": str(root / "gap/gap_history_lengths.u8.npy"),
        "gap_token_definition_path": str(root / "gap/gap_tokens.json"),
        "feedback_token_ids_path": str(root / "feedback/feedback_token_ids.u8.npy"),
        "feedback_skip_token_ids_path": str(root / "feedback/skip_token_ids.u8.npy"),
        "feedback_history_lengths_path": str(
            root / "feedback/feedback_history_lengths.u8.npy"
        ),
        "feedback_token_definition_path": str(root / "feedback/feedback_tokens.json"),
    }


BIG_COLUMNS = "user_id, video_id, play_duration, video_duration, time, date, timestamp, watch_ratio"
CAP_COLUMNS = "video_id, manual_cover_text, caption, topic_tag, first_level_category_id, first_level_category_name, second_level_category_id, second_level_category_name, third_level_category_id, third_level_category_name"


def relation(con: duckdb.DuckDBPyConnection, path: Path) -> str:
    if path.suffix == ".parquet":
        return f"read_parquet({sql_quote(path)})"
    return f"read_csv_auto({sql_quote(path)}, header=true, sample_size=-1)"


def scalar(con: duckdb.DuckDBPyConnection, sql: str) -> int:
    value = con.execute(sql).fetchone()[0]
    return int(value or 0)


def write_parquet(con: duckdb.DuckDBPyConnection, sql: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    con.execute(
        f"COPY ({sql}) TO {sql_quote(path)} (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 100000)"
    )


def clean_main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    data = args.input_dir.resolve()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("PRAGMA threads=8")

    def input_path(name: str) -> Path:
        parquet = data / f"{name}.parquet"
        csv = data / f"{name}.csv"
        if parquet.exists():
            return parquet
        if csv.exists():
            return csv
        raise FileNotFoundError(f"missing KuaiRec table: {parquet} or {csv}")

    paths = {
        "big_matrix": input_path("big_matrix"),
        "user_features_raw": input_path("user_features_raw"),
        "kuairec_caption_category": input_path("kuairec_caption_category"),
        "video_raw_categories_multi": input_path("video_raw_categories_multi"),
    }
    rel = {name: relation(con, path) for (name, path) in paths.items()}
    users_sql = f"""
        SELECT * FROM {rel["user_features_raw"]}
        WHERE user_id IS NOT NULL
        QUALIFY row_number() OVER (PARTITION BY user_id ORDER BY user_id) = 1
    """
    captions_sql = f"""
        SELECT
            try_cast(video_id AS BIGINT) AS video_id,
            manual_cover_text, caption, topic_tag, first_level_category_id,
            first_level_category_name, second_level_category_id,
            second_level_category_name, third_level_category_id,
            third_level_category_name
        FROM {rel["kuairec_caption_category"]}
        WHERE try_cast(video_id AS BIGINT) IS NOT NULL
        QUALIFY row_number() OVER (
            PARTITION BY try_cast(video_id AS BIGINT)
            ORDER BY (caption IS NULL), (trim(coalesce(caption, '')) = ''), video_id
        ) = 1
    """
    categories_sql = f"""
        SELECT * FROM {rel["video_raw_categories_multi"]}
        WHERE video_id IS NOT NULL
    """
    interactions_sql = f"""
        SELECT {BIG_COLUMNS}
        FROM {rel["big_matrix"]} b
        WHERE b.user_id IS NOT NULL
          AND b.video_id IS NOT NULL
          AND b.timestamp IS NOT NULL AND isfinite(b.timestamp) AND b.timestamp > 0
          AND b.play_duration IS NOT NULL AND b.play_duration >= 0
          AND b.video_duration IS NOT NULL AND b.video_duration > 0
          AND b.watch_ratio IS NOT NULL AND isfinite(b.watch_ratio) AND b.watch_ratio >= 0
          AND EXISTS (SELECT 1 FROM ({users_sql}) u WHERE u.user_id = b.user_id)
          AND EXISTS (SELECT 1 FROM ({captions_sql}) v WHERE v.video_id = b.video_id)
        QUALIFY row_number() OVER (
            PARTITION BY b.user_id, b.video_id, b.play_duration, b.video_duration,
                         b.time, b.date, b.timestamp, b.watch_ratio
            ORDER BY b.timestamp, b.video_id
        ) = 1
    """
    raw_count = scalar(con, f"SELECT count(*) FROM {rel['big_matrix']}")
    structural_count = scalar(
        con,
        f"""
        SELECT count(*) FROM {rel["big_matrix"]} b
        WHERE b.user_id IS NOT NULL AND b.video_id IS NOT NULL
          AND b.timestamp IS NOT NULL AND isfinite(b.timestamp) AND b.timestamp > 0
          AND b.play_duration IS NOT NULL AND b.play_duration >= 0
          AND b.video_duration IS NOT NULL AND b.video_duration > 0
          AND b.watch_ratio IS NOT NULL AND isfinite(b.watch_ratio) AND b.watch_ratio >= 0
    """,
    )
    joinable_count = scalar(
        con,
        f"""
        SELECT count(*) FROM {rel["big_matrix"]} b
        WHERE b.user_id IS NOT NULL AND b.video_id IS NOT NULL
          AND b.timestamp IS NOT NULL AND isfinite(b.timestamp) AND b.timestamp > 0
          AND b.play_duration IS NOT NULL AND b.play_duration >= 0
          AND b.video_duration IS NOT NULL AND b.video_duration > 0
          AND b.watch_ratio IS NOT NULL AND isfinite(b.watch_ratio) AND b.watch_ratio >= 0
          AND EXISTS (SELECT 1 FROM ({users_sql}) u WHERE u.user_id = b.user_id)
          AND EXISTS (SELECT 1 FROM ({captions_sql}) v WHERE v.video_id = b.video_id)
    """,
    )
    dedup_count = scalar(con, f"SELECT count(*) FROM ({interactions_sql})")
    outputs = {
        "big_matrix": out / "big_matrix_clean.parquet",
        "user_features_raw": out / "user_features_raw_clean.parquet",
        "kuairec_caption_category": out / "kuairec_caption_category_clean.parquet",
        "video_raw_categories_multi": out / "video_raw_categories_multi_clean.parquet",
    }
    write_parquet(con, interactions_sql, outputs["big_matrix"])
    write_parquet(con, users_sql, outputs["user_features_raw"])
    write_parquet(con, captions_sql, outputs["kuairec_caption_category"])
    write_parquet(con, categories_sql, outputs["video_raw_categories_multi"])
    report: dict[str, Any] = {
        "input_dir": str(data),
        "output_dir": str(out),
        "policy": {
            "drop_null_or_invalid_interactions": True,
            "drop_unknown_user_or_video": True,
            "drop_exact_duplicate_interaction_rows": True,
            "retain_replay_events": True,
            "retain_watch_ratio_above_one": True,
            "retain_zero_play_duration": True,
            "metadata_caption_fallback": "category_or_empty_caption",
        },
        "counts": {
            "raw_big_matrix": raw_count,
            "structurally_valid_big_matrix": structural_count,
            "joinable_big_matrix_before_dedup": joinable_count,
            "clean_big_matrix": dedup_count,
            "removed_structural": raw_count - structural_count,
            "removed_unknown_or_unjoinable": structural_count - joinable_count,
            "removed_exact_duplicates": joinable_count - dedup_count,
            "users_clean": scalar(con, f"SELECT count(*) FROM ({users_sql})"),
            "captions_clean": scalar(con, f"SELECT count(*) FROM ({captions_sql})"),
            "categories_clean": scalar(con, f"SELECT count(*) FROM ({categories_sql})"),
        },
        "outputs": {name: str(path) for (name, path) in outputs.items()},
    }
    write_item_files(con, out, out / "index")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


TRAIN_ROWS = 400000
CORE_FIELDS = (
    "gender",
    "age_range",
    "user_active_degree",
    "is_photo_author",
    "follow_user_num_range",
    "fans_user_num_range",
    "friend_user_num_range",
    "register_days_range",
)


def build_user_split(profile_path: Path, seed: int) -> pd.DataFrame:
    profiles = pd.read_csv(profile_path)
    if len(profiles) != profiles["user_id"].nunique():
        raise ValueError("raw UserProfile must contain exactly one row per user")
    profiles = profiles.sort_values("user_id", kind="mergesort").reset_index(drop=True)
    strata = (
        profiles[["gender", "age_range", "user_active_degree"]]
        .fillna("UNKNOWN")
        .astype(str)
        .agg("|".join, axis=1)
    )
    counts = Counter(strata)
    strata = strata.map(lambda value: value if counts[value] >= 10 else "RARE")
    (train, heldout) = train_test_split(
        profiles, test_size=0.2, random_state=seed, shuffle=True, stratify=strata
    )
    heldout_strata = strata.loc[heldout.index]
    (valid, test) = train_test_split(
        heldout, test_size=0.5, random_state=seed, shuffle=True, stratify=heldout_strata
    )
    pieces = []
    for name, frame in (("train", train), ("valid", valid), ("test", test)):
        part = frame[["user_id"]].copy()
        part["split"] = name
        pieces.append(part)
    result = pd.concat(pieces, ignore_index=True).sort_values(
        "user_id", kind="mergesort"
    )
    expected = {"train": 5740, "valid": 718, "test": 718}
    if result["split"].value_counts().to_dict() != expected:
        raise RuntimeError(
            f"unexpected user split sizes: {result['split'].value_counts().to_dict()}"
        )
    return result


def create_tables(
    con: duckdb.DuckDBPyConnection,
    interactions: Path,
    user_split_path: Path,
    train_rows: int = TRAIN_ROWS,
) -> None:
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE ordered AS
        SELECT b.user_id, b.video_id, b.timestamp, b.play_duration, b.watch_ratio,
               s.split,
               row_number() OVER (
                 PARTITION BY b.user_id
                 ORDER BY b.timestamp, b.video_id, b.play_duration, b.watch_ratio
               ) AS rn,
               count(*) OVER (PARTITION BY b.user_id) AS n
        FROM read_parquet({sql_quote(interactions)}) b
        JOIN read_parquet({sql_quote(user_split_path)}) s USING (user_id)
        WHERE b.watch_ratio > 1.0
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE train_targets AS
        WITH ranked AS (
          SELECT *, row_number() OVER (
            ORDER BY hash(user_id, timestamp, video_id, play_duration, watch_ratio),
                     user_id, timestamp, video_id, play_duration, watch_ratio
          ) AS sample_rank
          FROM ordered
          WHERE split='train' AND rn >= 2 AND rn <= n - 2
        )
        SELECT * FROM ranked WHERE sample_rank <= {int(train_rows)}
        """
    )


def write_provenance(con: duckdb.DuckDBPyConnection, output: Path) -> dict[str, str]:
    provenance = output / "provenance"
    provenance.mkdir(parents=True, exist_ok=True)
    paths = {
        "train": provenance / "train_400k.parquet",
        "valid": provenance / "valid.parquet",
        "test": provenance / "test.parquet",
    }
    con.execute(
        f"""
        COPY (
          SELECT sample_rank, user_id, rn AS positive_rn, n AS positive_count,
                 video_id AS target_video_id, timestamp AS target_timestamp,
                 play_duration, watch_ratio
          FROM train_targets ORDER BY sample_rank
        ) TO {sql_quote(paths["train"])} (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    for split, rn_expr in (("valid", "n-1"), ("test", "n")):
        con.execute(
            f"""
            COPY (
              SELECT user_id, rn AS positive_rn, n AS positive_count,
                     video_id AS target_video_id, timestamp AS target_timestamp,
                     play_duration, watch_ratio
              FROM ordered WHERE split='{split}' AND rn={rn_expr} ORDER BY user_id
            ) TO {sql_quote(paths[split])} (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
    return {name: str(path) for (name, path) in paths.items()}


def write_samples(
    con: duckdb.DuckDBPyConnection,
    sid_map: dict[str, list[str]],
    item_path: Path,
    output: Path,
    history_window: int,
    expected_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    items = json.loads(item_path.read_text(encoding="utf-8"))
    titles = {int(key): str(value["title"]) for (key, value) in items.items()}
    sinks = {
        "train": ParquetSink(output / "train" / "KuaiRec_400k.parquet"),
        "valid": ParquetSink(output / "valid" / "KuaiRec.parquet"),
        "test": ParquetSink(output / "test" / "KuaiRec.parquet"),
    }
    selected = {
        (int(user), int(rn))
        for (user, rn) in con.execute(
            "SELECT user_id, rn FROM train_targets"
        ).fetchall()
    }
    counts = {"train": 0, "valid": 0, "test": 0}
    current_user: int | None = None
    history: deque[int] = deque(maxlen=history_window)
    query = "SELECT user_id, video_id, split, rn, n FROM ordered ORDER BY user_id, rn"
    for user, video, split, rn, n in con.execute(query).fetchall():
        (user, video, rn, n) = (int(user), int(video), int(rn), int(n))
        if user != current_user:
            current_user = user
            history.clear()
        destination = None
        if split == "train" and (user, rn) in selected:
            destination = "train"
        elif split == "valid" and rn == n - 1:
            destination = "valid"
        elif split == "test" and rn == n:
            destination = "test"
        if destination is not None and history:
            row = row_for(list(history), video, titles, sid_map)
            if row is None:
                raise RuntimeError(f"missing SID coverage for user={user}, rn={rn}")
            row["user_id"] = f"K{user}"
            sinks[destination].writerow(row)
            counts[destination] += 1
        history.append(video)
    for sink in sinks.values():
        sink.close()
    if expected_counts is not None and counts != expected_counts:
        raise RuntimeError(f"unexpected model-table row counts: {counts}")
    return counts


def distribution_audit(profile_path: Path, split: pd.DataFrame) -> dict[str, Any]:
    profiles = pd.read_csv(profile_path).merge(
        split, on="user_id", how="inner", validate="one_to_one"
    )
    report: dict[str, Any] = {}
    for field in CORE_FIELDS:
        table = pd.crosstab(
            profiles[field].fillna("UNKNOWN"), profiles["split"], normalize="columns"
        )
        report[field] = {
            "cardinality": int(profiles[field].nunique(dropna=False)),
            "max_abs_valid_train_pp": float(
                (table["valid"] - table["train"]).abs().max() * 100
            ),
            "max_abs_test_train_pp": float(
                (table["test"] - table["train"]).abs().max() * 100
            ),
        }
    return report


def split_main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean-dir", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--sid-index", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--history-window", type=int, default=50)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(
            "output directory must be empty; use data.recode to share a frozen split"
        )
    output.mkdir(parents=True, exist_ok=True)
    user_split = build_user_split(args.profile, args.seed)
    user_split_path = output / "user_split.parquet"
    pq.write_table(
        pa.Table.from_pandas(user_split, preserve_index=False),
        user_split_path,
        compression="zstd",
    )
    con = duckdb.connect()
    con.execute(f"PRAGMA threads={args.threads}")
    item_quality = write_item_files(con, args.clean_dir.resolve(), output / "index")
    destination_index = output / "index" / "KuaiRec.index.json"
    shutil.copy2(args.sid_index, destination_index)
    create_tables(
        con, args.clean_dir.resolve() / "big_matrix_clean.parquet", user_split_path
    )
    provenance = write_provenance(con, output)
    counts = write_samples(
        con,
        json.loads(destination_index.read_text(encoding="utf-8")),
        Path(item_quality["path"]),
        output,
        args.history_window,
        {"train": TRAIN_ROWS, "valid": 718, "test": 718},
    )
    report = {
        "protocol": {
            "name": "KuaiRec user-disjoint next-item",
            "user_split": "80/10/10, stratified by gender|age_range|activity; rare strata merged",
            "seed": args.seed,
            "positive_filter": "watch_ratio > 1.0",
            "train_targets": "train users only; rn=2..n-2; stable hash top 400000",
            "valid_target": "validation users only; penultimate positive event",
            "test_target": "test users only; final positive event",
            "history_window": args.history_window,
        },
        "user_counts": user_split["split"].value_counts().to_dict(),
        "model_rows": counts,
        "distribution_audit": distribution_audit(args.profile, user_split),
        "profile_fields": list(CORE_FIELDS),
        "provenance": provenance,
        "item_quality": item_quality,
    }
    (output / "split.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


TOKEN_RE = re.compile("^<([a-z])_(\\d+)>$")
SPLITS = {
    "train": Path("train/KuaiRec_400k.parquet"),
    "valid": Path("valid/KuaiRec.parquet"),
    "test": Path("test/KuaiRec.parquet"),
}


def load_sid_index(path: Path) -> tuple[dict[str, list[str]], dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    expected = [str(index) for index in range(len(raw))]
    if sorted(raw, key=int) != expected:
        raise ValueError("SID index keys must be contiguous item ids starting at zero")
    lengths: Counter[int] = Counter()
    full_paths: Counter[str] = Counter()
    level_usage: list[set[int]] = []
    for item_id in expected:
        tokens = raw[item_id]
        if not isinstance(tokens, list) or len(tokens) < 3:
            raise ValueError(f"item {item_id} has fewer than three SID tokens")
        for level, token in enumerate(tokens):
            match = TOKEN_RE.fullmatch(str(token))
            expected_prefix = chr(ord("a") + level)
            if match is None or match.group(1) != expected_prefix:
                raise ValueError(
                    f"item {item_id} has malformed level-{level} token: {token!r}"
                )
            while len(level_usage) <= level:
                level_usage.append(set())
            level_usage[level].add(int(match.group(2)))
        joined = "".join(tokens)
        full_paths[joined] += 1
        lengths[len(tokens)] += 1
    report = {
        "items": len(raw),
        "path_length_counts": {
            str(key): value for (key, value) in sorted(lengths.items())
        },
        "level_usage": [len(values) for values in level_usage],
        "unique_final_paths": len(full_paths),
        "collision_extras": len(raw) - len(full_paths),
        "collision_groups": sum((value > 1 for value in full_paths.values())),
        "max_collision_bucket": max(full_paths.values()),
    }
    return (raw, report)


def rewrite_table(
    source: Path, destination: Path, sid_index: dict[str, list[str]]
) -> dict[str, Any]:
    parquet = pq.ParquetFile(source)
    schema = parquet.schema_arrow
    required = {"history_item_id", "item_id", "history_item_sid", "item_sid"}
    if not required.issubset(schema.names):
        raise ValueError(
            f"{source} is missing columns: {sorted(required - set(schema.names))}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    writer = pq.ParquetWriter(
        destination,
        schema,
        compression="zstd",
        use_dictionary=True,
        write_statistics=True,
    )
    rows = 0
    max_history = 0
    try:
        for batch in parquet.iter_batches(batch_size=16384):
            table = pa.Table.from_batches([batch], schema=schema)
            history_ids_raw = table.column("history_item_id").to_pylist()
            target_ids = table.column("item_id").to_pylist()
            history_sids: list[str] = []
            target_sids: list[str] = []
            for encoded_history, target_id in zip(
                history_ids_raw, target_ids, strict=True
            ):
                history_ids = ast.literal_eval(str(encoded_history))
                if not isinstance(history_ids, list):
                    raise ValueError("history_item_id must decode to a list")
                max_history = max(max_history, len(history_ids))
                try:
                    history_sids.append(
                        repr(
                            [
                                "".join(sid_index[str(int(item_id))])
                                for item_id in history_ids
                            ]
                        )
                    )
                    target_sids.append("".join(sid_index[str(int(target_id))]))
                except KeyError as error:
                    raise ValueError(
                        f"item id is missing from the new SID index: {error}"
                    ) from error
            history_pos = schema.get_field_index("history_item_sid")
            target_pos = schema.get_field_index("item_sid")
            table = table.set_column(
                history_pos,
                schema.field(history_pos),
                pa.array(history_sids, type=pa.string()),
            )
            table = table.set_column(
                target_pos,
                schema.field(target_pos),
                pa.array(target_sids, type=pa.string()),
            )
            writer.write_table(table)
            rows += table.num_rows
    finally:
        writer.close()
    if rows != parquet.metadata.num_rows:
        raise RuntimeError(
            f"row count changed for {source}: {parquet.metadata.num_rows} -> {rows}"
        )
    return {
        "rows": rows,
        "row_groups": pq.ParquetFile(destination).num_row_groups,
        "max_history": max_history,
    }


def recode_main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--sid-index", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.source_root.resolve() == args.output_root.resolve():
        parser.error("output-root must not overwrite the frozen source root")
    if args.output_root.exists() and any(args.output_root.iterdir()):
        parser.error(f"output-root is not empty: {args.output_root}")
    (sid_index, sid_report) = load_sid_index(args.sid_index)
    source_item = args.source_root / "index/KuaiRec.item.json"
    item_meta = json.loads(source_item.read_text(encoding="utf-8"))
    if set(item_meta) != set(sid_index):
        raise ValueError(
            "new SID index and frozen item metadata have different item ids"
        )
    args.output_root.mkdir(parents=True, exist_ok=True)
    table_report: dict[str, Any] = {}
    for split, relative_path in SPLITS.items():
        table_report[split] = rewrite_table(
            args.source_root / relative_path,
            args.output_root / relative_path,
            sid_index,
        )
    for name in ("user_split.parquet", "split.json"):
        shutil.copy2(args.source_root / name, args.output_root / name)
    index_dir = args.output_root / "index"
    index_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_item, index_dir / "KuaiRec.item.json")
    shutil.copy2(args.sid_index, index_dir / "KuaiRec.index.json")
    shutil.copytree(
        args.source_root / "provenance",
        args.output_root / "provenance",
        dirs_exist_ok=True,
    )
    report = {
        "operation": "SID-only recode of frozen KuaiRec HierOneRec task rows",
        "source_root": str(args.source_root),
        "output_root": str(args.output_root),
        "sid_index_source": str(args.sid_index),
        "sid": sid_report,
        "tables": table_report,
        "frozen_columns": [
            "user_id",
            "history_item_title",
            "item_title",
            "history_item_id",
            "item_id",
        ],
        "rewritten_columns": ["history_item_sid", "item_sid"],
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


def run(function, **options):
    command = []
    for key, value in options.items():
        if value is None or value is False:
            continue
        command.append("--" + key.replace("_", "-"))
        if value is not True:
            command.append(str(value))
    return function(command)


def features(
    root,
    interactions,
    embeddings,
    threads,
    workers,
    train_table=None,
    train_provenance=None,
):
    from data.features import feedback_main, gap_main, tier_main

    root = Path(root)
    common = {
        "interactions": interactions,
        "history_window": 50,
        "threads": threads,
        "workers": workers,
    }
    for split in TABLES:
        common[split + "_table"] = root / TABLES[split]
        common[split + "_provenance"] = root / PROVENANCE[split]
    if train_table is not None:
        common["train_table"] = train_table
        common["train_provenance"] = train_provenance
    output = root / "rl" if train_table is not None else root
    run(
        tier_main,
        **common,
        embeddings=embeddings,
        sid_index=root / "index/KuaiRec.index.json",
        code_offset=1,
        output_dir=output / "tier",
    )
    run(
        gap_main,
        **common,
        boundaries_seconds="10,30,300,1800,3600,21600",
        output_dir=output / "gap",
    )
    run(
        feedback_main,
        **common,
        fit_provenance=root / PROVENANCE["train"],
        output_dir=output / "feedback",
    )


def write_info(root):
    root = Path(root)
    index = json.loads((root / "index/KuaiRec.index.json").read_text())
    items = json.loads((root / "index/KuaiRec.item.json").read_text())
    rows = [
        "\t".join(
            [
                "".join(tokens),
                str(items[item]["title"]).replace("\t", " ").replace("\n", " "),
                item,
            ]
        )
        for (item, tokens) in index.items()
    ]
    (root / "info").mkdir(exist_ok=True)
    (root / "info/KuaiRec.txt").write_text("\n".join(rows) + "\n")


def prepare_sft(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean-dir", type=Path, default=Path("artifacts/clean"))
    parser.add_argument(
        "--profile", type=Path, default=Path("artifacts/raw/user_features_raw.csv")
    )
    parser.add_argument(
        "--baseline-index", type=Path, default=Path("artifacts/index/baseline.json")
    )
    parser.add_argument(
        "--hierarchical-index",
        type=Path,
        default=Path("artifacts/index/hieronerec.json"),
    )
    parser.add_argument(
        "--embeddings", type=Path, default=Path("artifacts/index/items.npy")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/datasets"))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    (baseline, hierarchical) = (
        args.output_dir / "baseline",
        args.output_dir / "hieronerec",
    )
    run(
        split_main,
        clean_dir=args.clean_dir,
        profile=args.profile,
        sid_index=args.baseline_index,
        output_dir=baseline,
        threads=args.threads,
    )
    run(
        recode_main,
        source_root=baseline,
        sid_index=args.hierarchical_index,
        output_root=hierarchical,
        report=hierarchical / "recode.json",
    )
    for root in (baseline, hierarchical):
        dataset_layout(root)
        write_info(root)
    features(
        hierarchical,
        args.clean_dir / "big_matrix_clean.parquet",
        args.embeddings,
        args.threads,
        args.workers,
    )
