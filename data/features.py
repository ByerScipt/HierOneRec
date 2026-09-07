from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import re
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pyarrow.parquet as pq

tier_FIRST_SID_RE = re.compile("^<a_(\\d+)>$")
tier__event_users: np.ndarray | None = None
tier__event_items: np.ndarray | None = None
tier__user_starts: np.ndarray | None = None
tier__user_ends: np.ndarray | None = None
tier__item_tiers: np.ndarray | None = None
tier__active_codes: np.ndarray | None = None
tier__target_rows: dict[tuple[int, int], int] | None = None
tier__feature_path: str | None = None
tier__has_long_path: str | None = None
tier__long_length_path: str | None = None
tier__num_rows = 0
tier__num_codes = 0
tier__num_tiers = 0
tier__history_window = 0


def tier_sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def tier_first_sid_code(tokens: list[str]) -> int:
    if not tokens:
        raise ValueError("item has no SID tokens")
    match = tier_FIRST_SID_RE.fullmatch(tokens[0])
    if match is None:
        raise ValueError(f"unexpected first-level SID token: {tokens[0]!r}")
    return int(match.group(1))


def tier_build_item_tiers(
    embeddings_path: Path,
    sid_index_path: Path,
    num_codes: int,
    num_tiers: int,
    tier_binning: str,
    code_offset: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    embeddings = np.load(embeddings_path, mmap_mode="r")
    if embeddings.ndim != 2:
        raise ValueError(f"expected 2-D item embeddings, got {embeddings.shape}")
    sid_map = json.loads(sid_index_path.read_text(encoding="utf-8"))
    expected_ids = [str(index) for index in range(embeddings.shape[0])]
    if sorted(sid_map, key=int) != expected_ids:
        raise ValueError(
            "SID index and embedding rows are not the same contiguous item IDs"
        )
    first_codes_raw = np.asarray(
        [
            tier_first_sid_code(sid_map[str(index)])
            for index in range(embeddings.shape[0])
        ],
        dtype=np.int32,
    )
    first_codes = first_codes_raw - code_offset
    if first_codes.min() < 0 or first_codes.max() >= num_codes:
        raise ValueError(
            f"first-level SID outside internal 0..{num_codes - 1} after code_offset={code_offset}: raw_min={first_codes_raw.min()}, raw_max={first_codes_raw.max()}"
        )
    first_codes = first_codes.astype(np.int16)
    values = np.asarray(embeddings, dtype=np.float32)
    cluster_sizes = np.bincount(first_codes, minlength=num_codes)
    active_codes = np.flatnonzero(cluster_sizes > 0)
    empty_codes = np.flatnonzero(cluster_sizes == 0)
    prototypes = np.zeros((num_codes, values.shape[1]), dtype=np.float32)
    np.add.at(prototypes, first_codes, values)
    prototypes[active_codes] /= cluster_sizes[active_codes, None]
    item_norms = np.linalg.norm(values, axis=1, keepdims=True)
    active_prototypes = prototypes[active_codes]
    prototype_norms = np.linalg.norm(active_prototypes, axis=1, keepdims=True)
    if np.any(item_norms == 0) or np.any(prototype_norms == 0):
        raise ValueError("zero-norm item embedding or active SID prototype")
    similarities = values / item_norms @ (active_prototypes / prototype_norms).T
    similarities = np.clip(similarities, -1.0, 1.0)
    if tier_binning == "equal_width":
        tier_edges = np.linspace(-1.0, 1.0, num_tiers + 1)
        active_item_tiers = np.floor((similarities + 1.0) * (num_tiers / 2.0)).astype(
            np.int16
        )
        np.clip(active_item_tiers, 0, num_tiers - 1, out=active_item_tiers)
    elif tier_binning == "global_quantile":
        tier_edges = np.quantile(similarities, np.linspace(0.0, 1.0, num_tiers + 1))
        if len(np.unique(tier_edges)) != len(tier_edges):
            raise ValueError(
                f"quantile tier edges are not unique: {tier_edges.tolist()}"
            )
        active_item_tiers = np.searchsorted(
            tier_edges[1:-1], similarities, side="right"
        ).astype(np.int16)
    else:
        raise ValueError(f"unsupported tier binning: {tier_binning}")
    item_tiers = np.full((values.shape[0], num_codes), -1, dtype=np.int16)
    item_tiers[:, active_codes] = active_item_tiers
    tier_occupancy = np.bincount(active_item_tiers.ravel(), minlength=num_tiers)
    similarity_quantiles = np.quantile(
        similarities, [0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0]
    )
    report = {
        "items": int(values.shape[0]),
        "embedding_dim": int(values.shape[1]),
        "num_codes": num_codes,
        "sid_code_offset": code_offset,
        "raw_first_code_range": [
            int(first_codes_raw.min()),
            int(first_codes_raw.max()),
        ],
        "internal_first_code_range": [int(first_codes.min()), int(first_codes.max())],
        "active_codes": int(len(active_codes)),
        "empty_codes": empty_codes.astype(int).tolist(),
        "num_tiers": num_tiers,
        "tier_binning": tier_binning,
        "cluster_size": {
            "active_min": int(cluster_sizes[active_codes].min()),
            "active_median": float(np.median(cluster_sizes[active_codes])),
            "max": int(cluster_sizes.max()),
        },
        "similarity_quantiles": {
            key: float(value)
            for (key, value) in zip(
                (
                    "min",
                    "p01",
                    "p05",
                    "p10",
                    "p25",
                    "p50",
                    "p75",
                    "p90",
                    "p95",
                    "p99",
                    "max",
                ),
                similarity_quantiles,
                strict=True,
            )
        },
        "tier_occupancy": tier_occupancy.astype(int).tolist(),
        "tier_edges": tier_edges.tolist(),
    }
    return (item_tiers, report)


def tier_load_split_targets(
    provenance_path: Path, model_table_path: Path, split: str, offset: int
) -> tuple[dict[tuple[int, int], int], dict[str, Any]]:
    provenance = pq.read_table(
        provenance_path, columns=["user_id", "positive_rn", "target_video_id"]
    ).to_pandas()
    provenance = provenance.sort_values(
        ["user_id", "positive_rn"], kind="mergesort"
    ).reset_index(drop=True)
    model_rows = pq.read_table(
        model_table_path, columns=["user_id", "item_id"]
    ).to_pandas()
    model_users = (
        model_rows["user_id"].str.removeprefix("K").astype(np.int64).to_numpy()
    )
    model_items = model_rows["item_id"].astype(np.int64).to_numpy()
    expected_users = provenance["user_id"].astype(np.int64).to_numpy()
    expected_items = provenance["target_video_id"].astype(np.int64).to_numpy()
    if len(model_rows) != len(provenance):
        raise ValueError(
            f"{split} row-count mismatch: model={len(model_rows)}, provenance={len(provenance)}"
        )
    if not np.array_equal(model_users, expected_users) or not np.array_equal(
        model_items, expected_items
    ):
        bad = np.flatnonzero(
            (model_users != expected_users) | (model_items != expected_items)
        )
        example = int(bad[0]) if len(bad) else -1
        raise ValueError(
            f"{split} Parquet order does not match frozen provenance at row {example}"
        )
    mapping: dict[tuple[int, int], list[int]] = {}
    for row, (user_id, rn) in enumerate(
        zip(provenance["user_id"], provenance["positive_rn"], strict=True)
    ):
        mapping.setdefault((int(user_id), int(rn)), []).append(offset + row)
    return (
        mapping,
        {
            "split": split,
            "offset": offset,
            "rows": len(provenance),
            "end": offset + len(provenance),
            "provenance": str(provenance_path),
            "model_table": str(model_table_path),
        },
    )


def tier__process_user_groups(group_indices: list[int]) -> dict[str, Any]:
    assert tier__event_users is not None
    assert tier__event_items is not None
    assert tier__user_starts is not None
    assert tier__user_ends is not None
    assert tier__item_tiers is not None
    assert tier__active_codes is not None
    assert tier__target_rows is not None
    assert tier__feature_path is not None
    assert tier__has_long_path is not None
    assert tier__long_length_path is not None
    features = np.lib.format.open_memmap(
        tier__feature_path,
        mode="r+",
        dtype=np.float16,
        shape=(tier__num_rows, tier__num_codes * tier__num_tiers),
    )
    has_long = np.lib.format.open_memmap(
        tier__has_long_path, mode="r+", dtype=np.bool_, shape=(tier__num_rows,)
    )
    long_lengths = np.lib.format.open_memmap(
        tier__long_length_path, mode="r+", dtype=np.int32, shape=(tier__num_rows,)
    )
    active_codes = tier__active_codes
    targets_seen = 0
    targets_with_long = 0
    for group_index in group_indices:
        start = int(tier__user_starts[group_index])
        end = int(tier__user_ends[group_index])
        user_id = int(tier__event_users[start])
        sequence = tier__event_items[start:end]
        histogram = np.zeros((tier__num_codes, tier__num_tiers), dtype=np.uint16)
        for position, item_id_raw in enumerate(sequence):
            if position > tier__history_window:
                old_item = int(sequence[position - tier__history_window - 1])
                histogram[active_codes, tier__item_tiers[old_item, active_codes]] += 1
            rn = position + 1
            output_rows = tier__target_rows.get((user_id, rn), [])
            if not output_rows:
                continue
            long_length = max(0, position - tier__history_window)
            for output_row in output_rows:
                long_lengths[output_row] = long_length
                targets_seen += 1
                if long_length == 0:
                    features[output_row] = 0
                    has_long[output_row] = False
                else:
                    features[output_row] = (
                        (histogram.astype(np.float32) / float(long_length))
                        .reshape(-1)
                        .astype(np.float16)
                    )
                    has_long[output_row] = True
                    targets_with_long += 1
    features.flush()
    has_long.flush()
    long_lengths.flush()
    return {
        "targets_seen": targets_seen,
        "targets_with_long": targets_with_long,
        "users": len(group_indices),
    }


def tier_main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--interactions", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--sid-index", type=Path, required=True)
    parser.add_argument("--train-provenance", type=Path, required=True)
    parser.add_argument("--valid-provenance", type=Path, required=True)
    parser.add_argument("--test-provenance", type=Path, required=True)
    parser.add_argument("--train-table", type=Path, required=True)
    parser.add_argument("--valid-table", type=Path, required=True)
    parser.add_argument("--test-table", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-codes", type=int, default=256)
    parser.add_argument(
        "--code-offset",
        type=int,
        default=1,
        help="subtract this from external SID code numbers before Tier array indexing",
    )
    parser.add_argument("--num-tiers", type=int, default=8)
    parser.add_argument(
        "--tier-binning",
        choices=("equal_width", "global_quantile"),
        default="global_quantile",
    )
    parser.add_argument("--history-window", type=int, default=50)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    if args.num_codes <= 0 or args.num_tiers <= 1 or args.history_window <= 0:
        parser.error("num-codes, num-tiers and history-window must be positive")
    if args.threads <= 0 or args.workers <= 0:
        parser.error("threads and workers must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (item_tiers, prototype_report) = tier_build_item_tiers(
        args.embeddings,
        args.sid_index,
        args.num_codes,
        args.num_tiers,
        args.tier_binning,
        args.code_offset,
    )
    split_specs = (
        ("train", args.train_provenance, args.train_table),
        ("valid", args.valid_provenance, args.valid_table),
        ("test", args.test_provenance, args.test_table),
    )
    target_rows: dict[tuple[int, int], int] = {}
    split_reports: list[dict[str, Any]] = []
    offset = 0
    for split, provenance, model_table in split_specs:
        (mapping, report) = tier_load_split_targets(
            provenance, model_table, split, offset
        )
        overlap = target_rows.keys() & mapping.keys()
        if overlap:
            raise ValueError(
                f"target keys overlap between splits: {next(iter(overlap))}"
            )
        target_rows.update(mapping)
        split_reports.append(report)
        offset = report["end"]
    num_rows = offset
    feature_path = args.output_dir / "sid_tier_features.f16.npy"
    has_long_path = args.output_dir / "sid_tier_has_long.npy"
    long_length_path = args.output_dir / "sid_tier_long_lengths.i32.npy"
    np.lib.format.open_memmap(
        feature_path,
        mode="w+",
        dtype=np.float16,
        shape=(num_rows, args.num_codes * args.num_tiers),
    ).flush()
    np.lib.format.open_memmap(
        has_long_path, mode="w+", dtype=np.bool_, shape=(num_rows,)
    ).flush()
    np.lib.format.open_memmap(
        long_length_path, mode="w+", dtype=np.int32, shape=(num_rows,)
    ).flush()
    con = duckdb.connect()
    con.execute(f"PRAGMA threads={args.threads}")
    quoted = str(args.interactions.resolve()).replace("'", "''")
    ordered = con.execute(
        f"""
        SELECT user_id::BIGINT AS user_id, video_id::BIGINT AS video_id
        FROM read_parquet('{quoted}')
        WHERE watch_ratio > 1.0
        ORDER BY user_id, timestamp, video_id, play_duration, watch_ratio
        """
    ).fetchnumpy()
    event_users = np.asarray(ordered["user_id"], dtype=np.int64)
    event_items = np.asarray(ordered["video_id"], dtype=np.int32)
    if len(event_users) == 0:
        raise ValueError("positive interaction table is empty")
    if event_items.min() < 0 or event_items.max() >= item_tiers.shape[0]:
        raise ValueError(
            "interaction contains a video_id outside the frozen item embedding rows"
        )
    user_starts = np.flatnonzero(np.r_[True, event_users[1:] != event_users[:-1]])
    user_ends = np.r_[user_starts[1:], len(event_users)]
    global \
        tier__event_users, \
        tier__event_items, \
        tier__user_starts, \
        tier__user_ends, \
        tier__item_tiers, \
        tier__active_codes
    global \
        tier__target_rows, \
        tier__feature_path, \
        tier__has_long_path, \
        tier__long_length_path
    global tier__num_rows, tier__num_codes, tier__num_tiers, tier__history_window
    tier__event_users = event_users
    tier__event_items = event_items
    tier__user_starts = user_starts
    tier__user_ends = user_ends
    tier__item_tiers = item_tiers
    tier__active_codes = np.flatnonzero(np.any(item_tiers >= 0, axis=0))
    tier__target_rows = target_rows
    tier__feature_path = str(feature_path)
    tier__has_long_path = str(has_long_path)
    tier__long_length_path = str(long_length_path)
    tier__num_rows = num_rows
    tier__num_codes = args.num_codes
    tier__num_tiers = args.num_tiers
    tier__history_window = args.history_window
    worker_count = min(args.workers, len(user_starts))
    groups = [
        chunk.tolist()
        for chunk in np.array_split(np.arange(len(user_starts)), worker_count)
        if len(chunk)
    ]
    context = mp.get_context("fork")
    with context.Pool(worker_count) as pool:
        worker_reports = pool.map(tier__process_user_groups, groups)
    targets_seen = sum((report["targets_seen"] for report in worker_reports))
    targets_with_long = sum((report["targets_with_long"] for report in worker_reports))
    if targets_seen != num_rows:
        raise RuntimeError(
            f"generated {targets_seen} target features, expected {num_rows}"
        )
    has_long = np.load(has_long_path, mmap_mode="r")
    long_lengths = np.load(long_length_path, mmap_mode="r")
    if int(has_long.sum()) != targets_with_long:
        raise RuntimeError("has-long mask disagrees with worker accounting")
    quantiles = np.quantile(
        long_lengths, [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0]
    )
    report = {
        "method": "GLASS SID-Tier causal feature precomputation",
        "protocol": {
            "positive_filter": "watch_ratio > 1.0",
            "event_order": "user_id, timestamp, video_id, play_duration, watch_ratio",
            "short_history": f"most recent H{args.history_window}",
            "long_history": f"all positive events strictly before the recent H{args.history_window}",
            "tier_range": [-1.0, 1.0],
            "tier_binning": args.tier_binning,
            "sid_code_offset": args.code_offset,
            "histogram_normalization": "divide every prototype histogram by causal long-history length",
            "feature_order": "train, valid, test; exact model-facing Parquet row order",
        },
        "prototype_audit": prototype_report,
        "splits": split_reports,
        "positive_events": int(len(event_users)),
        "users": int(len(user_starts)),
        "targets": num_rows,
        "targets_with_long_history": targets_with_long,
        "targets_with_long_history_ratio": targets_with_long / num_rows,
        "long_history_length_quantiles": {
            key: float(value)
            for (key, value) in zip(
                ("min", "p10", "p25", "p50", "p75", "p90", "p95", "p99", "max"),
                quantiles,
                strict=True,
            )
        },
        "outputs": {
            "features": str(feature_path),
            "features_shape": [num_rows, args.num_codes * args.num_tiers],
            "features_dtype": "float16",
            "has_long": str(has_long_path),
            "long_lengths": str(long_length_path),
        },
        "inputs": {
            "interactions": str(args.interactions),
            "embeddings": str(args.embeddings),
            "embeddings_sha256": tier_sha256(args.embeddings),
            "sid_index": str(args.sid_index),
            "sid_index_sha256": tier_sha256(args.sid_index),
        },
    }
    report_path = args.output_dir / "sid_tier_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


gap_DEFAULT_BOUNDARIES = (10.0, 30.0, 300.0, 1800.0, 3600.0, 21600.0)
gap_DEFAULT_TOKENS = (
    "<|gap_start|>",
    "<|gap_lt_10s|>",
    "<|gap_10s_30s|>",
    "<|gap_30s_5m|>",
    "<|gap_5m_30m|>",
    "<|gap_30m_1h|>",
    "<|gap_1h_6h|>",
    "<|gap_ge_6h|>",
)
gap_PAD_GAP_ID = np.iinfo(np.uint8).max
gap__event_users: np.ndarray | None = None
gap__event_items: np.ndarray | None = None
gap__event_max_idle_gaps: np.ndarray | None = None
gap__user_ids: np.ndarray | None = None
gap__user_starts: np.ndarray | None = None
gap__user_ends: np.ndarray | None = None
gap__target_users: np.ndarray | None = None
gap__target_rns: np.ndarray | None = None
gap__target_items: np.ndarray | None = None
gap__target_input_starts: np.ndarray | None = None
gap__gap_ids_path: str | None = None
gap__lengths_path: str | None = None
gap__boundaries: np.ndarray | None = None
gap__history_window = 0


def gap_load_split(
    provenance_path: Path, model_table_path: Path, split: str, offset: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    available = set(pq.read_schema(provenance_path).names)
    columns = ["user_id", "positive_rn", "target_video_id"]
    if "input_start_rn" in available:
        columns.append("input_start_rn")
    provenance = pq.read_table(provenance_path, columns=columns).to_pandas()
    provenance = provenance.sort_values(
        ["user_id", "positive_rn"], kind="mergesort"
    ).reset_index(drop=True)
    model_rows = pq.read_table(
        model_table_path, columns=["user_id", "item_id"]
    ).to_pandas()
    model_users = (
        model_rows["user_id"].str.removeprefix("K").astype(np.int64).to_numpy()
    )
    model_items = model_rows["item_id"].astype(np.int64).to_numpy()
    users = provenance["user_id"].astype(np.int64).to_numpy()
    rns = provenance["positive_rn"].astype(np.int64).to_numpy()
    items = provenance["target_video_id"].astype(np.int64).to_numpy()
    input_starts = (
        provenance["input_start_rn"].astype(np.int64).to_numpy()
        if "input_start_rn" in provenance
        else np.zeros(len(provenance), dtype=np.int64)
    )
    if len(model_rows) != len(provenance):
        raise ValueError(
            f"{split} row-count mismatch: model={len(model_rows)}, provenance={len(provenance)}"
        )
    mismatch = (model_users != users) | (model_items != items)
    if np.any(mismatch):
        raise ValueError(
            f"{split} model/provenance mismatch at row {int(np.flatnonzero(mismatch)[0])}"
        )
    return (
        users,
        rns,
        items,
        input_starts,
        {
            "split": split,
            "offset": offset,
            "rows": len(users),
            "end": offset + len(users),
            "provenance": str(provenance_path),
            "model_table": str(model_table_path),
            "variable_input_starts": bool(np.any(input_starts)),
        },
    )


def gap__process_rows(row_indices: list[int]) -> dict[str, Any]:
    assert gap__event_users is not None
    assert gap__event_items is not None
    assert gap__event_max_idle_gaps is not None
    assert gap__user_ids is not None
    assert gap__user_starts is not None
    assert gap__user_ends is not None
    assert gap__target_users is not None
    assert gap__target_rns is not None
    assert gap__target_items is not None
    assert gap__target_input_starts is not None
    assert gap__gap_ids_path is not None
    assert gap__lengths_path is not None
    assert gap__boundaries is not None
    gap_ids = np.lib.format.open_memmap(
        gap__gap_ids_path,
        mode="r+",
        dtype=np.uint8,
        shape=(len(gap__target_users), gap__history_window),
    )
    lengths = np.lib.format.open_memmap(
        gap__lengths_path, mode="r+", dtype=np.uint8, shape=(len(gap__target_users),)
    )
    min_gap = float("inf")
    max_gap = 0.0
    zero_gaps = 0
    real_gaps = 0
    for row_index in row_indices:
        user_id = int(gap__target_users[row_index])
        user_slot = int(np.searchsorted(gap__user_ids, user_id))
        if user_slot >= len(gap__user_ids) or int(gap__user_ids[user_slot]) != user_id:
            raise KeyError(f"target user {user_id} is absent from positive events")
        user_start = int(gap__user_starts[user_slot])
        user_end = int(gap__user_ends[user_slot])
        target_index = user_start + int(gap__target_rns[row_index]) - 1
        if target_index < user_start or target_index >= user_end:
            raise IndexError(f"target row {row_index} has invalid positive_rn")
        if int(gap__event_items[target_index]) != int(gap__target_items[row_index]):
            raise ValueError(f"target item mismatch at sidecar row {row_index}")
        input_start_rn = int(gap__target_input_starts[row_index])
        history_start = (
            user_start + input_start_rn - 1
            if input_start_rn
            else max(user_start, target_index - gap__history_window)
        )
        history_length = target_index - history_start
        if history_length < 1 or history_length > gap__history_window:
            raise ValueError(
                f"invalid history length {history_length} at row {row_index}"
            )
        lengths[row_index] = history_length
        gap_ids[row_index, 0] = 0
        if history_length > 1:
            gaps = gap__event_max_idle_gaps[history_start + 1 : target_index]
            if np.any(gaps < 0):
                raise ValueError(f"negative max-idle gap at row {row_index}")
            bins = (
                np.searchsorted(gap__boundaries, gaps, side="right").astype(np.uint8)
                + 1
            )
            gap_ids[row_index, 1:history_length] = bins
            min_gap = min(min_gap, float(gaps.min()))
            max_gap = max(max_gap, float(gaps.max()))
            zero_gaps += int(np.count_nonzero(gaps == 0))
            real_gaps += len(gaps)
    gap_ids.flush()
    lengths.flush()
    return {
        "rows": len(row_indices),
        "real_gaps": real_gaps,
        "zero_gaps": zero_gaps,
        "min_gap_seconds": None if min_gap == float("inf") else min_gap,
        "max_gap_seconds": max_gap,
    }


def gap_main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--interactions", type=Path, required=True)
    parser.add_argument("--train-provenance", type=Path, required=True)
    parser.add_argument("--valid-provenance", type=Path, required=True)
    parser.add_argument("--test-provenance", type=Path, required=True)
    parser.add_argument("--train-table", type=Path, required=True)
    parser.add_argument("--valid-table", type=Path, required=True)
    parser.add_argument("--test-table", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--history-window", type=int, default=50)
    parser.add_argument(
        "--boundaries-seconds",
        default=",".join((str(x) for x in gap_DEFAULT_BOUNDARIES)),
    )
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    boundaries = np.asarray(
        [float(value) for value in args.boundaries_seconds.split(",")], dtype=np.float64
    )
    if len(boundaries) != len(gap_DEFAULT_TOKENS) - 2:
        parser.error(
            f"this frozen token vocabulary requires {len(gap_DEFAULT_TOKENS) - 2} boundaries"
        )
    if np.any(boundaries <= 0) or np.any(np.diff(boundaries) <= 0):
        parser.error("gap boundaries must be positive and strictly increasing")
    if min(args.history_window, args.threads, args.workers) <= 0:
        parser.error("history-window, threads and workers must be positive")
    split_specs = (
        ("train", args.train_provenance, args.train_table),
        ("valid", args.valid_provenance, args.valid_table),
        ("test", args.test_provenance, args.test_table),
    )
    user_parts: list[np.ndarray] = []
    rn_parts: list[np.ndarray] = []
    item_parts: list[np.ndarray] = []
    input_start_parts: list[np.ndarray] = []
    split_reports: list[dict[str, Any]] = []
    offset = 0
    for split, provenance, model_table in split_specs:
        (users, rns, items, input_starts, report) = gap_load_split(
            provenance, model_table, split, offset
        )
        user_parts.append(users)
        rn_parts.append(rns)
        item_parts.append(items)
        input_start_parts.append(input_starts)
        split_reports.append(report)
        offset = report["end"]
    target_users = np.concatenate(user_parts)
    target_rns = np.concatenate(rn_parts)
    target_items = np.concatenate(item_parts)
    target_input_starts = np.concatenate(input_start_parts)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    gap_ids_path = args.output_dir / "gap_token_ids.u8.npy"
    lengths_path = args.output_dir / "gap_history_lengths.u8.npy"
    tokens_path = args.output_dir / "gap_tokens.json"
    gap_ids = np.lib.format.open_memmap(
        gap_ids_path,
        mode="w+",
        dtype=np.uint8,
        shape=(len(target_users), args.history_window),
    )
    gap_ids[:] = gap_PAD_GAP_ID
    gap_ids.flush()
    np.lib.format.open_memmap(
        lengths_path, mode="w+", dtype=np.uint8, shape=(len(target_users),)
    ).flush()
    tokens_path.write_text(
        json.dumps(
            {
                "tokens": list(gap_DEFAULT_TOKENS),
                "start_token_id": 0,
                "real_gap_boundaries_seconds": boundaries.tolist(),
                "pad_gap_id": int(gap_PAD_GAP_ID),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    con = duckdb.connect()
    con.execute(f"PRAGMA threads={args.threads}")
    quoted = str(args.interactions.resolve()).replace("'", "''")
    ordered = con.execute(
        f"""
        WITH raw AS (
          SELECT user_id::BIGINT AS user_id, video_id::BIGINT AS video_id,
                 timestamp::DOUBLE AS timestamp, play_duration::BIGINT AS play_duration,
                 watch_ratio::DOUBLE AS watch_ratio,
                 row_number() OVER (
                   PARTITION BY user_id
                   ORDER BY timestamp, video_id, play_duration, watch_ratio
                 ) AS raw_rn,
                 lag(timestamp) OVER (
                   PARTITION BY user_id
                   ORDER BY timestamp, video_id, play_duration, watch_ratio
                 ) AS prev_raw_timestamp
          FROM read_parquet('{quoted}')
        ), assigned AS (
          SELECT *,
                 count(*) FILTER (WHERE watch_ratio > 1.0) OVER (
                   PARTITION BY user_id ORDER BY raw_rn
                   ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                 ) + (watch_ratio <= 1.0)::INT AS next_positive_rn,
                 greatest(
                   timestamp - prev_raw_timestamp - play_duration / 1000.0,
                   0.0
                 ) AS end_aligned_idle_seconds
          FROM raw
        ), segments AS (
          SELECT user_id, next_positive_rn AS positive_rn,
                 max(end_aligned_idle_seconds) AS max_idle_seconds
          FROM assigned
          GROUP BY user_id, next_positive_rn
        ), positives AS (
          SELECT user_id, video_id, raw_rn,
                 row_number() OVER (PARTITION BY user_id ORDER BY raw_rn) AS positive_rn
          FROM raw
          WHERE watch_ratio > 1.0
        )
        SELECT positive.user_id, positive.video_id,
               coalesce(segment.max_idle_seconds, 0.0)::DOUBLE AS max_idle_seconds
        FROM positives positive
        LEFT JOIN segments segment ON segment.user_id=positive.user_id
          AND segment.positive_rn=positive.positive_rn
        ORDER BY positive.user_id, positive.positive_rn
        """
    ).fetchnumpy()
    event_users = np.asarray(ordered["user_id"], dtype=np.int64)
    event_items = np.asarray(ordered["video_id"], dtype=np.int32)
    event_max_idle_gaps = np.asarray(ordered["max_idle_seconds"], dtype=np.float64)
    user_starts = np.flatnonzero(np.r_[True, event_users[1:] != event_users[:-1]])
    user_ends = np.r_[user_starts[1:], len(event_users)]
    user_ids = event_users[user_starts]
    global gap__event_users, gap__event_items, gap__event_max_idle_gaps
    global gap__user_ids, gap__user_starts, gap__user_ends
    global \
        gap__target_users, \
        gap__target_rns, \
        gap__target_items, \
        gap__target_input_starts
    global gap__gap_ids_path, gap__lengths_path, gap__boundaries, gap__history_window
    gap__event_users = event_users
    gap__event_items = event_items
    gap__event_max_idle_gaps = event_max_idle_gaps
    gap__user_ids = user_ids
    gap__user_starts = user_starts
    gap__user_ends = user_ends
    gap__target_users = target_users
    gap__target_rns = target_rns
    gap__target_items = target_items
    gap__target_input_starts = target_input_starts
    gap__gap_ids_path = str(gap_ids_path)
    gap__lengths_path = str(lengths_path)
    gap__boundaries = boundaries
    gap__history_window = args.history_window
    worker_count = min(args.workers, len(target_users))
    chunks = [
        chunk.tolist()
        for chunk in np.array_split(np.arange(len(target_users)), worker_count)
        if len(chunk)
    ]
    with mp.get_context("fork").Pool(worker_count) as pool:
        worker_reports = pool.map(gap__process_rows, chunks)
    lengths = np.load(lengths_path, mmap_mode="r")
    gap_ids = np.load(gap_ids_path, mmap_mode="r")
    expected_real_gaps = int(np.maximum(lengths.astype(np.int64) - 1, 0).sum())
    observed_real_gaps = sum((report["real_gaps"] for report in worker_reports))
    if expected_real_gaps != observed_real_gaps:
        raise RuntimeError(
            f"gap coverage mismatch: {observed_real_gaps} != {expected_real_gaps}"
        )
    valid_mask = np.arange(args.history_window)[None, :] < lengths[:, None]
    if np.any(gap_ids[valid_mask] >= len(gap_DEFAULT_TOKENS)):
        raise RuntimeError("valid sidecar cells contain an invalid gap token id")
    if np.any(gap_ids[~valid_mask] != gap_PAD_GAP_ID):
        raise RuntimeError("padding sidecar cells were unexpectedly written")
    if np.any(gap_ids[:, 0] != 0):
        raise RuntimeError("every row must start with the start-of-history token")
    counts = np.bincount(gap_ids[valid_mask], minlength=len(gap_DEFAULT_TOKENS))
    report = {
        "method": "ChronoSID-inspired max-idle session-boundary tokens adapted to positive-filtered KuaiRec HierOneRec",
        "protocol": {
            "positive_filter": "watch_ratio > 1.0",
            "raw_event_stream": "all cleaned interactions, including filtered events",
            "event_order": "user_id, timestamp, video_id, play_duration, watch_ratio",
            "raw_transition_idle_seconds": "max(0, current_timestamp - previous_timestamp - current_play_duration/1000)",
            "positive_pair_gap": "maximum raw_transition_idle_seconds from previous retained positive through current retained positive",
            "negative_idle_residual_handling": "clip to zero; never invent idle time",
            "history_window": args.history_window,
            "target_side_gap": False,
            "first_visible_event": "start-of-history token",
            "boundaries_seconds": boundaries.tolist(),
            "tokens": list(gap_DEFAULT_TOKENS),
            "pad_gap_id": int(gap_PAD_GAP_ID),
        },
        "splits": split_reports,
        "rows": len(target_users),
        "positive_events": len(event_users),
        "users": len(user_ids),
        "history_lengths": {
            "min": int(lengths.min()),
            "mean": float(lengths.mean()),
            "max": int(lengths.max()),
        },
        "token_counts": {
            token: int(count) for (token, count) in zip(gap_DEFAULT_TOKENS, counts)
        },
        "real_gaps": observed_real_gaps,
        "zero_gaps": sum((report["zero_gaps"] for report in worker_reports)),
        "checks": {
            "target_item_alignment": "all rows passed",
            "negative_gaps": 0,
            "coverage_formula_passed": True,
            "valid_cell_ids_passed": True,
            "padding_cells_passed": True,
            "start_token_per_row_passed": True,
        },
        "inputs": {"interactions": str(args.interactions)},
        "outputs": {
            "gap_token_ids": str(gap_ids_path),
            "history_lengths": str(lengths_path),
            "token_definition": str(tokens_path),
        },
    }
    report_path = args.output_dir / "gap_sidecar_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "_READY").write_text("ready\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


feedback_FEEDBACK_TOKENS = (
    "<|watch_q1|>",
    "<|watch_q2|>",
    "<|watch_q3|>",
    "<|watch_q4|>",
)
feedback_SKIP_TOKENS = (
    "<|skip_start|>",
    "<|skip_0|>",
    "<|skip_1|>",
    "<|skip_2_4|>",
    "<|skip_ge_5|>",
)
feedback_SKIP_BOUNDARIES = np.asarray([1, 2, 5], dtype=np.int64)
feedback_PAD_ID = int(np.iinfo(np.uint8).max)
feedback__event_users: np.ndarray | None = None
feedback__event_items: np.ndarray | None = None
feedback__event_feedback: np.ndarray | None = None
feedback__event_skips: np.ndarray | None = None
feedback__user_ids: np.ndarray | None = None
feedback__user_starts: np.ndarray | None = None
feedback__user_ends: np.ndarray | None = None
feedback__target_users: np.ndarray | None = None
feedback__target_rns: np.ndarray | None = None
feedback__target_items: np.ndarray | None = None
feedback__target_input_starts: np.ndarray | None = None
feedback__feedback_path: str | None = None
feedback__skip_path: str | None = None
feedback__lengths_path: str | None = None
feedback__feedback_boundaries: np.ndarray | None = None
feedback__history_window = 0


def feedback_load_split(
    provenance_path: Path, model_table_path: Path, split: str, offset: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    available = set(pq.read_schema(provenance_path).names)
    columns = ["user_id", "positive_rn", "target_video_id"]
    if "input_start_rn" in available:
        columns.append("input_start_rn")
    provenance = pq.read_table(provenance_path, columns=columns).to_pandas()
    provenance = provenance.sort_values(
        ["user_id", "positive_rn"], kind="mergesort"
    ).reset_index(drop=True)
    model_rows = pq.read_table(
        model_table_path, columns=["user_id", "item_id"]
    ).to_pandas()
    model_users = (
        model_rows["user_id"].str.removeprefix("K").astype(np.int64).to_numpy()
    )
    model_items = model_rows["item_id"].astype(np.int64).to_numpy()
    users = provenance["user_id"].astype(np.int64).to_numpy()
    rns = provenance["positive_rn"].astype(np.int64).to_numpy()
    items = provenance["target_video_id"].astype(np.int64).to_numpy()
    input_starts = (
        provenance["input_start_rn"].astype(np.int64).to_numpy()
        if "input_start_rn" in provenance
        else np.zeros(len(provenance), dtype=np.int64)
    )
    if len(model_rows) != len(provenance):
        raise ValueError(f"{split} row-count mismatch")
    mismatch = (model_users != users) | (model_items != items)
    if np.any(mismatch):
        raise ValueError(
            f"{split} model/provenance mismatch at row {int(np.flatnonzero(mismatch)[0])}"
        )
    return (
        users,
        rns,
        items,
        input_starts,
        {
            "split": split,
            "offset": offset,
            "rows": len(users),
            "end": offset + len(users),
            "provenance": str(provenance_path),
            "model_table": str(model_table_path),
            "variable_input_starts": bool(np.any(input_starts)),
        },
    )


def feedback__process_rows(row_indices: list[int]) -> dict[str, Any]:
    assert feedback__event_users is not None and feedback__event_items is not None
    assert feedback__event_feedback is not None and feedback__event_skips is not None
    assert (
        feedback__user_ids is not None
        and feedback__user_starts is not None
        and (feedback__user_ends is not None)
    )
    assert (
        feedback__target_users is not None
        and feedback__target_rns is not None
        and (feedback__target_items is not None)
    )
    assert feedback__target_input_starts is not None
    assert (
        feedback__feedback_path is not None
        and feedback__skip_path is not None
        and (feedback__lengths_path is not None)
    )
    assert feedback__feedback_boundaries is not None
    feedback_ids = np.lib.format.open_memmap(
        feedback__feedback_path,
        mode="r+",
        dtype=np.uint8,
        shape=(len(feedback__target_users), feedback__history_window),
    )
    skip_ids = np.lib.format.open_memmap(
        feedback__skip_path,
        mode="r+",
        dtype=np.uint8,
        shape=(len(feedback__target_users), feedback__history_window),
    )
    lengths = np.lib.format.open_memmap(
        feedback__lengths_path,
        mode="r+",
        dtype=np.uint8,
        shape=(len(feedback__target_users),),
    )
    visible_events = 0
    for row_index in row_indices:
        user_id = int(feedback__target_users[row_index])
        user_slot = int(np.searchsorted(feedback__user_ids, user_id))
        if (
            user_slot >= len(feedback__user_ids)
            or int(feedback__user_ids[user_slot]) != user_id
        ):
            raise KeyError(f"target user {user_id} is absent from positive events")
        user_start = int(feedback__user_starts[user_slot])
        user_end = int(feedback__user_ends[user_slot])
        target_index = user_start + int(feedback__target_rns[row_index]) - 1
        if target_index < user_start or target_index >= user_end:
            raise IndexError(f"target row {row_index} has invalid positive_rn")
        if int(feedback__event_items[target_index]) != int(
            feedback__target_items[row_index]
        ):
            raise ValueError(f"target item mismatch at sidecar row {row_index}")
        input_start_rn = int(feedback__target_input_starts[row_index])
        history_start = (
            user_start + input_start_rn - 1
            if input_start_rn
            else max(user_start, target_index - feedback__history_window)
        )
        history_length = target_index - history_start
        if history_length < 1 or history_length > feedback__history_window:
            raise ValueError(
                f"invalid history length {history_length} at row {row_index}"
            )
        lengths[row_index] = history_length
        ratios = feedback__event_feedback[history_start:target_index]
        feedback_ids[row_index, :history_length] = np.searchsorted(
            feedback__feedback_boundaries, ratios, side="right"
        ).astype(np.uint8)
        skip_ids[row_index, 0] = 0
        if history_length > 1:
            skips = feedback__event_skips[history_start + 1 : target_index]
            skip_ids[row_index, 1:history_length] = (
                np.searchsorted(feedback_SKIP_BOUNDARIES, skips, side="right") + 1
            ).astype(np.uint8)
        visible_events += history_length
    feedback_ids.flush()
    skip_ids.flush()
    lengths.flush()
    return {"rows": len(row_indices), "visible_events": visible_events}


def feedback_main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--interactions", type=Path, required=True)
    parser.add_argument("--train-provenance", type=Path, required=True)
    parser.add_argument("--valid-provenance", type=Path, required=True)
    parser.add_argument("--test-provenance", type=Path, required=True)
    parser.add_argument("--train-table", type=Path, required=True)
    parser.add_argument("--valid-table", type=Path, required=True)
    parser.add_argument("--test-table", type=Path, required=True)
    parser.add_argument("--fit-provenance", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--history-window", type=int, default=50)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    if min(args.history_window, args.threads, args.workers) <= 0:
        parser.error("history-window, threads and workers must be positive")
    split_specs = (
        ("train", args.train_provenance, args.train_table),
        ("valid", args.valid_provenance, args.valid_table),
        ("test", args.test_provenance, args.test_table),
    )
    user_parts: list[np.ndarray] = []
    rn_parts: list[np.ndarray] = []
    item_parts: list[np.ndarray] = []
    input_start_parts: list[np.ndarray] = []
    split_reports: list[dict[str, Any]] = []
    offset = 0
    for split, provenance, model_table in split_specs:
        (users, rns, items, input_starts, report) = feedback_load_split(
            provenance, model_table, split, offset
        )
        user_parts.append(users)
        rn_parts.append(rns)
        item_parts.append(items)
        input_start_parts.append(input_starts)
        split_reports.append(report)
        offset = report["end"]
    target_users = np.concatenate(user_parts)
    target_rns = np.concatenate(rn_parts)
    target_items = np.concatenate(item_parts)
    target_input_starts = np.concatenate(input_start_parts)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    feedback_path = args.output_dir / "feedback_token_ids.u8.npy"
    skip_path = args.output_dir / "skip_token_ids.u8.npy"
    lengths_path = args.output_dir / "feedback_history_lengths.u8.npy"
    definition_path = args.output_dir / "feedback_tokens.json"
    for path in (feedback_path, skip_path):
        values = np.lib.format.open_memmap(
            path,
            mode="w+",
            dtype=np.uint8,
            shape=(len(target_users), args.history_window),
        )
        values[:] = feedback_PAD_ID
        values.flush()
    np.lib.format.open_memmap(
        lengths_path, mode="w+", dtype=np.uint8, shape=(len(target_users),)
    ).flush()
    con = duckdb.connect()
    con.execute(f"PRAGMA threads={args.threads}")
    quoted = str(args.interactions.resolve()).replace("'", "''")
    ordered = con.execute(
        f"""
        WITH raw AS (
          SELECT user_id::BIGINT AS user_id, video_id::BIGINT AS video_id,
                 timestamp::DOUBLE AS timestamp, play_duration::BIGINT AS play_duration,
                 watch_ratio::DOUBLE AS watch_ratio,
                 row_number() OVER (
                   PARTITION BY user_id
                   ORDER BY timestamp, video_id, play_duration, watch_ratio
                 ) AS raw_rn
          FROM read_parquet('{quoted}')
        ), positives AS (
          SELECT user_id, video_id, watch_ratio, raw_rn,
                 row_number() OVER (PARTITION BY user_id ORDER BY raw_rn) AS positive_rn,
                 raw_rn - lag(raw_rn) OVER (PARTITION BY user_id ORDER BY raw_rn) - 1
                   AS skipped_events
          FROM raw
          WHERE watch_ratio > 1.0
        )
        SELECT user_id, video_id, watch_ratio,
               coalesce(skipped_events, 0)::BIGINT AS skipped_events
        FROM positives
        ORDER BY user_id, positive_rn
        """
    ).fetchnumpy()
    event_users = np.asarray(ordered["user_id"], dtype=np.int64)
    event_items = np.asarray(ordered["video_id"], dtype=np.int32)
    event_feedback = np.asarray(ordered["watch_ratio"], dtype=np.float64)
    event_skips = np.asarray(ordered["skipped_events"], dtype=np.int64)
    user_starts = np.flatnonzero(np.r_[True, event_users[1:] != event_users[:-1]])
    user_ends = np.r_[user_starts[1:], len(event_users)]
    user_ids = event_users[user_starts]
    fit_users = (
        set(
            map(
                int,
                pq.read_table(args.fit_provenance, columns=["user_id"])
                .column("user_id")
                .to_pylist(),
            )
        )
        if args.fit_provenance
        else set(map(int, user_parts[0]))
    )
    fit_parts = [
        event_feedback[start : end - 2]
        for (start, end) in zip(user_starts, user_ends, strict=True)
        if end - start > 2 and int(event_users[start]) in fit_users
    ]
    fit_values = np.concatenate(fit_parts)
    feedback_boundaries = np.quantile(fit_values, [0.25, 0.5, 0.75])
    if np.any(np.diff(feedback_boundaries) <= 0):
        raise ValueError(f"non-distinct feedback quantiles: {feedback_boundaries}")
    definition_path.write_text(
        json.dumps(
            {
                "feedback_tokens": list(feedback_FEEDBACK_TOKENS),
                "feedback_boundaries": feedback_boundaries.tolist(),
                "feedback_fit_scope": "train-provenance users only; exclude each user's final two targets",
                "skip_tokens": list(feedback_SKIP_TOKENS),
                "skip_start_id": 0,
                "skip_boundaries": feedback_SKIP_BOUNDARIES.tolist(),
                "pad_id": feedback_PAD_ID,
                "event_order": "user_id,timestamp,video_id,play_duration,watch_ratio",
                "positive_filter": "watch_ratio > 1.0",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    global \
        feedback__event_users, \
        feedback__event_items, \
        feedback__event_feedback, \
        feedback__event_skips
    global feedback__user_ids, feedback__user_starts, feedback__user_ends
    global \
        feedback__target_users, \
        feedback__target_rns, \
        feedback__target_items, \
        feedback__target_input_starts
    global \
        feedback__feedback_path, \
        feedback__skip_path, \
        feedback__lengths_path, \
        feedback__feedback_boundaries, \
        feedback__history_window
    (feedback__event_users, feedback__event_items) = (event_users, event_items)
    (feedback__event_feedback, feedback__event_skips) = (event_feedback, event_skips)
    (feedback__user_ids, feedback__user_starts, feedback__user_ends) = (
        user_ids,
        user_starts,
        user_ends,
    )
    (feedback__target_users, feedback__target_rns, feedback__target_items) = (
        target_users,
        target_rns,
        target_items,
    )
    feedback__target_input_starts = target_input_starts
    (feedback__feedback_path, feedback__skip_path, feedback__lengths_path) = (
        str(feedback_path),
        str(skip_path),
        str(lengths_path),
    )
    feedback__feedback_boundaries = feedback_boundaries
    feedback__history_window = args.history_window
    chunks = [
        chunk.tolist()
        for chunk in np.array_split(
            np.arange(len(target_users)), min(args.workers, len(target_users))
        )
        if len(chunk)
    ]
    with mp.get_context("fork").Pool(len(chunks)) as pool:
        worker_reports = pool.map(feedback__process_rows, chunks)
    feedback_ids = np.load(feedback_path, mmap_mode="r")
    skip_ids = np.load(skip_path, mmap_mode="r")
    lengths = np.load(lengths_path, mmap_mode="r")
    valid = np.arange(args.history_window)[None, :] < lengths[:, None]
    if np.any(feedback_ids[valid] >= len(feedback_FEEDBACK_TOKENS)):
        raise RuntimeError("unknown feedback ID in valid sidecar cells")
    if np.any(skip_ids[valid] >= len(feedback_SKIP_TOKENS)):
        raise RuntimeError("unknown skip ID in valid sidecar cells")
    if np.any(feedback_ids[~valid] != feedback_PAD_ID) or np.any(
        skip_ids[~valid] != feedback_PAD_ID
    ):
        raise RuntimeError("feedback padding audit failed")
    if np.any(skip_ids[:, 0] != 0):
        raise RuntimeError("skip-start audit failed")
    visible_events = int(lengths.astype(np.int64).sum())
    if visible_events != sum((report["visible_events"] for report in worker_reports)):
        raise RuntimeError("feedback coverage audit failed")
    feedback_counts = np.bincount(
        feedback_ids[valid], minlength=len(feedback_FEEDBACK_TOKENS)
    )
    skip_counts = np.bincount(skip_ids[valid], minlength=len(feedback_SKIP_TOKENS))
    report = {
        "experiment": "HierOneRec + causal feedback strength",
        "method": "per-positive watch-depth quartile plus intervening weak-event count",
        "splits": split_reports,
        "rows": len(target_users),
        "positive_events": len(event_users),
        "users": len(user_ids),
        "history_window": args.history_window,
        "history_lengths": {
            "min": int(lengths.min()),
            "mean": float(lengths.mean()),
            "max": int(lengths.max()),
        },
        "feedback_boundaries": feedback_boundaries.tolist(),
        "feedback_token_counts": {
            token: int(count)
            for (token, count) in zip(feedback_FEEDBACK_TOKENS, feedback_counts)
        },
        "skip_boundaries": feedback_SKIP_BOUNDARIES.tolist(),
        "skip_token_counts": {
            token: int(count)
            for (token, count) in zip(feedback_SKIP_TOKENS, skip_counts)
        },
        "visible_events": visible_events,
        "checks": {
            "target_item_alignment": "all rows passed",
            "train_only_feedback_boundaries": True,
            "target_feedback_excluded": True,
            "padding_passed": True,
            "skip_start_per_row_passed": True,
        },
        "outputs": {
            "feedback_token_ids": str(feedback_path),
            "skip_token_ids": str(skip_path),
            "history_lengths": str(lengths_path),
            "definition": str(definition_path),
        },
    }
    (args.output_dir / "feedback_sidecar_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "_READY").write_text("ready\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
