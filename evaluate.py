# Modified for HierOneRec; derived from MiniOneRec under Apache-2.0.
from __future__ import annotations

import argparse
import json
import math
import warnings
from collections import Counter
from pathlib import Path
from typing import Callable, List

import numpy as np
import pandas as pd
import torch
from accelerate import Accelerator
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
    LogitsProcessorList,
)
from transformers.generation import LogitsProcessor

from data.dataset import TABLES, context_paths, dataset_layout
from training.common import set_seed
from training.datasets import EvalSidDataset, GapFeedbackEvalSidDataset
from training.model import (
    SidTierQwen2ForCausalLM,
    load_feedback_definition,
    load_feedback_sidecars,
    load_gap_definition,
    load_gap_sidecars,
)


class ConstrainedLogitsProcessor(LogitsProcessor):
    def __init__(
        self,
        prefix_allowed_tokens_fn: Callable[[int, torch.Tensor], List[int]],
        num_beams: int,
        base_model: str | None = None,
        eos_token_id: int | None = None,
    ) -> None:
        self._prefix_allowed_tokens_fn = prefix_allowed_tokens_fn
        self._num_beams = num_beams
        self.count = 0
        self.base_model = base_model or ""
        self.eos_token_id = eos_token_id
        self.prefix_index = 4 if "gpt2" in self.base_model.lower() else 3

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor
    ) -> torch.FloatTensor:
        scores = torch.nn.functional.log_softmax(scores, dim=-1)
        mask = torch.full_like(scores, float("-inf"))
        for batch_id, beam_sent in enumerate(
            input_ids.view(-1, self._num_beams, input_ids.shape[-1])
        ):
            for beam_id, sent in enumerate(beam_sent):
                hash_key = (
                    sent[-self.prefix_index :]
                    if self.count == 0
                    else sent[-self.count :]
                )
                allowed = self._prefix_allowed_tokens_fn(batch_id, hash_key.tolist())
                if not allowed:
                    warnings.warn(
                        f"No valid tokens found for hash_key {hash_key.tolist()} at step {self.count}."
                    )
                    if self.eos_token_id is not None:
                        mask[
                            batch_id * self._num_beams + beam_id, self.eos_token_id
                        ] = 0
                    continue
                mask[batch_id * self._num_beams + beam_id, allowed] = 0
        self.count += 1
        return scores + mask


TOPK = (1, 3, 5, 10, 20, 50)


def normalize_sid(value: object) -> str:
    return str(value).strip('"\n ')


def load_sid_group_sizes(
    index_path: str | Path,
) -> tuple[dict[str, int], dict[str, int]]:
    index = json.loads(Path(index_path).read_text(encoding="utf-8"))
    if not isinstance(index, dict) or not index:
        raise ValueError(f"invalid or empty SID index: {index_path}")
    sid_counts: Counter[str] = Counter()
    for item_id, tokens in index.items():
        if isinstance(tokens, list):
            sid = "".join((str(token) for token in tokens))
        else:
            sid = normalize_sid(tokens)
        if not sid:
            raise ValueError(f"empty SID for item {item_id} in {index_path}")
        sid_counts[sid] += 1
    colliding = [size for size in sid_counts.values() if size > 1]
    audit = {
        "index_items": len(index),
        "unique_sid_paths": len(sid_counts),
        "collision_extras": len(index) - len(sid_counts),
        "collision_groups": len(colliding),
        "collision_items": sum(colliding),
        "max_collision_group": max(sid_counts.values()),
    }
    return (dict(sid_counts), audit)


def cce_for_sample(
    predictions: list[str],
    target: str,
    sid_group_sizes: dict[str, int],
    topk_values: list[int],
) -> tuple[dict[int, float], dict[int, float]]:
    try:
        target_rank = predictions.index(target)
    except ValueError:
        target_rank = None
    item_hr: dict[int, float] = {}
    item_ndcg: dict[int, float] = {}
    if target_rank is None:
        for topk in topk_values:
            item_hr[topk] = 0.0
            item_ndcg[topk] = 0.0
        return (item_hr, item_ndcg)
    target_group_size = sid_group_sizes[target]
    preceding_items = sum((sid_group_sizes[sid] for sid in predictions[:target_rank]))
    for topk in topk_values:
        effective = min(target_group_size, max(0, topk - preceding_items))
        item_hr[topk] = effective / target_group_size
        item_ndcg[topk] = (
            sum(
                (
                    1.0 / math.log2(preceding_items + offset + 1)
                    for offset in range(1, effective + 1)
                )
            )
            / target_group_size
        )
    return (item_hr, item_ndcg)


def compute_metrics(samples, index_path):
    if not samples:
        raise ValueError("Cannot evaluate an empty prediction set")
    (groups, audit) = load_sid_group_sizes(index_path)
    beams = len(samples[0]["predict"])
    topk = [k for k in TOPK if k <= beams]
    hr = {k: 0.0 for k in topk}
    ndcg = {k: 0.0 for k in topk}
    collision_targets = 0
    for sample in samples:
        predictions = [normalize_sid(value) for value in sample["predict"]]
        if len(predictions) != beams or len(set(predictions)) != beams:
            raise ValueError(
                "Every prediction list must contain the requested number of unique SID paths"
            )
        if any((sid not in groups for sid in predictions)):
            raise ValueError("A predicted SID is absent from the item index")
        output = sample["output"]
        target = normalize_sid(output[0] if isinstance(output, list) else output)
        if target not in groups:
            raise ValueError("A target SID is absent from the item index")
        (sample_hr, sample_ndcg) = cce_for_sample(predictions, target, groups, topk)
        collision_targets += int(groups[target] > 1)
        for k in topk:
            hr[k] += sample_hr[k]
            ndcg[k] += sample_ndcg[k]
    return {
        "samples": len(samples),
        "num_beams": beams,
        "primary_metric_unit": "item",
        "ItemHR": {str(k): value / len(samples) for (k, value) in hr.items()},
        "ItemNDCG": {str(k): value / len(samples) for (k, value) in ndcg.items()},
        "index_audit": audit,
        "targets_in_collision_groups": collision_targets,
    }


def evaluate(args, layout):
    set_seed(42)
    accelerator = Accelerator()
    device = accelerator.device
    root = layout["root"]
    model_class = (
        SidTierQwen2ForCausalLM
        if args.variant == "hieronerec"
        else AutoModelForCausalLM
    )
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = (
        model_class.from_pretrained(args.checkpoint, torch_dtype=dtype)
        .to(device)
        .eval()
    )
    model.config.use_cache = True
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    table = pd.read_parquet(root / TABLES[args.split])
    table["_source_index"] = np.arange(len(table))
    table = table.iloc[
        accelerator.process_index :: accelerator.num_processes
    ].reset_index(drop=True)
    offset = layout["offsets"][args.split]
    kwargs = {}
    tier_features = tier_has_long = None
    if args.variant == "hieronerec":
        paths = context_paths(root)
        (gap_tokens, gap_bounds, gap_pad) = load_gap_definition(
            paths["gap_token_definition_path"]
        )
        (gap_ids, gap_lengths) = load_gap_sidecars(
            paths["gap_token_ids_path"],
            paths["gap_history_lengths_path"],
            gap_tokens,
            gap_pad,
        )
        (watch, watch_bounds, skip, skip_bounds, fb_pad) = load_feedback_definition(
            paths["feedback_token_definition_path"]
        )
        (watch_ids, skip_ids, lengths) = load_feedback_sidecars(
            paths["feedback_token_ids_path"],
            paths["feedback_skip_token_ids_path"],
            paths["feedback_history_lengths_path"],
            watch,
            skip,
            fb_pad,
        )
        for key, expected in [
            ("kuairec_gap_tokens", gap_tokens),
            ("kuairec_gap_boundaries_seconds", gap_bounds),
            ("kuairec_feedback_tokens", watch),
            ("kuairec_feedback_boundaries", watch_bounds),
            ("kuairec_skip_tokens", skip),
            ("kuairec_skip_boundaries", skip_bounds),
        ]:
            if list(getattr(model.config, key, [])) != expected:
                raise ValueError(f"checkpoint context mismatch: {key}")
        kwargs = dict(
            gap_token_ids=gap_ids,
            gap_history_lengths=gap_lengths,
            gap_tokens=gap_tokens,
            gap_offset=offset,
            gap_source_index_column="_source_index",
            feedback_token_ids=watch_ids,
            skip_token_ids=skip_ids,
            feedback_history_lengths=lengths,
            feedback_tokens=watch,
            skip_tokens=skip,
            feedback_offset=offset,
        )
        tier_features = np.load(paths["tier_feature_path"], mmap_mode="r")
        tier_has_long = np.load(paths["tier_has_long_path"], mmap_mode="r")
        if (
            len(tier_features) != layout["total"]
            or tier_features.shape[1] != model.config.sid_tier_input_dim
        ):
            raise ValueError("SID-Tier features do not match the dataset/checkpoint")
        if (
            tokenizer.convert_tokens_to_ids(model.config.sid_tier_token)
            != model.config.sid_tier_token_id
        ):
            raise ValueError("SID-Tier token mismatch")
    dataset_class = (
        GapFeedbackEvalSidDataset if args.variant == "hieronerec" else EvalSidDataset
    )
    dataset = dataset_class(
        train_file=table,
        tokenizer=tokenizer,
        max_len=2560,
        category="videos",
        test=True,
        seed=42,
        **kwargs,
    )
    index = json.loads((root / "index/KuaiRec.index.json").read_text())
    semantic_ids = list(dict.fromkeys(("".join(tokens) for tokens in index.values())))
    prefixes = [
        tokenizer("### Response:\n" + sid + "\n").input_ids for sid in semantic_ids
    ]
    prefix_index = 3
    if any(
        (tokens[:prefix_index] != prefixes[0][:prefix_index] for tokens in prefixes)
    ):
        raise ValueError("inconsistent response token prefix")
    trie = {}
    for tokens in prefixes:
        tokens = tokens + [tokenizer.eos_token_id]
        for i in range(prefix_index, len(tokens)):
            key = tuple(tokens[:i] if i == prefix_index else tokens[prefix_index:i])
            trie.setdefault(key, set()).add(tokens[i])

    def allowed(batch_id, ids):
        if (
            args.variant == "hieronerec"
            and ids
            and (ids[-1] == model.config.sid_tier_token_id)
        ):
            ids = prefixes[0][:prefix_index]
        return sorted(trie.get(tuple(map(int, ids)), ()))

    records = dataset.get_all()
    for start in range(0, len(dataset), args.batch_size):
        batch = [
            dict(dataset[i])
            for i in range(start, min(len(dataset), start + args.batch_size))
        ]
        tier_kwargs = {}
        if tier_features is not None:
            rows = [
                offset + int(table.iloc[i]["_source_index"])
                for i in range(start, start + len(batch))
            ]
            active = np.asarray([bool(tier_has_long[row]) for row in rows])
            values = np.zeros((len(rows), tier_features.shape[1]), dtype=np.float32)
            for i, row in enumerate(rows):
                if active[i]:
                    batch[i]["input_ids"] = batch[i]["input_ids"] + [
                        model.config.sid_tier_token_id
                    ]
                    batch[i]["attention_mask"] = batch[i]["attention_mask"] + [1]
                    values[i] = tier_features[row]
            tier_kwargs = {
                "tier_features": torch.from_numpy(values).to(device),
                "tier_mask": torch.from_numpy(active).to(device),
            }
        inputs = tokenizer.pad(batch, padding=True, return_tensors="pt").to(device)
        config = GenerationConfig(
            num_beams=args.num_beams,
            num_return_sequences=args.num_beams,
            length_penalty=0.0,
            do_sample=False,
            temperature=1.0,
            repetition_penalty=1.0,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            max_new_tokens=256,
            top_k=None,
            top_p=None,
        )
        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                **tier_kwargs,
                generation_config=config,
                logits_processor=LogitsProcessorList(
                    [
                        ConstrainedLogitsProcessor(
                            allowed, args.num_beams, eos_token_id=tokenizer.eos_token_id
                        )
                    ]
                ),
                return_dict_in_generate=True,
                output_scores=True,
                use_model_defaults=False,
            )
        predictions = tokenizer.batch_decode(
            generated.sequences[:, inputs["input_ids"].shape[1] :],
            skip_special_tokens=True,
        )
        for i in range(len(batch)):
            records[start + i]["predict"] = [
                x.split("Response:\n")[-1].strip()
                for x in predictions[i * args.num_beams : (i + 1) * args.num_beams]
            ]
            records[start + i]["row_id"] = int(table.iloc[start + i]["_source_index"])
            records[start + i].pop("dedup", None)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / f"predictions-{accelerator.process_index}.json").write_text(
        json.dumps(records, ensure_ascii=False) + "\n"
    )
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        merged = []
        for rank in range(accelerator.num_processes):
            merged.extend(
                json.loads((args.output_dir / f"predictions-{rank}.json").read_text())
            )
        merged.sort(key=lambda row: row["row_id"])
        if [row["row_id"] for row in merged] != list(range(layout["rows"][args.split])):
            raise ValueError("evaluation rows missing or duplicated")
        path = args.output_dir / "predictions.json"
        path.write_text(json.dumps(merged, ensure_ascii=False) + "\n")
        print(
            json.dumps(
                compute_metrics(merged, root / "index/KuaiRec.index.json"), indent=2
            )
        )
    accelerator.wait_for_everyone()


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variant", choices=["baseline", "hieronerec"], default="hieronerec"
    )
    parser.add_argument("--checkpoint")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--split", choices=["valid", "test"], default="test")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/evaluation"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-beams", type=int, default=50)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    args.checkpoint = args.checkpoint or str(
        Path("outputs") / (args.variant + "_sft") / "final_checkpoint"
    )
    layout = dataset_layout(
        args.data_root or Path("artifacts/datasets") / args.variant,
        partitions=(args.split,),
    )
    if args.check:
        print(
            json.dumps(
                {
                    "variant": args.variant,
                    "split": args.split,
                    "offset": layout["offsets"][args.split],
                    "samples": layout["rows"][args.split],
                },
                indent=2,
            )
        )
        return
    evaluate(args, layout)


if __name__ == "__main__":
    main()
