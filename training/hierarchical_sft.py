from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import transformers
from datasets import Dataset as HFDataset
from datasets import load_from_disk
from torch.utils.data import ConcatDataset, Dataset, Subset
from transformers import AutoConfig, AutoTokenizer, EarlyStoppingCallback

from training.common import LinearWithMinLRTrainer, TokenExtender, set_seed
from training.datasets import (
    BaseDataset,
    FusionSeqRecDataset,
    SidItemFeatDataset,
    SidSFTDataset,
    read_interaction_table,
)
from training.model import (
    SidTierQwen2ForCausalLM,
    interleave_gap_feedback_tokens,
    interleave_gap_tokens,
    load_feedback_definition,
    load_feedback_sidecars,
    load_gap_definition,
    load_gap_sidecars,
)

SID_TIER_TOKEN = "<|sid_tier|>"


class SidTierSFTDataset(SidSFTDataset):
    def __init__(
        self,
        train_file: str,
        tokenizer,
        tier_token_id: int,
        tier_offset: int,
        tier_has_long: np.ndarray,
        max_len: int = 512,
        sample: int = -1,
        seed: int = 42,
        category: str = "videos",
    ) -> None:
        BaseDataset.__init__(
            self,
            tokenizer=tokenizer,
            max_len=max_len,
            test=False,
            category=category,
            dedup=False,
            seed=seed,
        )
        self.tier_token_id = int(tier_token_id)
        self.tier_offset = int(tier_offset)
        self.tier_has_long = tier_has_long
        self.data = read_interaction_table(train_file)
        self.data["_tier_source_row"] = np.arange(len(self.data), dtype=np.int64)
        if sample > 0:
            self.data = self.data.sample(sample, random_state=seed)
        self.get_inputs()

    def pre(self, idx: int) -> dict[str, Any]:
        sample = super().pre(idx)
        source_row = int(self.data.iloc[idx]["_tier_source_row"])
        tier_row_id = self.tier_offset + source_row
        if tier_row_id < 0 or tier_row_id >= len(self.tier_has_long):
            raise IndexError(f"Tier row {tier_row_id} is outside feature metadata")
        if bool(self.tier_has_long[tier_row_id]):
            labels = sample["labels"]
            try:
                response_start = next(
                    (index for (index, label) in enumerate(labels) if label != -100)
                )
            except StopIteration as error:
                raise ValueError(
                    "next-SID sample has no supervised response token"
                ) from error
            for key, value in (
                ("input_ids", self.tier_token_id),
                ("attention_mask", 1),
                ("labels", -100),
            ):
                sequence = sample[key]
                sample[key] = (
                    sequence[:response_start] + [value] + sequence[response_start:]
                )
            if len(sample["input_ids"]) > self.max_len:
                for key in ("input_ids", "attention_mask", "labels"):
                    sample[key] = sample[key][-self.max_len :]
        else:
            tier_row_id = -1
        sample["tier_row_id"] = tier_row_id
        return sample


class NoTierDataset(Dataset):
    def __init__(self, dataset: Dataset) -> None:
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = dict(self.dataset[index])
        sample["tier_row_id"] = -1
        return sample


class GapSidTierSFTDataset(SidTierSFTDataset):
    def __init__(
        self,
        *args,
        gap_token_ids: np.ndarray,
        gap_history_lengths: np.ndarray,
        gap_tokens: list[str],
        gap_offset: int,
        **kwargs,
    ) -> None:
        self.gap_token_ids = gap_token_ids
        self.gap_history_lengths = gap_history_lengths
        self.gap_tokens = gap_tokens
        self.gap_offset = int(gap_offset)
        super().__init__(*args, **kwargs)

    def get_history(self, row):
        source_row = int(row["_tier_source_row"])
        sidecar_row = self.gap_offset + source_row
        (history, sids) = interleave_gap_tokens(
            row["history_item_sid"],
            sidecar_row,
            self.gap_token_ids,
            self.gap_history_lengths,
            self.gap_tokens,
        )
        target_sid = str(row["item_sid"])
        return {
            "input": f"The user has interacted with items {history} in chronological order. Can you predict the next possible item that the user may expect?",
            "output": target_sid + "\n",
            "history_str": ", ".join(sids),
            "dedup": target_sid == (sids[-1] if sids else None),
        }


class GapFeedbackSidTierSFTDataset(GapSidTierSFTDataset):
    def __init__(
        self,
        *args,
        feedback_token_ids: np.ndarray,
        skip_token_ids: np.ndarray,
        feedback_history_lengths: np.ndarray,
        feedback_tokens: list[str],
        skip_tokens: list[str],
        feedback_offset: int,
        **kwargs,
    ) -> None:
        self.feedback_token_ids = feedback_token_ids
        self.skip_token_ids = skip_token_ids
        self.feedback_history_lengths = feedback_history_lengths
        self.feedback_tokens = feedback_tokens
        self.skip_tokens = skip_tokens
        self.feedback_offset = int(feedback_offset)
        super().__init__(*args, **kwargs)

    def get_history(self, row):
        source_row = int(row["_tier_source_row"])
        sidecar_row = self.gap_offset + source_row
        (history, sids) = interleave_gap_feedback_tokens(
            row["history_item_sid"],
            sidecar_row,
            self.feedback_offset + source_row,
            self.gap_token_ids,
            self.gap_history_lengths,
            self.gap_tokens,
            self.feedback_token_ids,
            self.skip_token_ids,
            self.feedback_history_lengths,
            self.feedback_tokens,
            self.skip_tokens,
        )
        target_sid = str(row["item_sid"])
        return {
            "input": f"The user has interacted with items {history} in chronological order. Can you predict the next possible item that the user may expect?",
            "output": target_sid + "\n",
            "history_str": ", ".join(sids),
            "dedup": target_sid == (sids[-1] if sids else None),
        }


@dataclass
class SidTierDataCollator:
    tokenizer: Any
    feature_path: str
    has_long_path: str
    input_dim: int

    def __post_init__(self) -> None:
        self.features = np.load(self.feature_path, mmap_mode="r")
        self.has_long = np.load(self.has_long_path, mmap_mode="r")
        if self.features.ndim != 2 or self.features.shape[1] != self.input_dim:
            raise ValueError(
                f"Tier feature shape mismatch: {self.features.shape}, input_dim={self.input_dim}"
            )
        if len(self.has_long) != len(self.features):
            raise ValueError(
                "Tier feature matrix and has-long mask have different row counts"
            )
        self.base = transformers.DataCollatorForSeq2Seq(
            self.tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True
        )

    def __call__(self, records: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        row_ids = np.asarray(
            [int(record.pop("tier_row_id")) for record in records], dtype=np.int64
        )
        batch = self.base(records)
        active = row_ids >= 0
        if np.any(active):
            if row_ids[active].max() >= len(self.features):
                raise IndexError("batch contains an out-of-range Tier row")
            if not np.all(self.has_long[row_ids[active]]):
                raise ValueError("active Tier row points to an empty long history")
        values = np.zeros((len(records), self.input_dim), dtype=np.float32)
        if np.any(active):
            values[active] = np.asarray(
                self.features[row_ids[active]], dtype=np.float32
            )
        batch["tier_features"] = torch.from_numpy(values)
        batch["tier_mask"] = torch.from_numpy(active)
        return batch


def train(
    base_model: str,
    train_file: str,
    eval_file: str,
    output_dir: str,
    sid_index_path: str,
    item_meta_path: str,
    tier_feature_path: str,
    tier_has_long_path: str,
    tier_train_offset: int = 0,
    tier_valid_offset: int = 400000,
    tier_num_codes: int = 256,
    tier_num_tiers: int = 8,
    tier_hidden_dim: int = 256,
    tier_dropout: float = 0.1,
    gap_token_ids_path: str = "",
    gap_history_lengths_path: str = "",
    gap_token_definition_path: str = "",
    gap_train_offset: int = 0,
    gap_valid_offset: int = 400000,
    feedback_token_ids_path: str = "",
    feedback_skip_token_ids_path: str = "",
    feedback_history_lengths_path: str = "",
    feedback_token_definition_path: str = "",
    feedback_train_offset: int = 0,
    feedback_valid_offset: int = 400000,
    sample: int = -1,
    seed: int = 42,
    batch_size: int = 256,
    micro_batch_size: int = 8,
    num_epochs: int = 6,
    learning_rate: float = 0.0003,
    cutoff_len: int = 512,
    max_steps: int = -1,
    warmup_steps: int = 0,
    warmup_ratio: float = 0.04,
    lr_scheduler_type: str = "linear_with_min_lr",
    lr_min_ratio: float = 0.2,
    item_alignment_ratio: float = 0.100885297,
    eval_steps: float = 0.0277777778,
    save_total_limit: int = 1,
    save_only_model: bool = True,
    save_root_model: bool = False,
    group_by_length: bool = False,
    wandb_project: str = "hieronerec",
    wandb_run_name: str = "",
    resume_from_checkpoint: str | None = None,
    category: str = "KuaiRec",
) -> None:
    set_seed(seed)
    os.environ["WANDB_PROJECT"] = wandb_project
    category_label = {"KuaiRec": "videos"}.get(category, category)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    ddp = world_size != 1
    global_micro_batch = micro_batch_size * world_size
    if batch_size % global_micro_batch != 0:
        raise ValueError(
            f"batch_size must be divisible by micro_batch_size * WORLD_SIZE: {batch_size} % ({micro_batch_size} * {world_size})"
        )
    gradient_accumulation_steps = batch_size // global_micro_batch
    print(
        f"Effective global batch configuration: batch_size={batch_size}, micro_batch_size={micro_batch_size}, world_size={world_size}, gradient_accumulation_steps={gradient_accumulation_steps}"
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"
    sid_tokens = TokenExtender(
        data_path=os.path.dirname(sid_index_path),
        dataset=os.path.basename(sid_index_path).split(".")[0],
    ).get_new_tokens()
    existing_vocab = tokenizer.get_vocab()
    tokenizer.add_tokens([token for token in sid_tokens if token not in existing_vocab])
    tokenizer.add_special_tokens({"additional_special_tokens": [SID_TIER_TOKEN]})
    tier_token_id = tokenizer.convert_tokens_to_ids(SID_TIER_TOKEN)
    if tier_token_id == tokenizer.unk_token_id:
        raise ValueError("failed to add SID-Tier placeholder to tokenizer")
    tier_input_dim = tier_num_codes * tier_num_tiers
    config = AutoConfig.from_pretrained(base_model)
    config.sid_tier_input_dim = tier_input_dim
    config.sid_tier_hidden_dim = tier_hidden_dim
    config.sid_tier_token_id = tier_token_id
    config.sid_tier_token = SID_TIER_TOKEN
    config.sid_tier_dropout = tier_dropout
    config.sid_tier_num_codes = tier_num_codes
    config.sid_tier_num_tiers = tier_num_tiers
    config.architectures = ["SidTierQwen2ForCausalLM"]
    model = SidTierQwen2ForCausalLM.from_pretrained(
        base_model, config=config, torch_dtype=torch.bfloat16
    )
    model.resize_token_embeddings(len(tokenizer))
    gap_paths = (
        gap_token_ids_path,
        gap_history_lengths_path,
        gap_token_definition_path,
    )
    gap_enabled = any(gap_paths)
    if gap_enabled and (not all(gap_paths)):
        raise ValueError(
            "all three gap-token paths are required when HierOneRec is enabled"
        )
    feedback_paths = (
        feedback_token_ids_path,
        feedback_skip_token_ids_path,
        feedback_history_lengths_path,
        feedback_token_definition_path,
    )
    feedback_enabled = any(feedback_paths)
    if feedback_enabled and (not all(feedback_paths)):
        raise ValueError("all four feedback-token paths are required together")
    if feedback_enabled and (not gap_enabled):
        raise ValueError(
            "feedback strength is defined as an HierOneRec extension and requires gap tokens"
        )
    gap_tokens: list[str] = []
    gap_boundaries: list[float] = []
    gap_token_ids = None
    gap_history_lengths = None
    if gap_enabled:
        (gap_tokens, gap_boundaries, gap_pad_id) = load_gap_definition(
            gap_token_definition_path
        )
        tokenizer.add_special_tokens(
            {"additional_special_tokens": [SID_TIER_TOKEN, *gap_tokens]}
        )
        model.resize_token_embeddings(len(tokenizer))
        (gap_token_ids, gap_history_lengths) = load_gap_sidecars(
            gap_token_ids_path, gap_history_lengths_path, gap_tokens, gap_pad_id
        )
        model.config.kuairec_gap_tokens_enabled = True
        model.config.kuairec_gap_tokens = gap_tokens
        model.config.kuairec_gap_boundaries_seconds = gap_boundaries
        model.config.kuairec_gap_start_token = gap_tokens[0]
        model.config.kuairec_gap_target_side = False
        model.config.kuairec_gap_interleaving = "gap_before_each_history_sid"
        print(
            f"KuaiRec historical gap tokens: real_bins={len(gap_tokens) - 1}, total_tokens={len(gap_tokens)}, boundaries_seconds={gap_boundaries}, rows={len(gap_history_lengths)}"
        )
    feedback_tokens: list[str] = []
    feedback_boundaries: list[float] = []
    skip_tokens: list[str] = []
    skip_boundaries: list[int] = []
    feedback_token_ids = None
    skip_token_ids = None
    feedback_history_lengths = None
    if feedback_enabled:
        (
            feedback_tokens,
            feedback_boundaries,
            skip_tokens,
            skip_boundaries,
            feedback_pad_id,
        ) = load_feedback_definition(feedback_token_definition_path)
        tokenizer.add_special_tokens(
            {
                "additional_special_tokens": [
                    SID_TIER_TOKEN,
                    *gap_tokens,
                    *feedback_tokens,
                    *skip_tokens,
                ]
            }
        )
        model.resize_token_embeddings(len(tokenizer))
        (feedback_token_ids, skip_token_ids, feedback_history_lengths) = (
            load_feedback_sidecars(
                feedback_token_ids_path,
                feedback_skip_token_ids_path,
                feedback_history_lengths_path,
                feedback_tokens,
                skip_tokens,
                feedback_pad_id,
            )
        )
        if len(feedback_history_lengths) != len(gap_history_lengths):
            raise ValueError("gap and feedback sidecars have different row counts")
        model.config.kuairec_feedback_tokens_enabled = True
        model.config.kuairec_feedback_tokens = feedback_tokens
        model.config.kuairec_feedback_boundaries = feedback_boundaries
        model.config.kuairec_skip_tokens = skip_tokens
        model.config.kuairec_skip_boundaries = skip_boundaries
        model.config.kuairec_feedback_target_side = False
        model.config.kuairec_feedback_interleaving = (
            "gap_skip_sid_watch_for_each_history_event"
        )
        print(
            f"KuaiRec causal feedback tokens: watch_bins={len(feedback_tokens)}, skip_bins={len(skip_tokens) - 1}, watch_boundaries={feedback_boundaries}, skip_boundaries={skip_boundaries}, rows={len(feedback_history_lengths)}"
        )
    print(
        f"SID-Tier model: token_id={tier_token_id}, input_dim={tier_input_dim}, hidden_dim={tier_hidden_dim}, output_dim={config.hidden_size}, dropout={tier_dropout}"
    )
    tier_parameters = sum(
        (parameter.numel() for parameter in model.sid_tier_projector.parameters())
    )
    print(f"SID-Tier trainable projector parameters: {tier_parameters:,}")
    tier_has_long = np.load(tier_has_long_path, mmap_mode="r")

    def build_hf_datasets() -> tuple[HFDataset, HFDataset]:
        if feedback_enabled:
            next_sid_class = GapFeedbackSidTierSFTDataset
        else:
            next_sid_class = GapSidTierSFTDataset if gap_enabled else SidTierSFTDataset
        next_sid_kwargs = {}
        if gap_enabled:
            next_sid_kwargs = {
                "gap_token_ids": gap_token_ids,
                "gap_history_lengths": gap_history_lengths,
                "gap_tokens": gap_tokens,
                "gap_offset": gap_train_offset,
            }
        if feedback_enabled:
            next_sid_kwargs.update(
                {
                    "feedback_token_ids": feedback_token_ids,
                    "skip_token_ids": skip_token_ids,
                    "feedback_history_lengths": feedback_history_lengths,
                    "feedback_tokens": feedback_tokens,
                    "skip_tokens": skip_tokens,
                    "feedback_offset": feedback_train_offset,
                }
            )
        next_sid = next_sid_class(
            train_file=train_file,
            tokenizer=tokenizer,
            tier_token_id=tier_token_id,
            tier_offset=tier_train_offset,
            tier_has_long=tier_has_long,
            max_len=cutoff_len,
            sample=sample,
            seed=seed,
            category=category_label,
            **next_sid_kwargs,
        )
        item_alignment_base = SidItemFeatDataset(
            item_file=item_meta_path,
            index_file=sid_index_path,
            tokenizer=tokenizer,
            max_len=cutoff_len,
            sample=sample,
            seed=seed,
            category=category_label,
        )
        fusion_base = FusionSeqRecDataset(
            train_file=train_file,
            item_file=item_meta_path,
            index_file=sid_index_path,
            tokenizer=tokenizer,
            max_len=cutoff_len,
            sample=sample,
            seed=seed,
            category=category_label,
        )
        item_alignment = NoTierDataset(item_alignment_base)
        fusion = NoTierDataset(fusion_base)
        alignment_target = int(
            round((len(next_sid) + len(fusion)) * item_alignment_ratio)
        )
        (repeats, remainder) = divmod(alignment_target, len(item_alignment))
        datasets: list[Dataset] = [next_sid]
        datasets.extend([item_alignment] * repeats)
        if remainder:
            datasets.append(Subset(item_alignment, range(remainder)))
        datasets.append(fusion)
        train_data = ConcatDataset(datasets)
        valid_kwargs = {}
        if gap_enabled:
            valid_kwargs = {
                "gap_token_ids": gap_token_ids,
                "gap_history_lengths": gap_history_lengths,
                "gap_tokens": gap_tokens,
                "gap_offset": gap_valid_offset,
            }
        if feedback_enabled:
            valid_kwargs.update(
                {
                    "feedback_token_ids": feedback_token_ids,
                    "skip_token_ids": skip_token_ids,
                    "feedback_history_lengths": feedback_history_lengths,
                    "feedback_tokens": feedback_tokens,
                    "skip_tokens": skip_tokens,
                    "feedback_offset": feedback_valid_offset,
                }
            )
        valid_data = next_sid_class(
            train_file=eval_file,
            tokenizer=tokenizer,
            tier_token_id=tier_token_id,
            tier_offset=tier_valid_offset,
            tier_has_long=tier_has_long,
            max_len=cutoff_len,
            sample=sample,
            seed=seed,
            category=category_label,
            **valid_kwargs,
        )
        print(
            f"SFT task composition: next_sid={len(next_sid)}, item_alignment_base={len(item_alignment_base)}, item_alignment_effective={alignment_target}, fusion={len(fusion)}, item_alignment_ratio_to_sequence={alignment_target / (len(next_sid) + len(fusion)):.6f}"
        )
        print("LOAD DATA FINISHED")
        keys = train_data[0].keys()
        hf_train = HFDataset.from_dict(
            {key: [row[key] for row in train_data] for key in keys}
        )
        hf_train = hf_train.shuffle(seed=42)
        valid_keys = valid_data[0].keys()
        hf_valid = HFDataset.from_dict(
            {key: [row[key] for row in valid_data] for key in valid_keys}
        )
        hf_valid = hf_valid.shuffle(seed=42)
        return (hf_train, hf_valid)

    cache_dir = os.environ.get("SFT_DATA_CACHE_DIR", "").strip()
    rank = int(os.environ.get("RANK", "0"))
    if cache_dir and ddp:
        train_cache = os.path.join(cache_dir, "train")
        valid_cache = os.path.join(cache_dir, "valid")
        ready_marker = os.path.join(cache_dir, "_READY")
        cache_manifest = os.path.join(cache_dir, "cache_manifest.json")

        def input_identity(value: str) -> dict[str, Any] | None:
            if not value:
                return None
            path = Path(value).resolve()
            stat = path.stat()
            return {
                "path": str(path),
                "size": int(stat.st_size),
                "mtime_ns": int(stat.st_mtime_ns),
            }

        expected_cache_manifest = {
            "schema_version": 1,
            "train_file": input_identity(train_file),
            "eval_file": input_identity(eval_file),
            "sid_index": input_identity(sid_index_path),
            "item_meta": input_identity(item_meta_path),
            "tier_features": input_identity(tier_feature_path),
            "tier_has_long": input_identity(tier_has_long_path),
            "gap_token_ids": input_identity(gap_token_ids_path),
            "gap_history_lengths": input_identity(gap_history_lengths_path),
            "gap_definition": input_identity(gap_token_definition_path),
            "feedback_token_ids": input_identity(feedback_token_ids_path),
            "feedback_skip_token_ids": input_identity(feedback_skip_token_ids_path),
            "feedback_history_lengths": input_identity(feedback_history_lengths_path),
            "feedback_definition": input_identity(feedback_token_definition_path),
            "sample": int(sample),
            "seed": int(seed),
            "cutoff_len": int(cutoff_len),
            "item_alignment_ratio": float(item_alignment_ratio),
            "tier_train_offset": int(tier_train_offset),
            "tier_valid_offset": int(tier_valid_offset),
            "gap_train_offset": int(gap_train_offset),
            "gap_valid_offset": int(gap_valid_offset),
            "feedback_train_offset": int(feedback_train_offset),
            "feedback_valid_offset": int(feedback_valid_offset),
        }

        def cache_is_current() -> bool:
            if not (
                os.path.isfile(ready_marker)
                and os.path.isfile(cache_manifest)
                and os.path.isdir(train_cache)
                and os.path.isdir(valid_cache)
            ):
                return False
            try:
                observed = json.loads(Path(cache_manifest).read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return False
            return observed == expected_cache_manifest

        if rank == 0 and (not cache_is_current()):
            os.makedirs(cache_dir, exist_ok=True)
            Path(ready_marker).unlink(missing_ok=True)
            Path(cache_manifest).unlink(missing_ok=True)
            for stale in (train_cache, valid_cache):
                if os.path.isdir(stale):
                    shutil.rmtree(stale)
            temporary = f"{cache_dir}.tmp-{os.getpid()}"
            shutil.rmtree(temporary, ignore_errors=True)
            (hf_train, hf_valid) = build_hf_datasets()
            hf_train.save_to_disk(os.path.join(temporary, "train"))
            hf_valid.save_to_disk(os.path.join(temporary, "valid"))
            os.replace(os.path.join(temporary, "train"), train_cache)
            os.replace(os.path.join(temporary, "valid"), valid_cache)
            temporary_manifest = f"{cache_manifest}.tmp-{os.getpid()}"
            Path(temporary_manifest).write_text(
                json.dumps(expected_cache_manifest, ensure_ascii=False, indent=2)
                + "\n",
                encoding="utf-8",
            )
            os.replace(temporary_manifest, cache_manifest)
            temporary_ready = f"{ready_marker}.tmp-{os.getpid()}"
            Path(temporary_ready).write_text("ready\n", encoding="utf-8")
            os.replace(temporary_ready, ready_marker)
            shutil.rmtree(temporary, ignore_errors=True)
        else:
            deadline = time.time() + 7200
            while not cache_is_current():
                if time.time() >= deadline:
                    raise TimeoutError(
                        f"timed out waiting for a matching cache manifest in {cache_dir}"
                    )
                time.sleep(2)
        if rank == 0:
            print(f"SFT cache manifest validated: {cache_manifest}")
        hf_train = load_from_disk(train_cache)
        hf_valid = load_from_disk(valid_cache)
    else:
        (hf_train, hf_valid) = build_hf_datasets()
    if lr_scheduler_type != "linear_with_min_lr":
        raise ValueError(
            "the frozen KuaiRec HierOneRec recipe requires linear_with_min_lr"
        )
    if not 0.0 < lr_min_ratio <= 1.0:
        raise ValueError("linear_with_min_lr requires 0 < lr_min_ratio <= 1")
    trainer = LinearWithMinLRTrainer(
        model=model,
        train_dataset=hf_train,
        eval_dataset=hf_valid,
        args=transformers.TrainingArguments(
            run_name=wandb_run_name,
            per_device_train_batch_size=micro_batch_size,
            per_device_eval_batch_size=micro_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            warmup_steps=warmup_steps,
            warmup_ratio=warmup_ratio,
            num_train_epochs=num_epochs,
            max_steps=max_steps,
            learning_rate=learning_rate,
            lr_scheduler_type="linear",
            bf16=True,
            logging_steps=1,
            optim="adamw_torch",
            eval_strategy="steps",
            eval_steps=eval_steps,
            save_strategy="steps",
            save_steps=eval_steps,
            output_dir=output_dir,
            save_total_limit=save_total_limit,
            save_only_model=save_only_model,
            load_best_model_at_end=True,
            ddp_find_unused_parameters=False if ddp else None,
            group_by_length=group_by_length,
            report_to="none",
            remove_unused_columns=False,
        ),
        data_collator=SidTierDataCollator(
            tokenizer=tokenizer,
            feature_path=tier_feature_path,
            has_long_path=tier_has_long_path,
            input_dim=tier_input_dim,
        ),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
        linear_min_lr_ratio=lr_min_ratio,
    )
    model.config.use_cache = False
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    trainer.accelerator.wait_for_everyone()
    if save_root_model:
        trainer.save_model(output_dir)
    final_checkpoint = os.path.join(output_dir, "final_checkpoint")
    trainer.save_model(final_checkpoint)
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(final_checkpoint)
    trainer.accelerator.wait_for_everyone()
