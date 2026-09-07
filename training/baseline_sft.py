# Modified for HierOneRec; derived from MiniOneRec under Apache-2.0.
from __future__ import annotations

import os
import shutil
import time

import torch
import transformers
from datasets import Dataset as HFDataset
from datasets import load_from_disk
from torch.utils.data import ConcatDataset, Subset
from transformers import AutoModelForCausalLM, AutoTokenizer, EarlyStoppingCallback

from training.common import LinearWithMinLRTrainer, TokenExtender, set_seed
from training.datasets import FusionSeqRecDataset, SidItemFeatDataset, SidSFTDataset


def train(
    base_model: str = "",
    train_file: str = "",
    eval_file: str = "",
    output_dir: str = "",
    sample: int = -1,
    seed: int = 42,
    batch_size: int = 128,
    micro_batch_size: int = 4,
    num_epochs: int = 10,
    learning_rate: float = 0.0003,
    cutoff_len: int = 512,
    max_steps: int = -1,
    warmup_steps: int = 20,
    warmup_ratio: float = 0.0,
    lr_scheduler_type: str = "linear",
    lr_min_ratio: float = 0.0,
    item_alignment_ratio: float = 0.0,
    eval_steps: float = 0.05,
    save_total_limit: int = 1,
    save_only_model: bool = False,
    save_root_model: bool = True,
    group_by_length: bool = False,
    wandb_project: str = "",
    wandb_run_name: str = "",
    resume_from_checkpoint: str = None,
    category: str = "",
    sid_index_path: str = "",
    item_meta_path: str = "",
):
    set_seed(seed)
    os.environ["WANDB_PROJECT"] = wandb_project
    category_dict = {"KuaiRec": "videos"}
    print(category)
    category = category_dict.get(category, category)
    assert base_model, "base_model must name the pretrained Qwen model"
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    ddp = world_size != 1
    if batch_size <= 0 or micro_batch_size <= 0:
        raise ValueError("batch_size and micro_batch_size must both be positive")
    global_micro_batch_size = micro_batch_size * world_size
    if batch_size % global_micro_batch_size != 0:
        raise ValueError(
            f"batch_size must be divisible by micro_batch_size * WORLD_SIZE: {batch_size} % ({micro_batch_size} * {world_size}) != 0"
        )
    gradient_accumulation_steps = batch_size // global_micro_batch_size
    print(
        f"Effective global batch configuration: batch_size={batch_size}, micro_batch_size={micro_batch_size}, world_size={world_size}, gradient_accumulation_steps={gradient_accumulation_steps}"
    )
    model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"
    new_tokens = []
    added_token_count = 0
    if sid_index_path and os.path.exists(sid_index_path):
        print(f"Loading index from {sid_index_path}")
        token_extender = TokenExtender(
            data_path=os.path.dirname(sid_index_path),
            dataset=os.path.basename(sid_index_path).split(".")[0],
        )
        new_tokens = token_extender.get_new_tokens()
        if new_tokens:
            print(f"Adding {len(new_tokens)} new tokens to tokenizer")
            existing_vocab = tokenizer.get_vocab()
            tokens_to_add = [
                token for token in new_tokens if token not in existing_vocab
            ]
            added_token_count = tokenizer.add_tokens(tokens_to_add)
            if added_token_count:
                model.resize_token_embeddings(len(tokenizer))
                tokenizer.convert_tokens_to_ids(tokens_to_add)
                print(f"Added {added_token_count} new tokens to the tokenizer")
            else:
                print("All SID tokens are already present in the tokenizer")
    if not ddp and torch.cuda.device_count() > 1:
        model.is_parallelizable = True
        model.model_parallel = True

    def build_hf_datasets():
        train_datasets = []
        train_data1 = SidSFTDataset(
            train_file=train_file,
            tokenizer=tokenizer,
            max_len=cutoff_len,
            sample=sample,
            seed=seed,
            category=category,
        )
        train_data2 = SidItemFeatDataset(
            item_file=item_meta_path,
            index_file=sid_index_path,
            tokenizer=tokenizer,
            max_len=cutoff_len,
            sample=sample,
            seed=seed,
            category=category,
        )
        train_data3 = FusionSeqRecDataset(
            train_file=train_file,
            item_file=item_meta_path,
            index_file=sid_index_path,
            tokenizer=tokenizer,
            max_len=cutoff_len,
            sample=sample,
            seed=seed,
            category=category,
        )
        train_datasets.append(train_data1)
        alignment_target = len(train_data2)
        if item_alignment_ratio > 0:
            alignment_target = int(
                round((len(train_data1) + len(train_data3)) * item_alignment_ratio)
            )
        if alignment_target <= 0:
            raise ValueError("item alignment target must be positive")
        (repeats, remainder) = divmod(alignment_target, len(train_data2))
        train_datasets.extend([train_data2] * repeats)
        if remainder:
            train_datasets.append(Subset(train_data2, range(remainder)))
        train_datasets.append(train_data3)
        print(
            f"SFT task composition: next_sid={len(train_data1)}, item_alignment_base={len(train_data2)}, item_alignment_effective={alignment_target}, fusion={len(train_data3)}, item_alignment_ratio_to_sequence={alignment_target / (len(train_data1) + len(train_data3)):.6f}"
        )
        train_data = ConcatDataset(train_datasets)
        val_data = SidSFTDataset(
            train_file=eval_file,
            tokenizer=tokenizer,
            max_len=cutoff_len,
            sample=sample,
            seed=seed,
            category=category,
        )
        print("LOAD DATA FINISHED")
        sample_frac = 1
        hf_train = HFDataset.from_dict(
            {k: [v[k] for v in train_data] for k in train_data[0].keys()}
        )
        hf_train = hf_train.shuffle(seed=42).select(
            range(int(sample_frac * len(hf_train)))
        )
        hf_val = HFDataset.from_dict(
            {k: [v[k] for v in val_data] for k in val_data[0].keys()}
        ).shuffle(seed=seed)
        hf_val = hf_val.shuffle(seed=42)
        return (hf_train, hf_val)

    cache_dir = os.environ.get("SFT_DATA_CACHE_DIR", "").strip()
    rank = int(os.environ.get("RANK", "0"))
    if cache_dir and ddp:
        train_cache = os.path.join(cache_dir, "train")
        val_cache = os.path.join(cache_dir, "valid")
        ready_marker = os.path.join(cache_dir, "_READY")
        if rank == 0 and (not os.path.exists(ready_marker)):
            os.makedirs(cache_dir, exist_ok=True)
            for stale_path in (train_cache, val_cache):
                if os.path.isdir(stale_path):
                    shutil.rmtree(stale_path)
            temp_dir = f"{cache_dir}.tmp-{os.getpid()}"
            shutil.rmtree(temp_dir, ignore_errors=True)
            (hf_train_dataset, hf_val_dataset) = build_hf_datasets()
            hf_train_dataset.save_to_disk(os.path.join(temp_dir, "train"))
            hf_val_dataset.save_to_disk(os.path.join(temp_dir, "valid"))
            os.makedirs(cache_dir, exist_ok=True)
            os.replace(os.path.join(temp_dir, "train"), train_cache)
            os.replace(os.path.join(temp_dir, "valid"), val_cache)
            marker_tmp = f"{ready_marker}.tmp-{os.getpid()}"
            with open(marker_tmp, "w", encoding="utf-8") as marker_file:
                marker_file.write("ready\n")
            os.replace(marker_tmp, ready_marker)
            shutil.rmtree(temp_dir, ignore_errors=True)
        else:
            deadline = time.time() + 3600
            while not os.path.exists(ready_marker):
                if time.time() >= deadline:
                    raise TimeoutError(
                        f"Timed out waiting for SFT dataset cache: {ready_marker}"
                    )
                time.sleep(2)
            hf_train_dataset = load_from_disk(train_cache)
            hf_val_dataset = load_from_disk(val_cache)
    else:
        (hf_train_dataset, hf_val_dataset) = build_hf_datasets()
    if not 0.0 <= lr_min_ratio <= 1.0:
        raise ValueError(f"lr_min_ratio must be between 0 and 1, got {lr_min_ratio}")
    custom_linear_min_lr = lr_scheduler_type == "linear_with_min_lr"
    if lr_scheduler_type == "cosine_with_min_lr":
        lr_scheduler_kwargs = {"min_lr_rate": lr_min_ratio}
        training_args_scheduler_type = lr_scheduler_type
    elif custom_linear_min_lr:
        if lr_min_ratio <= 0.0:
            raise ValueError("linear_with_min_lr requires lr_min_ratio > 0")
        lr_scheduler_kwargs = {}
        training_args_scheduler_type = "linear"
    else:
        if lr_min_ratio != 0.0:
            raise ValueError(
                "lr_min_ratio is only valid with cosine_with_min_lr or linear_with_min_lr"
            )
        lr_scheduler_kwargs = {}
        training_args_scheduler_type = lr_scheduler_type
    print(hf_train_dataset)
    print(hf_val_dataset)
    trainer_class = (
        LinearWithMinLRTrainer if custom_linear_min_lr else transformers.Trainer
    )
    trainer_extra = (
        {"linear_min_lr_ratio": lr_min_ratio} if custom_linear_min_lr else {}
    )
    trainer = trainer_class(
        model=model,
        train_dataset=hf_train_dataset,
        eval_dataset=hf_val_dataset,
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
            lr_scheduler_type=training_args_scheduler_type,
            lr_scheduler_kwargs=lr_scheduler_kwargs,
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
        ),
        data_collator=transformers.DataCollatorForSeq2Seq(
            tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True
        ),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
        **trainer_extra,
    )
    model.config.use_cache = False
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    trainer.accelerator.wait_for_everyone()
    if save_root_model:
        trainer.save_model(output_dir)
    trainer.accelerator.wait_for_everyone()
    final_checkpoint = os.path.join(output_dir, "final_checkpoint")
    trainer.save_model(final_checkpoint)
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(final_checkpoint)
    trainer.accelerator.wait_for_everyone()
