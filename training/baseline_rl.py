# Copyright 2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Modified for HierOneRec; derived from MiniOneRec under Apache-2.0.
from __future__ import annotations

import json
import math
import os
import random
from collections import defaultdict
from typing import Any, Callable, Optional, Sized, Union

import numpy as np
import torch
import torch.utils.data
import transformers
from accelerate.state import AcceleratorState
from accelerate.utils import gather, gather_object, is_peft_model, set_seed
from datasets import Dataset, IterableDataset
from packaging import version
from torch import nn
from torch.utils.data import Sampler
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    GenerationConfig,
    LogitsProcessorList,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    TemperatureLogitsWarper,
    Trainer,
    TrainerCallback,
    is_wandb_available,
)
from transformers.integrations.deepspeed import is_deepspeed_zero3_enabled
from transformers.utils import is_peft_available
from trl import (
    GRPOConfig,
    apply_chat_template,
    is_conversational,
    maybe_apply_chat_template,
)
from trl.models import (
    create_reference_model,
    prepare_deepspeed,
    unwrap_model_for_generation,
)
from trl.trainer.utils import selective_log_softmax

from data.rl import load_manifest_records
from evaluate import ConstrainedLogitsProcessor

if is_peft_available():
    from peft import PeftConfig, get_peft_model
if is_wandb_available():
    import wandb
RewardFunc = Union[str, PreTrainedModel, Callable[[list, list], list[float]]]


class SyncRefModelCallback(TrainerCallback):
    def __init__(self, ref_model, accelerator):
        self.accelerator = accelerator
        self.ref_model = ref_model

    @staticmethod
    def _sync_target_model(model, target_model, alpha):
        for target_param, copy_param in zip(
            target_model.parameters(), model.parameters()
        ):
            target_param.data.mul_(1.0 - alpha).add_(copy_param.data, alpha=alpha)

    @classmethod
    def sync_target_model(cls, model, target_model, alpha):
        deepspeed_plugin = AcceleratorState().deepspeed_plugin
        if deepspeed_plugin is not None and deepspeed_plugin.zero_stage == 3:
            import deepspeed

            with deepspeed.zero.GatheredParameters(
                list(model.parameters()) + list(target_model.parameters()),
                modifier_rank=0,
            ):
                if deepspeed.comm.get_rank() == 0:
                    cls._sync_target_model(model, target_model, alpha)
        else:
            cls._sync_target_model(model, target_model, alpha)

    def on_step_end(self, args, state, control, **kwargs):
        model = kwargs["model"]
        if (
            self.ref_model is not None
            and state.global_step % args.ref_model_sync_steps == 0
        ):
            if self.accelerator:
                model = self.accelerator.unwrap_model(model)
            self.sync_target_model(model, self.ref_model, args.ref_model_mixup_alpha)


class RepeatRandomSampler(Sampler):
    def __init__(
        self, data_source: Sized, repeat_count: int, seed: Optional[int] = None
    ):
        self.data_source = data_source
        self.repeat_count = repeat_count
        self.num_samples = len(data_source)
        self.seed = seed
        self.generator = torch.Generator()
        if seed is not None:
            self.generator.manual_seed(seed)

    def __iter__(self):
        indexes = [
            idx
            for idx in torch.randperm(
                self.num_samples, generator=self.generator
            ).tolist()
            for _ in range(self.repeat_count)
        ]
        return iter(indexes)

    def __len__(self):
        return self.num_samples * self.repeat_count


class ReReTrainer(Trainer):
    _tag_names = ["trl", "grpo"]

    def __init__(
        self,
        model: Union[str, PreTrainedModel],
        base_model: str,
        reward_funcs: Union[RewardFunc, list[RewardFunc]],
        args: GRPOConfig = None,
        length_penalty: float = 0.0,
        info_file: str = None,
        train_dataset: Optional[Union[Dataset, IterableDataset]] = None,
        eval_dataset: Optional[
            Union[Dataset, IterableDataset, dict[str, Union[Dataset, IterableDataset]]]
        ] = None,
        processing_class: Optional[PreTrainedTokenizerBase] = None,
        reward_processing_classes: Optional[
            Union[PreTrainedTokenizerBase, list[PreTrainedTokenizerBase]]
        ] = None,
        callbacks: Optional[list[TrainerCallback]] = None,
        optimizers: tuple[
            Optional[torch.optim.Optimizer], Optional[torch.optim.lr_scheduler.LambdaLR]
        ] = (None, None),
        peft_config: Optional["PeftConfig"] = None,
    ):
        if args is None:
            model_name = model if isinstance(model, str) else model.config._name_or_path
            model_name = model_name.split("/")[-1]
            args = GRPOConfig(f"{model_name}-GRPO")
        self.base_model = base_model
        model_init_kwargs = args.model_init_kwargs
        if isinstance(model, str):
            model_id = model
            torch_dtype = model_init_kwargs.get("torch_dtype")
            if (
                isinstance(torch_dtype, torch.dtype)
                or torch_dtype == "auto"
                or torch_dtype is None
            ):
                pass
            elif isinstance(torch_dtype, str):
                torch_dtype = getattr(torch, torch_dtype)
                model_init_kwargs["torch_dtype"] = torch_dtype
            else:
                raise ValueError(
                    f"Invalid `torch_dtype` passed to `GRPOConfig`. Expected either 'auto' or a string representing a `torch.dtype` (e.g., 'float32'), but got {torch_dtype}."
                )
            model_init_kwargs["use_cache"] = (
                False
                if args.gradient_checkpointing
                else model_init_kwargs.get("use_cache")
            )
            model = AutoModelForCausalLM.from_pretrained(model, **model_init_kwargs)
        else:
            model_id = model.config._name_or_path
            if args.model_init_kwargs is not None:
                raise ValueError(
                    "You passed `model_init_kwargs` to the `GRPOConfig`, but your model is already instantiated. This argument can only be used when the `model` argument is a string."
                )
        if peft_config is not None:
            model = get_peft_model(model, peft_config)
        if is_deepspeed_zero3_enabled():
            self.ref_model = AutoModelForCausalLM.from_pretrained(
                model_id, **model_init_kwargs
            )
        elif not is_peft_model(model):
            self.ref_model = create_reference_model(model)
        else:
            self.ref_model = None
        if processing_class is None:
            processing_class = AutoTokenizer.from_pretrained(
                self.base_model, padding_side="left"
            )
            processing_class.pad_token = processing_class.eos_token
        if not isinstance(reward_funcs, list):
            reward_funcs = [reward_funcs]
        for i, reward_func in enumerate(reward_funcs):
            if isinstance(reward_func, str):
                reward_funcs[i] = AutoModelForSequenceClassification.from_pretrained(
                    reward_func, num_labels=1, **model_init_kwargs
                )
        self.reward_funcs = reward_funcs
        if args.reward_weights is not None:
            if len(args.reward_weights) != len(reward_funcs):
                raise ValueError(
                    f"Number of reward weights ({len(args.reward_weights)}) must match number of reward functions ({len(reward_funcs)})"
                )
            self.reward_weights = torch.tensor(args.reward_weights, dtype=torch.float32)
        else:
            self.reward_weights = torch.ones(len(reward_funcs), dtype=torch.float32)
        if reward_processing_classes is None:
            reward_processing_classes = [None] * len(reward_funcs)
        elif not isinstance(reward_processing_classes, list):
            reward_processing_classes = [reward_processing_classes]
        elif len(reward_processing_classes) != len(reward_funcs):
            raise ValueError(
                "The number of reward processing classes must match the number of reward functions."
            )
        for i, (reward_processing_class, reward_func) in enumerate(
            zip(reward_processing_classes, reward_funcs)
        ):
            if isinstance(reward_func, PreTrainedModel):
                if reward_processing_class is None:
                    reward_processing_class = AutoTokenizer.from_pretrained(
                        reward_func.config._name_or_path
                    )
                if reward_processing_class.pad_token_id is None:
                    reward_processing_class.pad_token = (
                        reward_processing_class.eos_token
                    )
                reward_func.config.pad_token_id = reward_processing_class.pad_token_id
                reward_processing_classes[i] = reward_processing_class
        self.reward_processing_classes = reward_processing_classes

        def data_collator(features):
            return features

        self.max_prompt_length = args.max_prompt_length
        self.max_completion_length = args.max_completion_length
        print(f"max_completion_length: {self.max_completion_length}")
        self.num_generations = args.num_generations
        self.beta = args.beta
        model.warnings_issued["estimate_tokens"] = True
        self._metrics = defaultdict(list)
        self.log_completions = args.log_completions
        super().__init__(
            model=model,
            args=args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            callbacks=callbacks,
            optimizers=optimizers,
        )
        self.info_file = info_file
        self.temperature = args.temperature
        self.length_penalty = length_penalty
        num_processes = self.accelerator.num_processes
        global_batch_size = args.per_device_train_batch_size * num_processes
        possible_values = [
            n_gen
            for n_gen in range(2, global_batch_size + 1)
            if global_batch_size % n_gen == 0
        ]
        if self.num_generations not in possible_values:
            raise ValueError(
                f"The global train batch size ({num_processes} x {args.per_device_train_batch_size}) must be evenly divisible by the number of generations per prompt ({self.num_generations}). Given the current train batch size, the valid values for the number of generations are: {possible_values}."
            )
        if self.args.eval_strategy != "no":
            global_batch_size = args.per_device_eval_batch_size * num_processes
            possible_values = [
                n_gen
                for n_gen in range(2, global_batch_size + 1)
                if global_batch_size % n_gen == 0
            ]
            if self.num_generations not in possible_values:
                raise ValueError(
                    f"The global eval batch size ({num_processes} x {args.per_device_eval_batch_size}) must be evenly divisible by the number of generations per prompt ({self.num_generations}). Given the current eval batch size, the valid values for the number of generations are: {possible_values}."
                )
        per_device_batches = [("train", args.per_device_train_batch_size)]
        if self.args.eval_strategy != "no":
            per_device_batches.append(("eval", args.per_device_eval_batch_size))
        for split_name, per_device_batch_size in per_device_batches:
            if per_device_batch_size % self.num_generations != 0:
                raise ValueError(
                    f"beam_search requires per-device {split_name} batch size to be divisible by num_generations ({self.num_generations}), but got {per_device_batch_size}."
                )
        set_seed(args.seed, device_specific=True)
        print(f"self.temperature: {self.temperature}")
        self.generation_config = GenerationConfig(
            max_new_tokens=self.max_completion_length,
            length_penalty=self.length_penalty,
            num_beams=self.num_generations,
            num_return_sequences=self.num_generations,
            pad_token_id=processing_class.pad_token_id,
            eos_token_id=processing_class.eos_token_id,
            top_k=None,
            top_p=None,
            temperature=self.temperature,
            do_sample=True,
        )
        self.model_accepts_loss_kwargs = False
        self.model.add_model_tags(self._tag_names)
        if self.ref_model is not None:
            if self.is_deepspeed_enabled:
                self.ref_model = prepare_deepspeed(self.ref_model, self.accelerator)
            else:
                self.ref_model = self.accelerator.prepare_model(
                    self.ref_model, evaluation_mode=True
                )
        if args.sync_ref_model:
            self.add_callback(
                SyncRefModelCallback(
                    ref_model=self.ref_model, accelerator=self.accelerator
                )
            )
        for i, reward_func in enumerate(self.reward_funcs):
            if isinstance(reward_func, PreTrainedModel):
                self.reward_funcs[i] = self.accelerator.prepare_model(
                    reward_func, evaluation_mode=True
                )
        with open(self.info_file, "r") as f:
            info = f.readlines()
            semantic_ids = [line.split("\t")[0].strip() + "\n" for line in info]
            info_semantic = [f"### Response:\n{_}" for _ in semantic_ids]
            info = info_semantic
        tokenizer = AutoTokenizer.from_pretrained(self.base_model)
        if self.base_model.lower().find("llama") > -1:
            prefixID = [tokenizer(_).input_ids[1:] for _ in info]
        else:
            prefixID = [tokenizer(_).input_ids for _ in info]
        if self.base_model.lower().find("gpt2") > -1:
            prefix_index = 4
        else:
            prefix_index = 3
        self.hash_dict = dict()
        for index, ID in enumerate(prefixID):
            ID.append(tokenizer.eos_token_id)
            for i in range(prefix_index, len(ID)):
                if i == prefix_index:
                    hash_number = self.get_hash(ID[:i])
                else:
                    hash_number = self.get_hash(ID[prefix_index:i])
                if hash_number not in self.hash_dict:
                    self.hash_dict[hash_number] = set()
                self.hash_dict[hash_number].add(ID[i])
        for key in self.hash_dict.keys():
            self.hash_dict[key] = list(self.hash_dict[key])

    def get_hash(self, x):
        x = [str(_) for _ in x]
        return "-".join(x)

    def prefix_allowed_tokens_fn(self, batch_id, input_ids):
        hash_number = self.get_hash(input_ids)
        if hash_number in self.hash_dict:
            return self.hash_dict[hash_number]
        return []

    def _set_signature_columns_if_needed(self):
        if self._signature_columns is None:
            self._signature_columns = ["prompt"]

    def _get_train_sampler(self, train_dataset=None) -> Sampler:
        if train_dataset is None:
            train_dataset = self.train_dataset
        return RepeatRandomSampler(
            self.train_dataset, self.num_generations, seed=self.args.seed
        )

    def _get_eval_sampler(self, eval_dataset) -> Sampler:
        return RepeatRandomSampler(
            eval_dataset, self.num_generations, seed=self.args.seed
        )

    def _get_per_token_logps(self, model, input_ids, attention_mask, logits_to_keep):
        logits = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            logits_to_keep=logits_to_keep + 1,
        ).logits
        logits = logits[:, :-1, :]
        input_ids = input_ids[:, -logits_to_keep:]
        logits = logits[:, -logits_to_keep:]
        return selective_log_softmax(logits, input_ids)

    def _prepare_inputs(
        self, inputs: dict[str, Union[torch.Tensor, Any]]
    ) -> dict[str, Union[torch.Tensor, Any]]:
        device = self.accelerator.device
        prompts = [x["prompt"] for x in inputs]
        prompts_text = [
            maybe_apply_chat_template(example, self.processing_class)["prompt"]
            for example in inputs
        ]
        prompt_inputs = self.processing_class(
            prompts_text,
            return_tensors="pt",
            padding=True,
            padding_side="left",
            add_special_tokens=False,
        )
        prompt_inputs = super()._prepare_inputs(prompt_inputs)
        (prompt_ids, prompt_mask) = (
            prompt_inputs["input_ids"],
            prompt_inputs["attention_mask"],
        )
        if self.max_prompt_length is not None:
            prompt_ids = prompt_ids[:, -self.max_prompt_length :]
            prompt_mask = prompt_mask[:, -self.max_prompt_length :]
        ccc = ConstrainedLogitsProcessor(
            prefix_allowed_tokens_fn=self.prefix_allowed_tokens_fn,
            num_beams=self.num_generations,
            base_model=self.base_model,
            eos_token_id=self.processing_class.eos_token_id,
        )
        self.logits_processor = LogitsProcessorList(
            [TemperatureLogitsWarper(temperature=self.temperature), ccc]
        )
        self.test_lp_list = LogitsProcessorList([ccc])
        with unwrap_model_for_generation(
            self.model, self.accelerator
        ) as unwrapped_model:
            dedup_prompt = []
            dedup_mask = []
            for i in range(len(prompt_ids)):
                if i % self.num_generations == 0:
                    dedup_prompt.append(prompt_ids[i])
                    dedup_mask.append(prompt_mask[i])
            dedup_prompt_ids = torch.stack(dedup_prompt).to(device)
            dedup_prompt_mask = torch.stack(dedup_mask).to(device)
            prompt_completion_ids = unwrapped_model.generate(
                dedup_prompt_ids,
                attention_mask=dedup_prompt_mask,
                generation_config=self.generation_config,
                logits_processor=self.logits_processor,
            )
        prompt_length = prompt_ids.size(1)
        prompt_ids = prompt_completion_ids[:, :prompt_length]
        completion_ids = prompt_completion_ids[:, prompt_length:]
        is_eos = completion_ids == self.processing_class.eos_token_id
        eos_idx = torch.full(
            (is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=device
        )
        eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
        sequence_indices = torch.arange(is_eos.size(1), device=device).expand(
            is_eos.size(0), -1
        )
        completion_mask = (sequence_indices <= eos_idx.unsqueeze(1)).int()
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        logits_to_keep = completion_ids.size(1)
        with torch.inference_mode():
            if self.ref_model is not None:
                ref_per_token_logps = self._get_per_token_logps(
                    self.ref_model,
                    prompt_completion_ids,
                    attention_mask,
                    logits_to_keep,
                )
            else:
                with self.accelerator.unwrap_model(self.model).disable_adapter():
                    ref_per_token_logps = self._get_per_token_logps(
                        self.model,
                        prompt_completion_ids,
                        attention_mask,
                        logits_to_keep,
                    )
        if self.base_model.lower().find("llama") > -1:
            completions_text = self.processing_class.batch_decode(
                completion_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
        else:
            completions_text = self.processing_class.batch_decode(
                completion_ids, skip_special_tokens=True
            )
        if is_conversational(inputs[0]):
            completions = []
            for prompt, completion in zip(prompts, completions_text):
                bootstrap = (
                    prompt.pop()["content"] if prompt[-1]["role"] == "assistant" else ""
                )
                completions.append(
                    [{"role": "assistant", "content": bootstrap + completion}]
                )
        else:
            completions = completions_text
        div_lis = [
            len(set(completions_text[i : i + self.num_generations]))
            / self.num_generations
            for i in range(0, len(completions_text), self.num_generations)
        ]
        cate_diversity = sum(div_lis) / len(div_lis)
        completion_ids_cpu = completion_ids.cpu().numpy()
        total_ids = set()
        num_tokens = 0
        for ids in completion_ids_cpu:
            ids = ids[ids != self.processing_class.pad_token_id]
            total_ids.update(set(ids))
            num_tokens += len(ids)
        num_unique_tokens = len(total_ids)
        token_diversity = num_unique_tokens / num_tokens if num_tokens > 0 else 0.0
        rewards_per_func = torch.zeros(
            len(prompts), len(self.reward_funcs), device=device
        )
        for i, (reward_func, reward_processing_class) in enumerate(
            zip(self.reward_funcs, self.reward_processing_classes)
        ):
            if isinstance(reward_func, nn.Module):
                if is_conversational(inputs[0]):
                    messages = [
                        {"messages": p + c} for (p, c) in zip(prompts, completions)
                    ]
                    texts = [
                        apply_chat_template(x, reward_processing_class)["text"]
                        for x in messages
                    ]
                else:
                    texts = [p + c for (p, c) in zip(prompts, completions)]
                reward_inputs = reward_processing_class(
                    texts,
                    return_tensors="pt",
                    padding=True,
                    padding_side="right",
                    add_special_tokens=False,
                )
                reward_inputs = super()._prepare_inputs(reward_inputs)
                with torch.inference_mode():
                    rewards_per_func[:, i] = reward_func(**reward_inputs).logits[:, 0]
            else:
                keys = [key for key in inputs[0] if key not in ["prompt", "completion"]]
                reward_kwargs = {
                    key: [example[key] for example in inputs] for key in keys
                }
                output_reward_func = reward_func(
                    prompts=prompts, completions=completions, **reward_kwargs
                )
                rewards_per_func[:, i] = torch.tensor(
                    output_reward_func, dtype=torch.float32, device=device
                )
        rewards_per_func = gather(rewards_per_func)
        rewards = (rewards_per_func * self.reward_weights.to(device).unsqueeze(0)).sum(
            dim=1
        )
        grouped_rewards = rewards.view(-1, self.num_generations)
        mean_grouped_rewards = grouped_rewards.mean(dim=1)
        std_grouped_rewards = grouped_rewards.std(dim=1)
        zero_variance_groups = std_grouped_rewards <= 1e-08
        mean_grouped_rewards = mean_grouped_rewards.repeat_interleave(
            self.num_generations, dim=0
        )
        std_grouped_rewards = std_grouped_rewards.repeat_interleave(
            self.num_generations, dim=0
        )
        advantages = (rewards - mean_grouped_rewards) / (std_grouped_rewards + 0.0001)
        process_slice = slice(
            self.accelerator.process_index * len(prompts),
            (self.accelerator.process_index + 1) * len(prompts),
        )
        advantages = advantages[process_slice]
        sliced_rewards = rewards[process_slice]
        reward_per_func = rewards_per_func.mean(0)
        for i, reward_func in enumerate(self.reward_funcs):
            if isinstance(reward_func, nn.Module):
                reward_func_name = reward_func.config._name_or_path.split("/")[-1]
            else:
                reward_func_name = reward_func.__name__
            self._metrics[f"rewards/{reward_func_name}"].append(
                reward_per_func[i].item()
            )
        self._metrics["reward"].append(rewards.mean().item())
        self._metrics["reward_variance"].append(rewards.var(unbiased=False).item())
        self._metrics["reward_std"].append(std_grouped_rewards.mean().item())
        self._metrics["zero_variance_group_fraction"].append(
            zero_variance_groups.float().mean().item()
        )
        self._metrics["effective_update_group_fraction"].append(
            (~zero_variance_groups).float().mean().item()
        )
        self._metrics["nonzero_reward_group_fraction"].append(
            (grouped_rewards.abs().amax(dim=1) > 1e-08).float().mean().item()
        )
        self._metrics["categorical_diversity"].append(cate_diversity)
        self._metrics["token_diversity"].append(token_diversity)
        if (
            self.log_completions
            and self.state.global_step % self.args.logging_steps == 0
            and ("wandb" in self.args.report_to)
        ):
            import pandas as pd

            table = {
                "step": [str(self.state.global_step)] * len(rewards),
                "prompt": gather_object(prompts_text),
                "completion": gather_object(completions_text),
                "reward": rewards.tolist(),
            }
            df = pd.DataFrame(table)
            if wandb.run is not None and self.accelerator.is_main_process:
                wandb.log({"completions": wandb.Table(dataframe=df)})
        return {
            "prompt_ids": prompt_ids,
            "prompt_mask": prompt_mask,
            "completion_ids": completion_ids,
            "completion_mask": completion_mask,
            "ref_per_token_logps": ref_per_token_logps,
            "advantages": advantages,
            "sliced_rewards": sliced_rewards,
        }

    def compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None
    ):
        if return_outputs:
            raise ValueError("The GRPOTrainer does not support returning outputs")
        (prompt_ids, prompt_mask) = (inputs["prompt_ids"], inputs["prompt_mask"])
        (completion_ids, completion_mask) = (
            inputs["completion_ids"],
            inputs["completion_mask"],
        )
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        logits_to_keep = completion_ids.size(1)
        per_token_logps = self._get_per_token_logps(
            model, input_ids, attention_mask, logits_to_keep
        )
        ref_per_token_logps = inputs["ref_per_token_logps"]
        per_token_kl = (
            torch.exp(ref_per_token_logps - per_token_logps)
            - (ref_per_token_logps - per_token_logps)
            - 1
        )
        advantages = inputs["advantages"]
        per_token_loss = torch.exp(
            per_token_logps - per_token_logps.detach()
        ) * advantages.unsqueeze(1)
        per_token_loss = -(per_token_loss - self.beta * per_token_kl)
        loss = (
            (per_token_loss * completion_mask).sum(dim=1) / completion_mask.sum(dim=1)
        ).mean()
        completion_length = (
            self.accelerator.gather_for_metrics(completion_mask.sum(1))
            .float()
            .mean()
            .item()
        )
        self._metrics["completion_length"].append(completion_length)
        mean_kl = (
            (per_token_kl * completion_mask).sum(dim=1) / completion_mask.sum(dim=1)
        ).mean()
        self._metrics["kl"].append(
            self.accelerator.gather_for_metrics(mean_kl).mean().item()
        )
        return loss

    def prediction_step(
        self,
        model,
        inputs,
        prediction_loss_only,
        ignore_keys: Optional[list[str]] = None,
    ):
        inputs = self._prepare_inputs(inputs)
        with torch.no_grad():
            with self.compute_loss_context_manager():
                loss = self.compute_loss(model, inputs)
            loss = loss.mean().detach()
        return (loss, None, None)

    def log(self, logs: dict[str, float], start_time: Optional[float] = None) -> None:
        metrics = {key: sum(val) / len(val) for (key, val) in self._metrics.items()}
        if next(iter(logs.keys())).startswith("eval_"):
            metrics = {f"eval_{key}": val for (key, val) in metrics.items()}
        logs = {**logs, **metrics}
        if version.parse(transformers.__version__) >= version.parse("4.47.0.dev0"):
            super().log(logs, start_time)
        else:
            super().log(logs)
        self._metrics.clear()


os.environ["WANDB_MODE"] = "disabled"


def seed_training(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train(
    model_path: str = "",
    seed: int = 42,
    train_file: str = "",
    eval_file: str = "",
    info_file: str = "",
    wandb_project: str = "",
    wandb_run_name: str = "",
    output_dir: str = "",
    train_batch_size: int = 32,
    eval_batch_size: int = 32,
    gradient_accumulation_steps: int = 1,
    max_steps: int = -1,
    max_completion_length: int = 128,
    temperature: float = 1.0,
    eval_step: float = 0.199,
    num_generations: int = 16,
    num_train_epochs: int = 1,
    learning_rate: float = 1e-06,
    beta: float = 0.04,
    save_strategy: str = "steps",
    save_steps: float = 0.1,
    save_total_limit: int = 20,
    sid_index_path: str = "",
    item_meta_path: str = "",
    manifest_path: str = "",
    eval_strategy: str = "steps",
    save_final_model: bool = True,
    attention_backend: str = "math",
):
    if attention_backend == "math":
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    elif attention_backend == "sdpa":
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_math_sdp(True)
    else:
        raise ValueError(f"unsupported attention_backend: {attention_backend}")
    print(f"attention_backend: {attention_backend}")
    seed_training(seed)
    print("KuaiRec")
    if not manifest_path:
        raise ValueError("manifest_path is required for the frozen KuaiRec RL baseline")
    (train_records, eval_records, manifest_audit) = load_manifest_records(
        manifest_path=manifest_path,
        train_file=train_file,
        eval_file=eval_file,
        item_meta_path=item_meta_path,
        sid_index_path=sid_index_path,
    )
    print(
        "KuaiRec RL manifest audit:",
        json.dumps(manifest_audit, ensure_ascii=False, sort_keys=True),
    )
    train_dataset = Dataset.from_list(train_records).shuffle(seed=seed)
    eval_dataset = Dataset.from_list(eval_records).shuffle(seed=seed)
    print("train_dataset: ", train_dataset)
    print("eval_dataset: ", eval_dataset)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    ndcg_rewards = [-1.0 / math.log2(i + 2) for i in range(num_generations)]
    ndcg_rewards = [-elm / sum(ndcg_rewards) for elm in ndcg_rewards]

    def ndcg_rule_reward(prompts, completions, target=None, **_):
        targets = target
        repeat = num_generations
        rewards = []
        flag = False
        lis = []
        for i, completion in enumerate(completions):
            if completion.strip('\n"') == targets[i].strip('\n"'):
                flag = True
                lis.append(0.0)
            else:
                lis.append(ndcg_rewards[i % num_generations])
            if (i + 1) % num_generations == 0:
                if flag:
                    rewards.extend(lis)
                else:
                    rewards.extend([0.0] * repeat)
                flag = False
                lis = []
        return rewards

    def rule_reward(prompts, completions, target=None, **_):
        targets = target
        rewards = []
        for i, completion in enumerate(completions):
            if completion.strip('\n" ') == targets[i].strip('\n" '):
                rewards.append(1.0)
            else:
                rewards.append(0.0)
        return rewards

    reward_fun = [rule_reward, ndcg_rule_reward]
    os.environ["WANDB_PROJECT"] = wandb_project
    os.environ["WANDB_MODE"] = "offline"
    training_args = GRPOConfig(
        output_dir=output_dir,
        seed=seed,
        model_init_kwargs={"torch_dtype": "bfloat16"},
        save_steps=save_steps,
        save_total_limit=save_total_limit,
        eval_strategy=eval_strategy,
        max_completion_length=max_completion_length,
        num_generations=num_generations,
        temperature=temperature,
        sync_ref_model=True,
        per_device_eval_batch_size=eval_batch_size,
        per_device_train_batch_size=train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        eval_steps=eval_step,
        logging_steps=1,
        learning_rate=learning_rate,
        beta=beta,
        warmup_ratio=0.03,
        max_grad_norm=0.3,
        num_train_epochs=num_train_epochs,
        max_steps=max_steps,
        bf16=True,
        optim="paged_adamw_32bit",
        lr_scheduler_type="cosine",
        remove_unused_columns=False,
        save_strategy=save_strategy,
        report_to="none",
        run_name=wandb_run_name,
    )
    trainer = ReReTrainer(
        model=model_path,
        base_model=model_path,
        info_file=info_file,
        reward_funcs=reward_fun,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        args=training_args,
    )
    trainer.train()
    trainer.accelerator.wait_for_everyone()
    if save_final_model:
        trainer.save_model(output_dir)
        trainer.accelerator.wait_for_everyone()
        final_checkpoint = os.path.join(output_dir, "final_checkpoint")
        trainer.save_model(final_checkpoint)
        if trainer.is_world_process_zero():
            tokenizer.save_pretrained(final_checkpoint)
    trainer.accelerator.wait_for_everyone()
    trainer.accelerator.end_training()
