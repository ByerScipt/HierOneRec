# Modified for HierOneRec; derived from MiniOneRec under Apache-2.0.
from __future__ import annotations

import argparse
import json
import os
import random
from functools import partial
from pathlib import Path

import numpy as np
import torch
import transformers
import yaml
from torch.optim.lr_scheduler import LambdaLR


class TokenExtender:
    def __init__(self, data_path, dataset, index_file=".index.json"):
        self.data_path = data_path
        self.dataset = dataset
        self.index_file = index_file
        self.indices = None
        self.new_tokens = None

    def _load_data(self):
        with open(
            os.path.join(self.data_path, self.dataset + self.index_file), "r"
        ) as f:
            self.indices = json.load(f)

    def get_new_tokens(self):
        if self.new_tokens is not None:
            return self.new_tokens
        if self.indices is None:
            self._load_data()
        self.new_tokens = set()
        for index in self.indices.values():
            for token in index:
                self.new_tokens.add(token)
        self.new_tokens = sorted(list(self.new_tokens))
        return self.new_tokens


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _get_linear_with_min_lr_lambda(
    current_step: int,
    *,
    num_warmup_steps: int,
    num_training_steps: int,
    min_lr_ratio: float,
) -> float:
    if current_step < num_warmup_steps:
        return float(current_step) / float(max(1, num_warmup_steps))
    progress = float(current_step - num_warmup_steps) / float(
        max(1, num_training_steps - num_warmup_steps)
    )
    progress = min(max(progress, 0.0), 1.0)
    return min_lr_ratio + (1.0 - min_lr_ratio) * (1.0 - progress)


class LinearWithMinLRTrainer(transformers.Trainer):
    def __init__(self, *args, linear_min_lr_ratio: float, **kwargs):
        self.linear_min_lr_ratio = linear_min_lr_ratio
        super().__init__(*args, **kwargs)

    def create_scheduler(self, num_training_steps: int, optimizer=None):
        if self.lr_scheduler is None:
            optimizer = self.optimizer if optimizer is None else optimizer
            warmup_steps = self.args.get_warmup_steps(num_training_steps)
            lr_lambda = partial(
                _get_linear_with_min_lr_lambda,
                num_warmup_steps=warmup_steps,
                num_training_steps=num_training_steps,
                min_lr_ratio=self.linear_min_lr_ratio,
            )
            self.lr_scheduler = LambdaLR(optimizer, lr_lambda)
            print(
                f"Using linear_with_min_lr schedule: warmup_steps={warmup_steps}, total_steps={num_training_steps}, min_lr_ratio={self.linear_min_lr_ratio}"
            )
        return self.lr_scheduler


def parse_config(stage, argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config") / ("hieronerec_" + stage + ".yaml"),
    )
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--output-dir")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text())
    if config["variant"] not in ("baseline", "hieronerec") or config["stage"] != stage:
        parser.error(
            "configuration variant or training stage does not match this entrypoint"
        )
    if args.data_root:
        config["data_root"] = str(args.data_root)
    if args.model:
        config["model"] = args.model
    if args.output_dir:
        config["output_dir"] = args.output_dir
    return (args, config)
