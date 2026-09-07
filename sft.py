from __future__ import annotations

import json
import os
from pathlib import Path

from data.dataset import TABLES, context_paths, dataset_layout
from training.common import parse_config


def main():
    (args, config) = parse_config("sft")
    layout = dataset_layout(config["data_root"], partitions=("train", "valid"))
    root = layout["root"]
    params = dict(
        config["training"],
        base_model=config["model"],
        output_dir=config["output_dir"],
        train_file=str(root / TABLES["train"]),
        eval_file=str(root / TABLES["valid"]),
        sid_index_path=str(root / "index/KuaiRec.index.json"),
        item_meta_path=str(root / "index/KuaiRec.item.json"),
        category="KuaiRec",
    )
    if config["variant"] == "hieronerec":
        params.update(context_paths(root))
        for name in ["tier", "gap", "feedback"]:
            params[name + "_train_offset"] = layout["offsets"]["train"]
            params[name + "_valid_offset"] = layout["offsets"]["valid"]
    if args.check:
        print(json.dumps(params, indent=2))
        return
    if config["variant"] == "baseline":
        from training.baseline_sft import train
    else:
        from training.hierarchical_sft import train
    os.environ["SFT_DATA_CACHE_DIR"] = str(Path(config["output_dir"]) / "dataset_cache")
    train(**params)


if __name__ == "__main__":
    main()
