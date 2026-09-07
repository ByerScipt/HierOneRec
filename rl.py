from __future__ import annotations

import json
import sys
from pathlib import Path

from data.dataset import TABLES, dataset_layout
from training.common import parse_config


def main():
    (args, config) = parse_config("rl")
    layout = dataset_layout(config["data_root"], partitions=("train", "valid"))
    root = layout["root"]
    prepared = root / "rl"
    protocol = json.loads((prepared / "protocol.json").read_text())
    if (
        protocol["protocol"] != "user_disjoint"
        or protocol["variant"] != config["variant"]
        or Path(protocol["data_root"]).resolve() != root
    ):
        raise ValueError(
            "RL records must be rebuilt for this user-disjoint dataset and variant"
        )
    if config["variant"] == "baseline":
        params = dict(
            config["training"],
            model_path=config["model"],
            output_dir=config["output_dir"],
            train_file=str(root / TABLES["train"]),
            eval_file=str(root / TABLES["valid"]),
            info_file=str(root / "info/KuaiRec.txt"),
            sid_index_path=str(root / "index/KuaiRec.index.json"),
            item_meta_path=str(root / "index/KuaiRec.item.json"),
            manifest_path=str(prepared / "manifest.json"),
        )
        if args.check:
            print(json.dumps(params, indent=2))
            return
        from training.baseline_rl import train

        train(**params)
    else:
        if Path(protocol["checkpoint"]).resolve() != Path(config["model"]).resolve():
            raise ValueError(
                "Prepare RL tokenized records with the selected SFT checkpoint"
            )
        params = dict(
            config["training"],
            checkpoint=config["model"],
            output_dir=config["output_dir"],
            records=str(prepared / "records"),
            validation_records=str(prepared / "valid"),
            sid_index=str(root / "index/KuaiRec.index.json"),
            tier_features=str(prepared / "tier/sid_tier_features.f16.npy"),
            validation_tier_features=str(root / "tier/sid_tier_features.f16.npy"),
        )
        if args.check:
            print(json.dumps(params, indent=2))
            return
        from training.hierarchical_rl import main as train

        argv = [sys.argv[0]]
        for key, value in params.items():
            if value is False or value is None:
                continue
            argv.append("--" + key.replace("_", "-"))
            if value is not True:
                argv.append(str(value))
        sys.argv = argv
        train()


if __name__ == "__main__":
    main()
