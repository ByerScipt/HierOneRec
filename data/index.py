# Modified for HierOneRec; derived from MiniOneRec under Apache-2.0.
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from accelerate import Accelerator
from accelerate.utils import gather_object
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


def clean_text(value: object) -> str:
    if value is None:
        return ""
    return " ".join(str(value).replace("\n", " ").split()).strip()


def embed_main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--item-file", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-Embedding-4B")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=2048)
    args = parser.parse_args(argv)
    accelerator = Accelerator()
    items = json.loads(args.item_file.read_text(encoding="utf-8"))
    ordered = []
    for raw_item_id, feature in items.items():
        item_id = int(raw_item_id)
        parts = [
            clean_text(feature.get("title")),
            clean_text(feature.get("description")),
        ]
        text = " ".join((part for part in parts if part)) or "unknown item"
        ordered.append((item_id, text))
    ordered.sort(key=lambda pair: pair[0])
    expected_ids = list(range(len(ordered)))
    actual_ids = [item_id for (item_id, _) in ordered]
    if actual_ids != expected_ids:
        raise ValueError(
            "RQ-VAE row invariant failed: KuaiRec item ids are not contiguous 0..N-1"
        )
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModel.from_pretrained(
        args.model,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    ).to(accelerator.device)
    model.eval()
    total = len(ordered)
    chunk = int(np.ceil(total / accelerator.num_processes))
    start = accelerator.process_index * chunk
    end = min(start + chunk, total)
    local = ordered[start:end]
    local_results: list[tuple[int, np.ndarray]] = []
    progress = tqdm(
        local,
        desc=f"rank{accelerator.process_index}",
        disable=not accelerator.is_local_main_process,
    )
    batch: list[tuple[int, str]] = []

    def encode(current: list[tuple[int, str]]) -> None:
        if not current:
            return
        (ids, texts) = zip(*current)
        encoded = tokenizer(
            list(texts),
            max_length=args.max_length,
            truncation=True,
            return_tensors="pt",
            padding=True,
        ).to(accelerator.device)
        with torch.inference_mode():
            hidden = model(**encoded).last_hidden_state
            mask = encoded.attention_mask.unsqueeze(-1).expand_as(hidden).float()
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-09)
        for item_id, embedding in zip(ids, pooled.float().cpu().numpy(), strict=True):
            local_results.append((item_id, embedding))

    for pair in progress:
        batch.append(pair)
        if len(batch) == args.batch_size:
            encode(batch)
            batch = []
    encode(batch)
    accelerator.wait_for_everyone()
    gathered = gather_object(local_results)
    if accelerator.is_main_process:
        gathered.sort(key=lambda pair: pair[0])
        if [item_id for (item_id, _) in gathered] != expected_ids:
            raise RuntimeError(
                "distributed embedding gather lost or duplicated item ids"
            )
        embeddings = np.stack([embedding for (_, embedding) in gathered]).astype(
            np.float32
        )
        if not np.isfinite(embeddings).all():
            raise RuntimeError("embedding matrix contains NaN or Inf")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.output, embeddings)
        print(
            json.dumps(
                {
                    "items": total,
                    "shape": list(embeddings.shape),
                    "output": str(args.output),
                }
            )
        )


def collision_groups(values: np.ndarray) -> list[list[int]]:
    groups: dict[str, list[int]] = {}
    for index, value in enumerate(values.tolist()):
        groups.setdefault(value, []).append(index)
    return [items for items in groups.values() if len(items) > 1]


def export_baseline(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args(argv)
    from rq.model import RQVAE, EmbDataset

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint["args"]
    data = EmbDataset(str(args.embeddings))
    model = RQVAE(
        in_dim=data.dim,
        num_emb_list=config.num_emb_list,
        e_dim=config.e_dim,
        layers=config.layers,
        dropout_prob=config.dropout_prob,
        bn=config.bn,
        loss_type=config.loss_type,
        quant_loss_weight=config.quant_loss_weight,
        beta=config.beta,
        kmeans_init=config.kmeans_init,
        kmeans_iters=config.kmeans_iters,
        sk_epsilons=config.sk_epsilons,
        sk_iters=config.sk_iters,
    )
    model.load_state_dict(checkpoint["state_dict"])
    model = model.to(args.device).eval()
    loader = DataLoader(
        data,
        num_workers=config.num_workers,
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=True,
    )
    prefixes = ["<a_{}>", "<b_{}>", "<c_{}>", "<d_{}>", "<e_{}>"]
    all_indices: list[list[str]] = []
    with torch.inference_mode():
        for values in tqdm(loader):
            indices = model.get_indices(values.to(args.device), use_sk=False)
            indices = indices.view(-1, indices.shape[-1]).cpu().numpy()
            all_indices.extend(
                [
                    [
                        prefixes[level].format(int(code))
                        for (level, code) in enumerate(row)
                    ]
                    for row in indices
                ]
            )
    indices_array = np.asarray(all_indices)
    indices_str = np.asarray([str(row) for row in all_indices])
    initial_extra = len(indices_str) - len(set(indices_str.tolist()))
    for vq in model.rq.vq_layers[:-1]:
        vq.sk_epsilon = 0.0
    if model.rq.vq_layers[-1].sk_epsilon == 0.0:
        model.rq.vq_layers[-1].sk_epsilon = 0.003
    iterations = 0
    with torch.inference_mode():
        while iterations < 20 and len(set(indices_str.tolist())) != len(indices_str):
            for group in collision_groups(indices_str):
                values = data[group].to(args.device)
                reassigned = model.get_indices(values, use_sk=True)
                reassigned = reassigned.view(-1, reassigned.shape[-1]).cpu().numpy()
                for item, row in zip(group, reassigned, strict=True):
                    tokens = [
                        prefixes[level].format(int(code))
                        for (level, code) in enumerate(row)
                    ]
                    indices_array[item] = tokens
                    indices_str[item] = str(tokens)
            iterations += 1
    counts = collections.Counter(indices_str.tolist())
    final_extra = len(indices_str) - len(counts)
    result = {
        str(item): list(tokens) for (item, tokens) in enumerate(indices_array.tolist())
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    report = {
        "checkpoint": str(args.checkpoint),
        "items": len(result),
        "levels": len(indices_array[0]),
        "initial_collision_extras": initial_extra,
        "final_collision_extras": final_extra,
        "max_bucket": max(counts.values()),
        "sinkhorn_collision_iterations": iterations,
        "output": str(args.output),
    }
    args.output.with_suffix(".report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


class ResidualEncoderWrapper(nn.Module):
    def __init__(self, original_encoder: nn.Module) -> None:
        super().__init__()
        self.mlp = original_encoder

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return values + self.mlp(values)


def export_hierarchical(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args(argv)
    from rq.model import RQVAE, EmbDataset

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint["args"]
    data = EmbDataset(str(args.embeddings))
    if len(config.num_emb_list) != 3 or list(config.num_emb_list) != [256, 256, 256]:
        raise ValueError(
            f"expected the frozen 3x256 codebook, got {config.num_emb_list}"
        )
    if config.e_dim != data.dim:
        raise ValueError(
            f"RQ-Kmeans+ residual e_dim must equal input dim: {config.e_dim} != {data.dim}"
        )
    model = RQVAE(
        in_dim=data.dim,
        num_emb_list=config.num_emb_list,
        e_dim=config.e_dim,
        layers=config.layers,
        dropout_prob=config.dropout_prob,
        bn=config.bn,
        loss_type=config.loss_type,
        quant_loss_weight=config.quant_loss_weight,
        beta=config.beta,
        kmeans_init=False,
        kmeans_iters=config.kmeans_iters,
        sk_epsilons=config.sk_epsilons,
        sk_iters=config.sk_iters,
    )
    model.encoder = ResidualEncoderWrapper(model.encoder)
    load_result = model.load_state_dict(checkpoint["state_dict"], strict=True)
    if load_result.missing_keys or load_result.unexpected_keys:
        raise RuntimeError(f"checkpoint mismatch: {load_result}")
    model = model.to(args.device).eval()
    loader = DataLoader(
        data,
        num_workers=config.num_workers,
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=True,
    )
    all_codes: list[np.ndarray] = []
    with torch.inference_mode():
        for values in tqdm(loader, desc="RQ-Kmeans+ SID export"):
            indices = model.get_indices(values.to(args.device), use_sk=False)
            rows = indices.view(-1, indices.shape[-1]).cpu().numpy()
            all_codes.append(rows)
    codes = np.concatenate(all_codes, axis=0).astype(np.int64) + 1
    groups: dict[tuple[int, int, int], list[int]] = {}
    for item, row in enumerate(codes.tolist()):
        groups.setdefault(tuple(row), []).append(item)
    result: dict[str, list[str]] = {}
    for item, row in enumerate(codes.tolist()):
        tokens = [f"<a_{row[0]}>", f"<b_{row[1]}>", f"<c_{row[2]}>"]
        members = groups[tuple(row)]
        if len(members) > 1:
            tokens.append(f"<d_{members.index(item) + 1}>")
        result[str(item)] = tokens
    raw_collision_groups = [members for members in groups.values() if len(members) > 1]
    final_paths = {tuple(tokens) for tokens in result.values()}
    if len(final_paths) != len(result):
        raise RuntimeError("ordinal tie-break failed to produce one SID per item")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    report = {
        "method": "official MiniOneRec RQ-Kmeans+ 3x256 + ordinal collision tie-break",
        "checkpoint": str(args.checkpoint),
        "items": len(result),
        "semantic_levels": 3,
        "semantic_codebook_size": 256,
        "raw_unique_semantic_paths": len(groups),
        "raw_collision_extras": len(result) - len(groups),
        "raw_collision_groups": len(raw_collision_groups),
        "raw_collision_items": sum((len(members) for members in raw_collision_groups)),
        "raw_max_bucket": max(map(len, groups.values())),
        "collision_policy": "ordinal",
        "tie_break": "one-based ordinal <d_n>, only for collided paths",
        "three_token_items": sum((len(tokens) == 3 for tokens in result.values())),
        "four_token_items": sum((len(tokens) == 4 for tokens in result.values())),
        "final_unique_paths": len(final_paths),
        "final_collision_extras": len(result) - len(final_paths),
        "evaluation_unit": "item",
        "output": str(args.output),
    }
    args.output.with_suffix(".report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


def index_main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variant", choices=["baseline", "hieronerec"], default="hieronerec"
    )
    parser.add_argument(
        "--embeddings", type=Path, default=Path("artifacts/index/items.npy")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/index"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=10000)
    args = parser.parse_args(argv)
    from data.dataset import run

    checkpoint = args.checkpoint
    if checkpoint is None:
        from rq.train import (
            residual_kmeans_constrained,
            train_baseline,
            train_hierarchical,
        )

        output = args.output_dir / args.variant
        output.mkdir(parents=True, exist_ok=True)
        options = [
            "--data_path",
            str(args.embeddings),
            "--ckpt_dir",
            str(output),
            "--epochs",
            str(args.epochs),
            "--device",
            args.device,
        ]
        if args.variant == "baseline":
            train_baseline(options + ["--lr", "1e-3", "--batch_size", "20480"])
        else:
            embeddings = np.load(args.embeddings).astype(np.float32)
            (_, codebooks, _) = residual_kmeans_constrained(
                embeddings, K=256, L=3, max_iter=100, random_state=42
            )
            codebook_path = output / "codebooks.npz"
            np.savez_compressed(
                codebook_path,
                **{f"codebook_{i}": value for (i, value) in enumerate(codebooks)},
            )
            train_hierarchical(
                options
                + [
                    "--pretrained_codebook_path",
                    str(codebook_path),
                    "--e_dim",
                    str(embeddings.shape[1]),
                    "--lr",
                    "1e-4",
                    "--batch_size",
                    "2048",
                ]
            )
        candidates = sorted(
            output.glob("*/best_collision_model.pth"),
            key=lambda path: path.stat().st_mtime,
        )
        if not candidates:
            raise RuntimeError("index training did not produce a checkpoint")
        checkpoint = candidates[-1]
    export = export_baseline if args.variant == "baseline" else export_hierarchical
    run(
        export,
        embeddings=args.embeddings,
        checkpoint=checkpoint,
        output=args.output_dir / (args.variant + ".json"),
        device=args.device,
    )
