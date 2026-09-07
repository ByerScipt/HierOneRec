from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from accelerate import Accelerator
from datasets import concatenate_datasets, load_from_disk
from torch.utils.data import DataLoader, DistributedSampler
from transformers import AutoTokenizer, LogitsProcessor, LogitsProcessorList
from trl.trainer.utils import selective_log_softmax

from training.model import SidTierQwen2ForCausalLM


class TrieLogitsProcessor(LogitsProcessor):
    def __init__(
        self,
        trie: dict[tuple[int, ...], tuple[int, ...]],
        start_length: int,
        eos_token_id: int,
        seed_prefix: tuple[int, ...] = (),
    ) -> None:
        self.trie = trie
        self.start_length = int(start_length)
        self.eos_token_id = int(eos_token_id)
        self.seed_prefix = seed_prefix

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor):
        constrained = torch.full_like(scores, -torch.inf)
        for row in range(len(input_ids)):
            generated = tuple(
                (int(value) for value in input_ids[row, self.start_length :].tolist())
            )
            if len(generated) < len(self.seed_prefix):
                allowed = (self.seed_prefix[len(generated)],)
                if os.environ.get("TREE_RL_DEBUG") == "1" and row == 0:
                    print(
                        f"guided-trie generated={generated} allowed={allowed}",
                        flush=True,
                    )
                indices = torch.tensor(allowed, dtype=torch.long, device=scores.device)
                constrained[row, indices] = scores[row, indices]
                continue
            prefix = generated
            allowed = (
                (self.eos_token_id,)
                if prefix and prefix[-1] == self.eos_token_id
                else self.trie.get(prefix)
            )
            if (
                os.environ.get("TREE_RL_DEBUG") == "1"
                and self.seed_prefix
                and (row == 0)
            ):
                print(
                    f"guided-trie generated={generated} prefix={prefix} allowed={allowed}",
                    flush=True,
                )
            if not allowed:
                raise RuntimeError(
                    f"catalog trie has no continuation for prefix {prefix}"
                )
            indices = torch.tensor(allowed, dtype=torch.long, device=scores.device)
            constrained[row, indices] = scores[row, indices]
        return constrained


@dataclass
class Candidate:
    completion: tuple[int, ...]
    sid: tuple[int, ...]
    forced: int
    raw_rank: int | None
    score: float


def encode_catalog_target(tokenizer, text: str) -> tuple[int, ...]:
    values = tokenizer.encode(text)
    while (
        values
        and tokenizer.bos_token_id is not None
        and (values[0] == tokenizer.bos_token_id)
    ):
        values = values[1:]
    while (
        values
        and tokenizer.eos_token_id is not None
        and (values[-1] == tokenizer.eos_token_id)
    ):
        values = values[:-1]
    return tuple((int(value) for value in values))


def build_catalog(sid_index_path: str, tokenizer):
    sid_index = json.loads(Path(sid_index_path).read_text(encoding="utf-8"))
    completion_to_sid: dict[tuple[int, ...], tuple[int, ...]] = {}
    for sid_tokens in sid_index.values():
        if len(sid_tokens) < 3:
            continue
        sid_text = "".join((str(value) for value in sid_tokens))
        sid_tuple = encode_catalog_target(tokenizer, sid_text)
        completion = encode_catalog_target(tokenizer, sid_text + "\n") + (
            tokenizer.eos_token_id,
        )
        previous = completion_to_sid.setdefault(completion, sid_tuple)
        if previous != sid_tuple:
            raise RuntimeError("one physical completion maps to multiple SIDs")
    trie_sets: dict[tuple[int, ...], set[int]] = {}
    for completion in completion_to_sid:
        for index, token in enumerate(completion):
            trie_sets.setdefault(completion[:index], set()).add(token)
    trie = {key: tuple(sorted(value)) for (key, value) in trie_sets.items()}
    lengths = sorted({len(value) for value in completion_to_sid})
    if not lengths or lengths[-1] > 8:
        raise RuntimeError(f"unexpected catalog completion lengths: {lengths}")
    return (completion_to_sid, trie, lengths)


def normalize_completion(values: list[int], eos_id: int) -> tuple[int, ...]:
    try:
        end = values.index(eos_id) + 1
    except ValueError as error:
        raise RuntimeError("constrained generation failed to emit EOS") from error
    return tuple((int(value) for value in values[:end]))


def exact_prefix_depth(candidate: tuple[int, ...], target: tuple[int, ...]) -> int:
    depth = 0
    for left, right in zip(candidate[:3], target[:3]):
        if left != right:
            break
        depth += 1
    return depth


SEMANTIC_DEPTH = 3


def largest_remainder_guidance(
    raw_depths: list[int], budget: int, semantic_depth: int = SEMANTIC_DEPTH
) -> dict[int, int]:
    if budget <= 0:
        return {}
    if not raw_depths or any(
        (depth < 0 or depth > semantic_depth for depth in raw_depths)
    ):
        raise ValueError("raw prefix depths must lie inside the semantic SID tree")
    survival = [1.0] + [
        sum((depth >= level for depth in raw_depths)) / len(raw_depths)
        for level in range(1, semantic_depth + 1)
    ]
    weights = [
        survival[level - 1] - survival[level] for level in range(1, semantic_depth)
    ]
    weights.append(survival[semantic_depth - 1])
    total = sum(weights)
    if total <= 0:
        return {semantic_depth: budget}
    quotas = [budget * weight / total for weight in weights]
    counts = [int(math.floor(value)) for value in quotas]
    remaining = budget - sum(counts)
    order = sorted(
        range(semantic_depth),
        key=lambda index: (quotas[index] - counts[index], weights[index], -index),
        reverse=True,
    )
    for index in order[:remaining]:
        counts[index] += 1
    result = {index + 1: count for (index, count) in enumerate(counts) if count}
    if sum(result.values()) != budget:
        raise RuntimeError("largest-remainder allocator lost guided slots")
    return result


def daso_rewards(
    groups: list[list[Candidate]],
    records,
    sequence_scores: torch.Tensor,
    rank_weight: float = 0.3,
    semantic_depth: int = SEMANTIC_DEPTH,
) -> tuple[torch.Tensor, dict[str, float]]:
    if sequence_scores.shape != (len(groups), len(groups[0])):
        raise RuntimeError("sequence-score matrix does not match rollout groups")
    normalizer = sum((1.0 / math.log2(rank + 2.0) for rank in range(len(groups[0]))))
    rows: list[list[float]] = []
    rank_active = 0
    full_prefix_total = 0.0
    earned_prefix_total = 0.0
    guided_exact = 0
    for group_index, (record, group) in enumerate(zip(records, groups, strict=True)):
        target_completion = tuple(map(int, record["target_ids"]))
        target_sid = tuple(map(int, record["sid_ids"]))
        exact = [candidate.completion == target_completion for candidate in group]
        has_exact = any(exact)
        rank_active += int(has_exact)
        order = sorted(
            range(len(group)),
            key=lambda index: (-float(sequence_scores[group_index, index]), index),
        )
        ranks = {candidate_index: rank for (rank, candidate_index) in enumerate(order)}
        values: list[float] = []
        for candidate_index, candidate in enumerate(group):
            depth = exact_prefix_depth(candidate.sid, target_sid)
            full_prefix = depth / semantic_depth
            earned_prefix = max(0, depth - candidate.forced) / semantic_depth
            full_prefix_total += full_prefix
            earned_prefix_total += earned_prefix
            value = float(exact[candidate_index]) + full_prefix
            if has_exact and (not exact[candidate_index]):
                rank = ranks[candidate_index]
                value -= rank_weight / (normalizer * math.log2(rank + 2.0))
            if exact[candidate_index] and candidate.forced:
                guided_exact += 1
            values.append(value)
        rows.append(values)
    device = sequence_scores.device
    rewards = torch.tensor(rows, dtype=torch.float32, device=device)
    count = max(1, sum((len(group) for group in groups)))
    diagnostics = {
        "rank_active_rate": rank_active / max(1, len(groups)),
        "full_prefix_credit": full_prefix_total / count,
        "earned_prefix_credit": earned_prefix_total / count,
        "guided_exact_rate": guided_exact / count,
    }
    return (rewards, diagnostics)


def left_pad(sequences: list[list[int]], pad_id: int, device):
    width = max(map(len, sequences))
    ids = torch.full((len(sequences), width), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((len(sequences), width), dtype=torch.long, device=device)
    for row, values in enumerate(sequences):
        tensor = torch.tensor(values, dtype=torch.long, device=device)
        ids[row, -len(values) :] = tensor
        mask[row, -len(values) :] = 1
    return (ids, mask)


def extend_left(tensor: torch.Tensor, width: int, value: int | float) -> torch.Tensor:
    if tensor.shape[1] == width:
        return tensor
    padding = torch.full(
        (tensor.shape[0], width - tensor.shape[1]),
        value,
        dtype=tensor.dtype,
        device=tensor.device,
    )
    return torch.cat([padding, tensor], dim=1)


def tier_batch(records, tier_features: np.ndarray, input_dim: int, device):
    values = torch.zeros((len(records), input_dim), dtype=torch.float16, device=device)
    active = torch.zeros(len(records), dtype=torch.bool, device=device)
    for row, record in enumerate(records):
        tier_row = int(record["tier_row_id"])
        if tier_row >= 0:
            values[row] = torch.from_numpy(
                np.array(tier_features[tier_row], dtype=np.float16, copy=True)
            ).to(device)
            active[row] = True
    return (values, active)


def expanded_tier_batch(records, repeats: int, tier_features, input_dim: int, device):
    repeated = [record for record in records for _ in range(repeats)]
    return tier_batch(repeated, tier_features, input_dim, device)


def generate_raw(
    model,
    records,
    tier_features,
    input_dim: int,
    tokenizer,
    trie,
    max_completion: int,
    num_beams: int,
):
    device = next(model.parameters()).device
    prompts = [list(map(int, record["prompt_ids"])) for record in records]
    (prompt_ids, prompt_mask) = left_pad(prompts, tokenizer.pad_token_id, device)
    (tier_values, tier_mask) = tier_batch(records, tier_features, input_dim, device)
    processor = LogitsProcessorList(
        [TrieLogitsProcessor(trie, prompt_ids.shape[1], tokenizer.eos_token_id)]
    )
    output = model.generate(
        input_ids=prompt_ids,
        attention_mask=prompt_mask,
        tier_features=tier_values,
        tier_mask=tier_mask,
        logits_processor=processor,
        max_new_tokens=max_completion,
        num_beams=num_beams,
        num_return_sequences=num_beams,
        do_sample=False,
        length_penalty=0.0,
        early_stopping=True,
        return_dict_in_generate=True,
        output_scores=True,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        use_cache=True,
        use_model_defaults=False,
    )
    generated = output.sequences[:, prompt_ids.shape[1] :].detach().cpu().tolist()
    sequence_scores = getattr(output, "sequences_scores", None)
    scores = (
        sequence_scores.detach().float().cpu().tolist()
        if sequence_scores is not None
        else [0.0] * len(generated)
    )
    return (generated, scores)


def generate_guided(
    model,
    record,
    forced_prefix: tuple[int, ...],
    count: int,
    tier_features,
    input_dim: int,
    tokenizer,
    trie,
    max_completion: int,
):
    device = next(model.parameters()).device
    prompt = list(map(int, record["prompt_ids"]))
    (prompt_ids, prompt_mask) = left_pad([prompt], tokenizer.pad_token_id, device)
    (tier_values, tier_mask) = tier_batch([record], tier_features, input_dim, device)
    processor = LogitsProcessorList(
        [
            TrieLogitsProcessor(
                trie, prompt_ids.shape[1], tokenizer.eos_token_id, forced_prefix
            )
        ]
    )
    output = model.generate(
        input_ids=prompt_ids,
        attention_mask=prompt_mask,
        tier_features=tier_values,
        tier_mask=tier_mask,
        logits_processor=processor,
        max_new_tokens=max_completion,
        num_beams=count,
        num_return_sequences=count,
        do_sample=False,
        length_penalty=0.0,
        early_stopping=True,
        return_dict_in_generate=True,
        output_scores=True,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        use_cache=True,
        use_model_defaults=False,
    )
    suffixes = output.sequences[:, prompt_ids.shape[1] :].detach().cpu().tolist()
    sequence_scores = getattr(output, "sequences_scores", None)
    scores = (
        sequence_scores.detach().float().cpu().tolist()
        if sequence_scores is not None
        else [0.0] * len(suffixes)
    )
    return (suffixes, scores)


def generated_candidate_groups(
    generated, scores, records, group_size: int, tokenizer, completion_to_sid
) -> list[list[Candidate]]:
    groups: list[list[Candidate]] = []
    for group_index, _ in enumerate(records):
        group: list[Candidate] = []
        seen: set[tuple[int, ...]] = set()
        for offset in range(group_size):
            index = group_index * group_size + offset
            completion = normalize_completion(generated[index], tokenizer.eos_token_id)
            if completion in seen:
                continue
            sid = completion_to_sid.get(completion)
            if sid is None:
                raise RuntimeError("constrained beam emitted an out-of-catalog SID")
            seen.add(completion)
            group.append(Candidate(completion, sid, 0, offset, float(scores[index])))
        if len(group) != group_size:
            raise RuntimeError(
                f"Beam-{group_size} returned only {len(group)} unique catalog items"
            )
        groups.append(group)
    return groups


def rollout_groups(
    model,
    records,
    tier_features,
    input_dim,
    tokenizer,
    completion_to_sid,
    trie,
    max_completion,
    num_beams,
    guided_max,
    raw_floor,
    seed=42,
):
    (generated, scores) = generate_raw(
        model,
        records,
        tier_features,
        input_dim,
        tokenizer,
        trie,
        max_completion,
        num_beams,
    )
    groups: list[list[Candidate]] = []
    diagnostics: list[dict[str, Any]] = []
    for group_index, record in enumerate(records):
        target_completion = tuple(map(int, record["target_ids"]))
        target_sid = tuple(map(int, record["sid_ids"]))
        raw = generated_candidate_groups(
            generated[group_index * num_beams : (group_index + 1) * num_beams],
            scores[group_index * num_beams : (group_index + 1) * num_beams],
            [record],
            num_beams,
            tokenizer,
            completion_to_sid,
        )[0]
        seen = {candidate.completion for candidate in raw}
        exact_raw = any((item.completion == target_completion for item in raw))
        raw_depths = [exact_prefix_depth(item.sid, target_sid) for item in raw]
        guided_added = 0
        guide_depth = 0
        guide_depth_counts: dict[int, int] = {}
        final = list(raw)
        if not exact_raw:
            average_depth = float(np.mean(raw_depths))
            budget = max(
                1,
                min(
                    guided_max,
                    int(math.ceil(guided_max * (1.0 - average_depth / SEMANTIC_DEPTH))),
                ),
            )
            budget = min(budget, num_beams - raw_floor)
            max_legal_depth = min(SEMANTIC_DEPTH, len(target_sid) - 1)
            guide_depth_counts = largest_remainder_guidance(
                raw_depths, budget, max_legal_depth
            )
            guided: list[Candidate] = []
            for current_depth, current_count in sorted(guide_depth_counts.items()):
                forced = target_sid[:current_depth]
                (guided_values, guided_scores) = generate_guided(
                    model,
                    record,
                    forced,
                    current_count,
                    tier_features,
                    input_dim,
                    tokenizer,
                    trie,
                    max_completion,
                )
                for values, score in zip(guided_values, guided_scores, strict=True):
                    completion = normalize_completion(values, tokenizer.eos_token_id)
                    if completion in seen:
                        continue
                    sid = completion_to_sid.get(completion)
                    if sid is None:
                        continue
                    seen.add(completion)
                    guided.append(
                        Candidate(completion, sid, current_depth, None, float(score))
                    )
            guided = sorted(guided, key=lambda item: item.score, reverse=True)[:budget]
            guided_added = len(guided)
            if guided_added:
                retained = sorted(
                    raw,
                    key=lambda item: (
                        exact_prefix_depth(item.sid, target_sid),
                        item.score,
                    ),
                    reverse=True,
                )[: num_beams - guided_added]
                final = retained + guided
        if (
            len(final) != num_beams
            or len({item.completion for item in final}) != num_beams
        ):
            raise RuntimeError("final rollout group is not a full unique Beam group")
        rewards = [
            float(item.completion == target_completion)
            + exact_prefix_depth(item.sid, target_sid) / SEMANTIC_DEPTH
            for item in final
        ]
        guided_candidates = [item for item in final if item.forced]
        guided_forced_only = sum(
            (
                exact_prefix_depth(item.sid, target_sid) == item.forced
                and item.completion != target_completion
                for item in guided_candidates
            )
        )
        groups.append(final)
        diagnostic = {
            "raw_exact": exact_raw,
            "raw_best_prefix": max(raw_depths),
            "raw_mean_prefix": float(np.mean(raw_depths)),
            "guide_depth": guide_depth,
            "guide_depth_counts": guide_depth_counts,
            "guided_added": guided_added,
            "guided_forced_only": guided_forced_only,
            "reward_variance": float(np.var(rewards)),
            "effective": max(rewards) > min(rewards),
        }
        diagnostics.append(diagnostic)
    return (groups, diagnostics)


def pack_policy_sequences(records, groups, pad_id: int, device):
    sequences: list[list[int]] = []
    action_masks: list[list[int]] = []
    guided_rows: list[bool] = []
    for record, group in zip(records, groups, strict=True):
        prompt = list(map(int, record["prompt_ids"]))
        for candidate in group:
            completion = list(candidate.completion)
            sequences.append(prompt + completion)
            action_masks.append(
                [0] * len(prompt)
                + [0] * candidate.forced
                + [1] * (len(completion) - candidate.forced)
            )
            guided_rows.append(bool(candidate.forced))
    (ids, attention) = left_pad(sequences, pad_id, device)
    width = ids.shape[1]
    masks = torch.zeros((len(sequences), width), dtype=torch.float32, device=device)
    for row, values in enumerate(action_masks):
        masks[row, -len(values) :] = torch.tensor(
            values, dtype=torch.float32, device=device
        )
    return (
        ids,
        attention,
        masks,
        torch.tensor(guided_rows, dtype=torch.bool, device=device),
    )


def pack_gt_sequences(records, prefix_lengths: list[int] | None, pad_id: int, device):
    (sequences, masks) = ([], [])
    if prefix_lengths is not None and len(prefix_lengths) != len(records):
        raise ValueError("prefix anchor lengths do not match records")
    for index, record in enumerate(records):
        prompt = list(map(int, record["prompt_ids"]))
        target = list(map(int, record["target_ids"]))
        sequences.append(prompt + target)
        supervised = (
            len(target)
            if prefix_lengths is None
            else min(int(prefix_lengths[index]), len(target))
        )
        masks.append(
            [0] * len(prompt) + [1] * supervised + [0] * (len(target) - supervised)
        )
    (ids, attention) = left_pad(sequences, pad_id, device)
    width = ids.shape[1]
    target_mask = torch.zeros(
        (len(sequences), width), dtype=torch.float32, device=device
    )
    for row, values in enumerate(masks):
        target_mask[row, -len(values) :] = torch.tensor(
            values, dtype=torch.float32, device=device
        )
    return (ids, attention, target_mask)


def token_logits(model, ids, attention, tier_values, tier_mask, tail: int):
    logits = model(
        input_ids=ids,
        attention_mask=attention,
        tier_features=tier_values,
        tier_mask=tier_mask,
        use_cache=False,
        logits_to_keep=tail + 1,
    ).logits[:, :-1]
    return logits[:, -tail:]


def constrained_policy_terms(
    policy_logits: torch.Tensor,
    reference_logits: torch.Tensor,
    groups: list[list[Candidate]],
    trie: dict[tuple[int, ...], tuple[int, ...]],
    tail: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    candidates = [candidate for group in groups for candidate in group]
    if len(candidates) != policy_logits.shape[0]:
        raise RuntimeError("candidate/logit row count mismatch")
    max_branch = max((len(children) for children in trie.values()))
    shape = (len(candidates), tail, max_branch)
    device = policy_logits.device
    allowed_ids = torch.zeros(shape, dtype=torch.long, device=device)
    allowed_mask = torch.zeros(shape, dtype=torch.bool, device=device)
    chosen_ids = torch.zeros((len(candidates), tail), dtype=torch.long, device=device)
    state_mask = torch.zeros((len(candidates), tail), dtype=torch.bool, device=device)
    for row, candidate in enumerate(candidates):
        completion = candidate.completion
        start = tail - len(completion)
        if start < 0:
            raise RuntimeError("completion is longer than the configured tail")
        for position, token in enumerate(completion):
            output_position = start + position
            children = trie.get(completion[:position])
            if not children or token not in children:
                raise RuntimeError("candidate action is absent from its Trie state")
            count = len(children)
            allowed_ids[row, output_position, :count] = torch.tensor(
                children, dtype=torch.long, device=device
            )
            allowed_mask[row, output_position, :count] = True
            chosen_ids[row, output_position] = token
            state_mask[row, output_position] = True
    safe_allowed_mask = allowed_mask.clone()
    safe_allowed_mask[..., 0] |= ~state_mask
    policy_allowed = torch.gather(policy_logits, -1, allowed_ids).float()
    reference_allowed = torch.gather(reference_logits, -1, allowed_ids).float()
    policy_allowed = policy_allowed.masked_fill(~safe_allowed_mask, -torch.inf)
    reference_allowed = reference_allowed.masked_fill(~safe_allowed_mask, -torch.inf)
    policy_log_probs = policy_allowed - torch.logsumexp(
        policy_allowed, dim=-1, keepdim=True
    )
    reference_log_probs = reference_allowed - torch.logsumexp(
        reference_allowed, dim=-1, keepdim=True
    )
    policy_log_probs = policy_log_probs.masked_fill(~safe_allowed_mask, 0.0)
    reference_log_probs = reference_log_probs.masked_fill(~safe_allowed_mask, 0.0)
    chosen_matches = allowed_ids.eq(chosen_ids.unsqueeze(-1)) & allowed_mask
    if not torch.all(chosen_matches.sum(dim=-1)[state_mask] == 1):
        raise RuntimeError("chosen action is not unique in its Trie state")
    chosen_slots = chosen_matches.to(torch.int64).argmax(dim=-1, keepdim=True)
    chosen_policy = torch.gather(policy_log_probs, -1, chosen_slots).squeeze(-1)
    chosen_reference = torch.gather(reference_log_probs, -1, chosen_slots).squeeze(-1)
    policy_probs = torch.exp(policy_log_probs).masked_fill(~safe_allowed_mask, 0.0)
    exact_kl = (policy_probs * (policy_log_probs - reference_log_probs)).sum(dim=-1)
    exact_kl = exact_kl.clamp_min(0.0)
    zeros = torch.zeros_like(chosen_policy)
    return (
        torch.where(state_mask, chosen_policy, zeros),
        torch.where(state_mask, chosen_reference, zeros),
        torch.where(state_mask, exact_kl, zeros),
        state_mask,
    )


def candidate_sequence_scores(
    policy_logps: torch.Tensor, state_mask: torch.Tensor, group_size: int
) -> torch.Tensor:
    if policy_logps.shape != state_mask.shape:
        raise RuntimeError("policy log-probs and state mask disagree")
    if len(policy_logps) % group_size:
        raise RuntimeError("candidate rows do not form complete prompt groups")
    return (policy_logps.detach() * state_mask).sum(dim=1).view(-1, group_size)


def sibling_token_advantages(
    groups: list[list[Candidate]],
    rewards: torch.Tensor,
    tail: int,
    action_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    if rewards.shape != (len(groups), len(groups[0])):
        raise RuntimeError("reward matrix does not match sibling groups")
    advantages = torch.zeros_like(action_mask, dtype=torch.float32)
    sibling_mask = torch.zeros_like(action_mask, dtype=torch.bool)
    sibling_sets = 0
    sibling_nodes = 0
    for group_index, group in enumerate(groups):
        max_sid_depth = max((len(candidate.sid) for candidate in group))
        for depth in range(max_sid_depth):
            parents: dict[tuple[int, ...], list[int]] = {}
            for candidate_index, candidate in enumerate(group):
                if depth >= len(candidate.sid):
                    continue
                parents.setdefault(candidate.sid[:depth], []).append(candidate_index)
            for indices in parents.values():
                children: dict[int, list[int]] = {}
                for candidate_index in indices:
                    token = group[candidate_index].sid[depth]
                    children.setdefault(token, []).append(candidate_index)
                if len(children) < 2:
                    continue
                node_scores = {
                    token: rewards[group_index, child_indices].mean()
                    for (token, child_indices) in children.items()
                }
                values = torch.stack(list(node_scores.values()))
                centered = values - values.mean()
                scale = torch.sqrt(centered.square().mean())
                if float(scale) <= 1e-08:
                    continue
                normalized = {
                    token: (value - values.mean()) / scale.clamp_min(1e-06)
                    for (token, value) in node_scores.items()
                }
                sibling_sets += 1
                sibling_nodes += len(children)
                for token, child_indices in children.items():
                    for candidate_index in child_indices:
                        candidate = group[candidate_index]
                        output_position = tail - len(candidate.completion) + depth
                        row = group_index * len(group) + candidate_index
                        if output_position < 0 or output_position >= tail:
                            raise RuntimeError(
                                "sibling action lies outside completion tail"
                            )
                        if depth < candidate.forced or not bool(
                            action_mask[row, output_position]
                        ):
                            continue
                        advantages[row, output_position] = normalized[token]
                        sibling_mask[row, output_position] = True
    sibling_mask &= action_mask.bool()
    diagnostics = {
        "sibling_sets_per_group": sibling_sets / max(1, len(groups)),
        "sibling_nodes_per_group": sibling_nodes / max(1, len(groups)),
        "sibling_action_rate": float(sibling_mask.float().mean()),
    }
    return (advantages, sibling_mask, diagnostics)


def distributed_reduce_dict(
    values: dict[str, float],
    device,
    max_keys: set[str] | None = None,
    sum_keys: set[str] | None = None,
) -> dict[str, float]:
    max_keys = max_keys or set()
    sum_keys = sum_keys or set()
    if max_keys & sum_keys:
        raise ValueError("a distributed metric cannot be both max- and sum-reduced")
    mean_names = [key for key in values if key not in max_keys | sum_keys]
    maximum_names = [key for key in values if key in max_keys]
    sum_names = [key for key in values if key in sum_keys]
    result: dict[str, float] = {}
    if mean_names:
        tensor = torch.tensor(
            [values[key] for key in mean_names], dtype=torch.float64, device=device
        )
        if dist.is_initialized():
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
            tensor /= dist.get_world_size()
        result.update(zip(mean_names, map(float, tensor.cpu().tolist()), strict=True))
    if maximum_names:
        tensor = torch.tensor(
            [values[key] for key in maximum_names], dtype=torch.float64, device=device
        )
        if dist.is_initialized():
            dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
        result.update(
            zip(maximum_names, map(float, tensor.cpu().tolist()), strict=True)
        )
    if sum_names:
        tensor = torch.tensor(
            [values[key] for key in sum_names], dtype=torch.float64, device=device
        )
        if dist.is_initialized():
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        result.update(zip(sum_names, map(float, tensor.cpu().tolist()), strict=True))
    return result


def checkpoint_improvement_flags(
    current_score: float,
    best_score: float,
    best_meaningful_score: float,
    guard_passed: bool,
    meaningful_relative_gain: float,
) -> tuple[bool, bool]:
    numerical = guard_passed and current_score > best_score
    meaningful = guard_passed and current_score >= best_meaningful_score * (
        1.0 + meaningful_relative_gain
    )
    return (numerical, meaningful)


def kl_window_is_unhealthy(
    mean_kl: float,
    p99_kl: float,
    state_exceed_rate: float,
    max_mean_kl: float,
    max_p99_kl: float,
    max_state_exceed_rate: float,
) -> tuple[bool, str]:
    if not all(
        (math.isfinite(value) for value in (mean_kl, p99_kl, state_exceed_rate))
    ):
        return (True, "non_finite")
    if mean_kl > max_mean_kl:
        return (True, "mean")
    if p99_kl > max_p99_kl and state_exceed_rate > max_state_exceed_rate:
        return (True, "tail_distribution")
    return (False, "")


def save_model_checkpoint(accelerator, model, tokenizer, path: Path) -> None:
    accelerator.wait_for_everyone()
    unwrapped = accelerator.unwrap_model(model)
    unwrapped.save_pretrained(
        path,
        is_main_process=accelerator.is_main_process,
        save_function=accelerator.save,
        state_dict=accelerator.get_state_dict(model),
        safe_serialization=True,
    )
    if accelerator.is_main_process:
        tokenizer.save_pretrained(path)
    accelerator.wait_for_everyone()


def evaluate_cce(
    model,
    records,
    tier_features,
    input_dim: int,
    tokenizer,
    completion_to_sid,
    trie,
    max_completion: int,
    accelerator,
    batch_size: int,
    num_beams: int,
) -> dict[str, Any]:
    sampler = DistributedSampler(
        records,
        num_replicas=accelerator.num_processes,
        rank=accelerator.process_index,
        shuffle=False,
        drop_last=False,
    )
    if len(records) % accelerator.num_processes:
        raise ValueError("validation rows must divide evenly across processes")
    loader = DataLoader(
        records,
        batch_size=batch_size,
        sampler=sampler,
        collate_fn=lambda values: values,
        num_workers=0,
    )
    cutoffs = (1, 3, 5, 10, 20, 50)
    if num_beams < max(cutoffs):
        raise ValueError("validation requires at least Beam-50")
    totals = torch.zeros(
        1 + 2 * len(cutoffs) + 2, dtype=torch.float64, device=accelerator.device
    )
    unwrapped = accelerator.unwrap_model(model)
    unwrapped.eval()
    cached = unwrapped.config.use_cache
    unwrapped.config.use_cache = True
    with torch.inference_mode():
        for batch in loader:
            (generated, _) = generate_raw(
                unwrapped,
                batch,
                tier_features,
                input_dim,
                tokenizer,
                trie,
                max_completion,
                num_beams,
            )
            for group_index, record in enumerate(batch):
                target = tuple(map(int, record["target_ids"]))
                candidates = [
                    normalize_completion(
                        generated[group_index * num_beams + offset],
                        tokenizer.eos_token_id,
                    )
                    for offset in range(num_beams)
                ]
                totals[0] += 1
                invalid = sum(
                    (candidate not in completion_to_sid for candidate in candidates)
                )
                duplicates = len(candidates) - len(set(candidates))
                totals[-2] += invalid
                totals[-1] += duplicates
                rank = candidates.index(target) if target in candidates else None
                for metric_index, cutoff in enumerate(cutoffs):
                    if rank is not None and rank < cutoff:
                        totals[1 + metric_index] += 1
                        totals[1 + len(cutoffs) + metric_index] += 1.0 / math.log2(
                            rank + 2.0
                        )
    unwrapped.config.use_cache = cached
    if dist.is_initialized():
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
    samples = int(totals[0].item())
    result = {
        "schema_version": 2,
        "samples": samples,
        "num_beams": num_beams,
        "invalid_candidates": int(totals[-2].item()),
        "lists_with_duplicates": int(totals[-1].item()),
        "primary_metric_unit": "item",
        "method": "CIKM-2026 Collision-Corrected Evaluation (CCE)",
        "ItemHR": {
            str(cutoff): float(totals[1 + index].item() / samples)
            for (index, cutoff) in enumerate(cutoffs)
        },
        "ItemNDCG": {
            str(cutoff): float(totals[1 + len(cutoffs) + index].item() / samples)
            for (index, cutoff) in enumerate(cutoffs)
        },
    }
    if result["invalid_candidates"] or result["lists_with_duplicates"]:
        raise RuntimeError(f"validation candidate audit failed: {result}")
    model.train()
    return result


def validation_score(metrics: dict[str, Any], baseline: dict[str, Any]) -> float:
    return 0.5 * (
        float(metrics["ItemNDCG"]["10"]) / float(baseline["ItemNDCG"]["10"])
        + float(metrics["ItemNDCG"]["50"]) / float(baseline["ItemNDCG"]["50"])
    )


def cosine_with_floor_schedule(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
    minimum_ratio: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    if not 0.0 <= minimum_ratio <= 1.0:
        raise ValueError("minimum LR ratio must be between zero and one")

    def multiplier(step: int) -> float:
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = min(
            1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        )
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return minimum_ratio + (1.0 - minimum_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--reference-checkpoint", default="")
    parser.add_argument("--records", action="append", required=True)
    parser.add_argument("--validation-records", default="")
    parser.add_argument("--sid-index", required=True)
    parser.add_argument("--tier-features", required=True)
    parser.add_argument("--validation-tier-features", default="")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--groups-per-gpu", type=int, default=2)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--num-beams", type=int, default=16)
    parser.add_argument("--guided-max", type=int, default=9)
    parser.add_argument("--raw-floor", type=int, default=7)
    parser.add_argument("--learning-rate", type=float, default=5e-06)
    parser.add_argument("--minimum-lr-ratio", type=float, default=0.2)
    parser.add_argument("--beta", type=float, default=0.001)
    parser.add_argument("--nll-weight", type=float, default=0.005)
    parser.add_argument("--rank-weight", type=float, default=0.3)
    parser.add_argument("--sibling-mix", type=float, default=0.5)
    parser.add_argument("--max-kl-mean", type=float, default=0.2)
    parser.add_argument(
        "--max-kl-state",
        type=float,
        default=5.0,
        help="Per-state KL level used to measure tail exceedance; a lone maximum never stops training",
    )
    parser.add_argument("--max-kl-p99", type=float, default=1.0)
    parser.add_argument("--max-kl-state-rate", type=float, default=0.001)
    parser.add_argument("--kl-guard-patience", type=int, default=3)
    parser.add_argument("--warmup-ratio", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-groups", type=int, default=-1)
    parser.add_argument("--validations-per-epoch", type=int, default=6)
    parser.add_argument("--burnin-validation-step", type=int, default=-1)
    parser.add_argument("--validation-batch-size", type=int, default=6)
    parser.add_argument("--validation-beams", type=int, default=50)
    parser.add_argument("--early-stop-patience", type=int, default=3)
    parser.add_argument("--meaningful-relative-gain", type=float, default=0.001)
    parser.add_argument("--hr-regression-guard", type=float, default=0.02)
    parser.add_argument("--material-hr-regression", type=float, default=0.05)
    parser.add_argument("--max-walltime-hours", type=float, default=22.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--attention-backend", default="sdpa")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    args = parser.parse_args()
    if args.num_beams != args.guided_max + args.raw_floor:
        raise ValueError("num_beams must equal guided_max + raw_floor")
    if (
        args.epochs < 1
        or args.validations_per_epoch < 1
        or args.early_stop_patience < 1
    ):
        raise ValueError(
            "epochs, validation frequency and early-stop patience must be positive"
        )
    if (
        args.max_kl_mean <= 0
        or args.max_kl_state <= 0
        or args.max_kl_p99 <= 0
        or (not 0 < args.max_kl_state_rate < 1)
        or (args.kl_guard_patience < 1)
    ):
        raise ValueError("KL guard thresholds and patience must be positive")
    if args.meaningful_relative_gain < 0:
        raise ValueError("meaningful relative gain must be non-negative")
    if not 0.0 <= args.sibling_mix <= 1.0:
        raise ValueError("sibling mix must lie in [0, 1]")
    if bool(args.validation_records) != bool(args.validation_tier_features):
        raise ValueError(
            "validation records and validation tier features must be provided together"
        )
    accelerator = Accelerator(gradient_accumulation_steps=args.gradient_accumulation)
    rank = accelerator.process_index
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    record_parts = [load_from_disk(path) for path in args.records]
    records = (
        record_parts[0]
        if len(record_parts) == 1
        else concatenate_datasets(record_parts)
    )
    if args.max_groups > 0:
        limit = min(args.max_groups, len(records))
        records = records.select(range(limit))
    global_groups_per_update = (
        args.groups_per_gpu * accelerator.num_processes * args.gradient_accumulation
    )
    if len(records) % global_groups_per_update:
        raise ValueError(
            f"{len(records)} records do not align to {global_groups_per_update} groups/update"
        )
    prompt_keys = list(zip(map(str, records["task"]), map(str, records["identity"])))
    if len(prompt_keys) != len(set(prompt_keys)):
        raise RuntimeError("RL prompt pool contains duplicate (task, identity) keys")
    validation_records = (
        load_from_disk(args.validation_records) if args.validation_records else None
    )
    (completion_to_sid, trie, completion_lengths) = build_catalog(
        args.sid_index, tokenizer
    )
    max_completion = max(completion_lengths)
    tier_features = np.load(args.tier_features, mmap_mode="r")
    validation_tier_features = (
        np.load(args.validation_tier_features, mmap_mode="r")
        if args.validation_tier_features
        else None
    )
    model = SidTierQwen2ForCausalLM.from_pretrained(
        args.checkpoint,
        torch_dtype=torch.bfloat16,
        attn_implementation=args.attention_backend,
    )
    reference_checkpoint = args.reference_checkpoint or args.checkpoint
    reference = SidTierQwen2ForCausalLM.from_pretrained(
        reference_checkpoint,
        torch_dtype=torch.bfloat16,
        attn_implementation=args.attention_backend,
    )
    reference.requires_grad_(False).eval()
    for current_model in (model, reference):
        current_model.sid_tier_projector.dropout.p = 0.0
        current_model.generation_config.do_sample = False
        current_model.generation_config.temperature = None
        current_model.generation_config.top_p = None
        current_model.generation_config.top_k = None
        current_model.generation_config.repetition_penalty = 1.0
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        model.config.use_cache = False
    input_dim = int(model.config.sid_tier_input_dim)
    if tier_features.shape[1] != input_dim:
        raise RuntimeError("training Tier feature width disagrees with HierOneRec")
    if (
        validation_tier_features is not None
        and validation_tier_features.shape[1] != input_dim
    ):
        raise RuntimeError("validation Tier feature width disagrees with HierOneRec")
    sampler = DistributedSampler(
        records,
        num_replicas=accelerator.num_processes,
        rank=rank,
        shuffle=True,
        seed=args.seed,
        drop_last=False,
    )
    loader = DataLoader(
        records,
        batch_size=args.groups_per_gpu,
        sampler=sampler,
        collate_fn=lambda values: values,
        num_workers=0,
        pin_memory=False,
    )
    updates_per_epoch = len(loader) // args.gradient_accumulation
    if updates_per_epoch * args.gradient_accumulation != len(loader):
        raise RuntimeError("epoch ends inside a gradient-accumulation window")
    total_updates = updates_per_epoch * args.epochs
    validation_steps = {
        epoch * updates_per_epoch
        + round(part * updates_per_epoch / args.validations_per_epoch)
        for epoch in range(args.epochs)
        for part in range(1, args.validations_per_epoch + 1)
    }
    regular_validation_steps = set(validation_steps)
    if 0 < args.burnin_validation_step < total_updates:
        validation_steps.add(args.burnin_validation_step)
    parameter_groups = [{"params": model.parameters(), "lr": args.learning_rate}]
    optimizer = torch.optim.AdamW(parameter_groups, betas=(0.9, 0.95), weight_decay=0.0)
    scheduler = cosine_with_floor_schedule(
        optimizer,
        warmup_steps=max(1, int(total_updates * args.warmup_ratio)),
        total_steps=total_updates,
        minimum_ratio=args.minimum_lr_ratio,
    )
    (model, optimizer) = accelerator.prepare(model, optimizer)
    reference.to(accelerator.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "train_metrics.jsonl"
    validation_dir = args.output_dir / "validation"
    if accelerator.is_main_process:
        validation_dir.mkdir(parents=True, exist_ok=True)
        contract = {
            "algorithm": "HierOneRec",
            "records": len(records),
            "unique_prompt_keys": len(set(prompt_keys)),
            "record_sources": args.records,
            "world_size": accelerator.num_processes,
            "groups_per_gpu": args.groups_per_gpu,
            "gradient_accumulation": args.gradient_accumulation,
            "global_groups_per_update": global_groups_per_update,
            "updates_per_epoch": updates_per_epoch,
            "maximum_epochs": args.epochs,
            "maximum_updates": total_updates,
            "validations_per_epoch": args.validations_per_epoch,
            "validation_steps": sorted(validation_steps),
            "burnin_validation_step": args.burnin_validation_step,
            "validation_fraction_of_epoch": 1.0 / args.validations_per_epoch,
            "early_stop_patience": args.early_stop_patience,
            "max_walltime_hours": args.max_walltime_hours,
            "completion_lengths": completion_lengths,
            "num_beams": args.num_beams,
            "guided_max": args.guided_max,
            "raw_floor": args.raw_floor,
            "policy_start": args.checkpoint,
            "fixed_reference": reference_checkpoint,
            "learning_rate": args.learning_rate,
            "minimum_learning_rate": args.learning_rate * args.minimum_lr_ratio,
            "scheduler": "cosine_with_floor",
            "warmup_ratio": args.warmup_ratio,
            "beta": args.beta,
            "sft_anchor_weight": args.nll_weight,
            "rank_weight": args.rank_weight,
            "semantic_prefix_weight": 1.0,
            "sibling_mix": args.sibling_mix,
            "probability_space": "FP32 categorical distribution over legal Trie children",
            "kl_estimator": "exact forward KL(policy_trie || fixed_reference_trie)",
            "max_kl_mean": args.max_kl_mean,
            "kl_tail_state_threshold": args.max_kl_state,
            "max_kl_p99": args.max_kl_p99,
            "max_kl_state_rate": args.max_kl_state_rate,
            "kl_guard_patience": args.kl_guard_patience,
            "kl_guard_rule": "mean > max_kl_mean OR (p99 > max_kl_p99 AND rate(KL > kl_tail_state_threshold) > max_kl_state_rate); raw max is warning-only",
            "meaningful_relative_gain": args.meaningful_relative_gain,
            "checkpoint_selection": "save every guard-passing numerical best",
            "material_hr_regression_rule": "more than threshold at two consecutive validations",
            "nll_scope": "full collision-correct physical target sequence on every prompt",
            "prompt_reuse": "reshuffle each epoch and regenerate current-policy rollouts",
            "generation": {
                "do_sample": False,
                "length_penalty": 0.0,
                "use_model_defaults": False,
                "catalog_constrained": True,
            },
        }
        (args.output_dir / "run_contract.json").write_text(
            json.dumps(contract, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(contract, indent=2), flush=True)
    started = time.time()
    best_checkpoint = args.checkpoint
    best_score = 1.0
    best_meaningful_score = 1.0
    no_improvement = 0
    material_regression_count = 0
    validation_history: list[dict[str, Any]] = []
    last_validation_finished = started
    longest_interval = 0.0

    def validate_and_decide(
        step: int, epoch_number: int, count_patience: bool = True
    ) -> tuple[bool, str]:
        nonlocal best_checkpoint, best_score, best_meaningful_score, no_improvement
        nonlocal material_regression_count
        nonlocal last_validation_finished, longest_interval
        assert validation_records is not None and validation_tier_features is not None
        metrics = evaluate_cce(
            model,
            validation_records,
            validation_tier_features,
            input_dim,
            tokenizer,
            completion_to_sid,
            trie,
            max_completion,
            accelerator,
            args.validation_batch_size,
            args.validation_beams,
        )
        metrics_path = validation_dir / f"step-{step:06d}.json"
        if accelerator.is_main_process:
            metrics_path.write_text(
                json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
            )
        baseline = (
            json.loads(
                (validation_dir / "step-000000.json").read_text(encoding="utf-8")
            )
            if accelerator.is_main_process
            else None
        )
        objects = [baseline]
        if dist.is_initialized():
            dist.broadcast_object_list(objects, src=0)
        baseline = objects[0]
        current_score = validation_score(metrics, baseline)
        h10_ratio = metrics["ItemHR"]["10"] / baseline["ItemHR"]["10"]
        h50_ratio = metrics["ItemHR"]["50"] / baseline["ItemHR"]["50"]
        guard_passed = (
            h10_ratio >= 1.0 - args.hr_regression_guard
            and h50_ratio >= 1.0 - args.hr_regression_guard
        )
        (numerical_improvement, meaningful_improvement) = checkpoint_improvement_flags(
            current_score,
            best_score,
            best_meaningful_score,
            guard_passed,
            args.meaningful_relative_gain,
        )
        if numerical_improvement:
            checkpoint_dir = args.output_dir / f"checkpoint-{step}"
            save_model_checkpoint(accelerator, model, tokenizer, checkpoint_dir)
            best_checkpoint = str(checkpoint_dir)
            best_score = current_score
        if meaningful_improvement:
            best_meaningful_score = current_score
            no_improvement = 0
        elif count_patience:
            no_improvement += 1
        material_regression = (
            h10_ratio < 1.0 - args.material_hr_regression
            or h50_ratio < 1.0 - args.material_hr_regression
        )
        material_regression_count = (
            material_regression_count + 1 if material_regression else 0
        )
        now = time.time()
        interval = now - last_validation_finished
        longest_interval = max(longest_interval, interval)
        elapsed = now - started
        walltime_stop = elapsed >= args.max_walltime_hours * 3600
        stop_reason = ""
        if material_regression_count >= 2:
            stop_reason = "material_hr_regression"
        elif no_improvement >= args.early_stop_patience:
            stop_reason = "validation_patience"
        elif walltime_stop:
            stop_reason = "walltime_limit"
        row = {
            "step": step,
            "epoch_fraction": step / updates_per_epoch,
            "completed_epochs": epoch_number,
            "metrics": str(metrics_path),
            "score": current_score,
            "best_score": best_score,
            "best_meaningful_score": best_meaningful_score,
            "numerical_improvement": numerical_improvement,
            "meaningful_improvement": meaningful_improvement,
            "hr10_ratio_to_sft": h10_ratio,
            "hr50_ratio_to_sft": h50_ratio,
            "hr_guard_passed": guard_passed,
            "material_hr_regression": material_regression,
            "consecutive_material_hr_regression": material_regression_count,
            "consecutive_no_improvement": no_improvement,
            "counts_toward_patience": count_patience,
            "elapsed_seconds": elapsed,
            "projected_next_validation_seconds": elapsed + longest_interval,
            "decision": "stop" if stop_reason else "continue",
            "stop_reason": stop_reason,
        }
        validation_history.append(row)
        if accelerator.is_main_process:
            state = {
                "baseline_checkpoint": args.checkpoint,
                "baseline_metrics": str(validation_dir / "step-000000.json"),
                "best_checkpoint": best_checkpoint,
                "best_score": best_score,
                "best_meaningful_score": best_meaningful_score,
                "history": validation_history,
                "test_read": False,
            }
            (args.output_dir / "early_stop_state.json").write_text(
                json.dumps(state, indent=2) + "\n", encoding="utf-8"
            )
            (args.output_dir / "best_checkpoint.txt").write_text(
                best_checkpoint + "\n", encoding="utf-8"
            )
            print(json.dumps({"validation": row}), flush=True)
        last_validation_finished = time.time()
        accelerator.wait_for_everyone()
        return (bool(stop_reason), stop_reason)

    if validation_records is not None:
        baseline_metrics = evaluate_cce(
            model,
            validation_records,
            validation_tier_features,
            input_dim,
            tokenizer,
            completion_to_sid,
            trie,
            max_completion,
            accelerator,
            args.validation_batch_size,
            args.validation_beams,
        )
        if accelerator.is_main_process:
            (validation_dir / "step-000000.json").write_text(
                json.dumps(baseline_metrics, indent=2) + "\n", encoding="utf-8"
            )
        accelerator.wait_for_everyone()
        last_validation_finished = time.time()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    update_step = 0
    seen_groups = 0
    rolling: list[dict[str, float]] = []
    kl_guard_bad_windows = 0
    stop_training = False
    stop_reason = "maximum_epochs"
    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        for records_batch in loader:
            unwrapped = accelerator.unwrap_model(model)
            unwrapped.eval()
            generation_cache = unwrapped.config.use_cache
            unwrapped.config.use_cache = True
            with torch.inference_mode():
                (groups, rollout_info) = rollout_groups(
                    unwrapped,
                    records_batch,
                    tier_features,
                    input_dim,
                    tokenizer,
                    completion_to_sid,
                    trie,
                    max_completion,
                    args.num_beams,
                    args.guided_max,
                    args.raw_floor,
                    seed=args.seed + epoch * len(loader) + update_step,
                )
            unwrapped.config.use_cache = generation_cache
            model.train()
            (candidate_ids, candidate_attention, action_mask_full, guided_rows) = (
                pack_policy_sequences(
                    records_batch, groups, tokenizer.pad_token_id, accelerator.device
                )
            )
            prefix_lengths = None
            (gt_ids, gt_attention, gt_mask_full) = pack_gt_sequences(
                records_batch,
                prefix_lengths,
                tokenizer.pad_token_id,
                accelerator.device,
            )
            (candidate_tier, candidate_tier_mask) = expanded_tier_batch(
                records_batch,
                args.num_beams,
                tier_features,
                input_dim,
                accelerator.device,
            )
            (gt_tier, gt_tier_mask) = tier_batch(
                records_batch, tier_features, input_dim, accelerator.device
            )
            tail = max_completion
            action_mask = action_mask_full[:, -tail:]
            gt_mask = gt_mask_full[:, -tail:]
            accumulation_models = (model,)
            with accelerator.accumulate(*accumulation_models):
                common_width = max(candidate_ids.shape[1], gt_ids.shape[1])
                candidate_ids = extend_left(
                    candidate_ids, common_width, tokenizer.pad_token_id
                )
                gt_ids = extend_left(gt_ids, common_width, tokenizer.pad_token_id)
                candidate_attention = extend_left(candidate_attention, common_width, 0)
                gt_attention = extend_left(gt_attention, common_width, 0)
                all_ids = torch.cat([candidate_ids, gt_ids], dim=0)
                all_attention = torch.cat([candidate_attention, gt_attention], dim=0)
                all_tier = torch.cat([candidate_tier, gt_tier], dim=0)
                all_tier_mask = torch.cat([candidate_tier_mask, gt_tier_mask], dim=0)
                all_logits = token_logits(
                    model, all_ids, all_attention, all_tier, all_tier_mask, tail
                )
                policy_logits = all_logits[: len(candidate_ids)]
                gt_logits = all_logits[len(candidate_ids) :]
                gt_targets = gt_ids[:, -tail:]
                gt_logps = selective_log_softmax(gt_logits.float(), gt_targets)
                with torch.no_grad():
                    reference_logits = token_logits(
                        reference,
                        candidate_ids,
                        candidate_attention,
                        candidate_tier,
                        candidate_tier_mask,
                        tail,
                    )
                (policy_logps, reference_logps, per_token_kl, state_mask) = (
                    constrained_policy_terms(
                        policy_logits, reference_logits, groups, trie, tail
                    )
                )
                if torch.any(action_mask.bool() & ~state_mask):
                    raise RuntimeError("an optimized action has no Trie state")
                sequence_scores = candidate_sequence_scores(
                    policy_logps, state_mask, args.num_beams
                )
                (rewards, reward_diagnostics) = daso_rewards(
                    groups, records_batch, sequence_scores, rank_weight=args.rank_weight
                )
                centered = rewards - rewards.mean(dim=1, keepdim=True)
                group_std = torch.sqrt(centered.square().mean(dim=1, keepdim=True))
                effective_rows = (group_std.squeeze(1) > 1e-08).float()
                advantages = torch.where(
                    group_std > 1e-08,
                    centered / group_std.clamp_min(1e-06),
                    torch.zeros_like(centered),
                ).flatten()
                log_ratio = reference_logps - policy_logps
                denominator = action_mask.sum().clamp_min(1.0)
                behavior_logps = policy_logps.detach()
                policy_ratio = torch.exp(policy_logps - behavior_logps)
                global_pg_loss = (
                    -(policy_ratio * advantages[:, None] * action_mask).sum()
                    / denominator
                )
                sibling_pg_loss = torch.zeros((), device=accelerator.device)
                sibling_diagnostics = {
                    "sibling_sets_per_group": 0.0,
                    "sibling_nodes_per_group": 0.0,
                    "sibling_action_rate": 0.0,
                }
                (sibling_advantages, sibling_mask, sibling_diagnostics) = (
                    sibling_token_advantages(groups, rewards, tail, action_mask)
                )
                if torch.any(sibling_mask):
                    sibling_pg_loss = -(
                        policy_ratio * sibling_advantages * sibling_mask
                    ).sum() / sibling_mask.sum().clamp_min(1.0)
                    pg_loss = (
                        1.0 - args.sibling_mix
                    ) * global_pg_loss + args.sibling_mix * sibling_pg_loss
                else:
                    pg_loss = global_pg_loss
                kl_loss = (per_token_kl * action_mask).sum() / denominator
                nll_loss = -(gt_logps * gt_mask).sum(dim=1).mean()
                torch.zeros((), device=accelerator.device)
                loss = pg_loss + args.beta * kl_loss + args.nll_weight * nll_loss
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"non-finite TreeRL loss: pg={pg_loss}, kl={kl_loss}, nll={nll_loss}"
                    )
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    grad_norm = accelerator.clip_grad_norm_(
                        model.parameters(), args.max_grad_norm
                    )
                    torch.zeros((), device=accelerator.device)
                else:
                    grad_norm = torch.tensor(float("nan"), device=accelerator.device)
                    torch.tensor(float("nan"), device=accelerator.device)
                optimizer.step()
                if accelerator.sync_gradients:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            seen_groups += len(records_batch) * accelerator.num_processes
            active = action_mask.bool()
            raw_active = active & ~guided_rows[:, None]
            guided_active = active & guided_rows[:, None]

            def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> float:
                if not torch.any(mask):
                    return 0.0
                return float(values[mask].detach().mean())

            def masked_max(values: torch.Tensor, mask: torch.Tensor) -> float:
                if not torch.any(mask):
                    return 0.0
                return float(values[mask].detach().max())

            active_kl = per_token_kl[active].detach()
            active_abs_log_ratio = log_ratio[active].detach().abs()
            guided_count = sum((int(info["guided_added"]) for info in rollout_info))
            forced_only_count = sum(
                (int(info["guided_forced_only"]) for info in rollout_info)
            )
            metrics = {
                "loss": float(loss.detach()),
                "pg": float(pg_loss.detach()),
                "pg_global": float(global_pg_loss.detach()),
                "pg_sibling": float(sibling_pg_loss.detach()),
                "kl": float(kl_loss.detach()),
                "nll": float(nll_loss.detach()),
                "prefix_anchor_tokens": float(gt_mask.sum()),
                "reward_mean": float(rewards.mean()),
                "effective_rate": float(effective_rows.mean()),
                "raw_exact_rate": float(
                    np.mean([info["raw_exact"] for info in rollout_info])
                ),
                "raw_best_prefix": float(
                    np.mean([info["raw_best_prefix"] for info in rollout_info])
                ),
                "guided_added": float(
                    np.mean([info["guided_added"] for info in rollout_info])
                ),
                "guided_forced_only_rate": forced_only_count / max(1, guided_count),
                **reward_diagnostics,
                **sibling_diagnostics,
                "raw_kl": masked_mean(per_token_kl, raw_active),
                "guided_kl": masked_mean(per_token_kl, guided_active),
                "raw_kl_max": masked_max(per_token_kl, raw_active),
                "guided_kl_max": masked_max(per_token_kl, guided_active),
                "kl_p50": float(torch.quantile(active_kl, 0.5)),
                "kl_p95": float(torch.quantile(active_kl, 0.95)),
                "kl_p99": float(torch.quantile(active_kl, 0.99)),
                "kl_max": float(active_kl.max()),
                "abs_log_ratio_p99": float(torch.quantile(active_abs_log_ratio, 0.99)),
                "abs_log_ratio_max": float(active_abs_log_ratio.max()),
                "kl_state_count": float(active_kl.numel()),
                "kl_state_exceed_count": float((active_kl > args.max_kl_state).sum()),
            }
            rolling.append(metrics)
            if accelerator.sync_gradients:
                update_step += 1
                if update_step % args.log_every == 0 or update_step == 1:
                    maximum_keys = {
                        "kl_max",
                        "raw_kl_max",
                        "guided_kl_max",
                        "abs_log_ratio_max",
                        "grad_norm_preclip",
                    }
                    sum_keys = {"kl_state_count", "kl_state_exceed_count"}
                    averaged = {
                        key: float(
                            max((row[key] for row in rolling))
                            if key in maximum_keys
                            else sum((row[key] for row in rolling))
                            if key in sum_keys
                            else np.mean([row[key] for row in rolling])
                        )
                        for key in rolling[0]
                    }
                    rolling.clear()
                    averaged.update(
                        {
                            "epoch_fraction": update_step / updates_per_epoch,
                            "lr": scheduler.get_last_lr()[0],
                            "grad_norm_preclip": float(grad_norm.detach()),
                            "elapsed_seconds": time.time() - started,
                        }
                    )
                    averaged = distributed_reduce_dict(
                        averaged, accelerator.device, maximum_keys, sum_keys
                    )
                    averaged["kl_state_exceed_rate"] = averaged[
                        "kl_state_exceed_count"
                    ] / max(1.0, averaged["kl_state_count"])
                    averaged["kl_max_warning"] = averaged["kl_max"] > args.max_kl_state
                    (unhealthy_kl, kl_guard_reason) = kl_window_is_unhealthy(
                        averaged["kl"],
                        averaged["kl_p99"],
                        averaged["kl_state_exceed_rate"],
                        args.max_kl_mean,
                        args.max_kl_p99,
                        args.max_kl_state_rate,
                    )
                    kl_guard_bad_windows = (
                        kl_guard_bad_windows + 1 if unhealthy_kl else 0
                    )
                    averaged["step"] = update_step
                    averaged["seen_groups"] = seen_groups
                    averaged["kl_guard_bad_windows"] = kl_guard_bad_windows
                    averaged["kl_guard_reason"] = kl_guard_reason
                    averaged["kl_guard_triggered"] = (
                        kl_guard_bad_windows >= args.kl_guard_patience
                    )
                    if accelerator.is_main_process:
                        with log_path.open("a", encoding="utf-8") as handle:
                            handle.write(json.dumps(averaged) + "\n")
                        print(json.dumps(averaged), flush=True)
                    if averaged["kl_guard_triggered"]:
                        stop_training = True
                        stop_reason = "kl_guard"
                if (
                    not stop_training
                    and validation_records is not None
                    and (update_step in validation_steps)
                ):
                    (stop_training, stop_reason) = validate_and_decide(
                        update_step,
                        epoch + 1,
                        count_patience=update_step in regular_validation_steps,
                    )
            if stop_training:
                break
        if stop_training:
            break
    if stop_reason == "kl_guard":
        if accelerator.is_main_process:
            guard_stop = {
                "updates": update_step,
                "seen_groups": seen_groups,
                "stop_reason": stop_reason,
                "max_kl_mean": args.max_kl_mean,
                "kl_tail_state_threshold": args.max_kl_state,
                "max_kl_p99": args.max_kl_p99,
                "max_kl_state_rate": args.max_kl_state_rate,
                "kl_guard_patience": args.kl_guard_patience,
                "best_checkpoint": best_checkpoint,
            }
            (args.output_dir / "_TRAINING_GUARD_STOPPED").write_text(
                json.dumps(guard_stop, indent=2) + "\n", encoding="utf-8"
            )
        accelerator.wait_for_everyone()
    if not stop_training:
        stop_reason = "maximum_epochs"
    final_dir = args.output_dir / "final_checkpoint"
    save_model_checkpoint(accelerator, model, tokenizer, final_dir)
    if accelerator.is_main_process:
        summary = {
            "updates": update_step,
            "seen_groups": seen_groups,
            "elapsed_seconds": time.time() - started,
            "stop_reason": stop_reason,
            "best_checkpoint": best_checkpoint,
            "best_score": best_score,
            "best_meaningful_score": best_meaningful_score,
            "test_read": False,
        }
        (args.output_dir / "best_checkpoint.txt").write_text(
            best_checkpoint + "\n", encoding="utf-8"
        )
        (args.output_dir / "_TRAINING_COMPLETE").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps({"training_complete": summary}), flush=True)
    accelerator.wait_for_everyone()
    if dist.is_initialized():
        dist.destroy_process_group()
