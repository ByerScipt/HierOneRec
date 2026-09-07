from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import torch
from torch import nn
from transformers.cache_utils import Cache
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM
from transformers.utils.generic import TransformersKwargs


def load_gap_definition(path: str) -> tuple[list[str], list[float], int]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    tokens = [str(token) for token in payload["tokens"]]
    boundaries = [float(value) for value in payload["real_gap_boundaries_seconds"]]
    pad_gap_id = int(payload["pad_gap_id"])
    if len(tokens) != len(boundaries) + 2:
        raise ValueError("gap vocabulary must contain one start token and G real bins")
    if len(tokens) != len(set(tokens)):
        raise ValueError("gap vocabulary contains duplicate tokens")
    if int(payload.get("start_token_id", -1)) != 0:
        raise ValueError("gap start token must occupy sidecar ID 0")
    if any((right <= left for (left, right) in zip(boundaries, boundaries[1:]))):
        raise ValueError("gap boundaries must be strictly increasing")
    if not 0 <= pad_gap_id <= np.iinfo(np.uint8).max:
        raise ValueError("gap padding ID does not fit uint8")
    return (tokens, boundaries, pad_gap_id)


def load_gap_sidecars(
    token_ids_path: str, history_lengths_path: str, tokens: list[str], pad_gap_id: int
) -> tuple[np.ndarray, np.ndarray]:
    token_ids = np.load(token_ids_path, mmap_mode="r")
    lengths = np.load(history_lengths_path, mmap_mode="r")
    if token_ids.ndim != 2 or lengths.ndim != 1 or len(token_ids) != len(lengths):
        raise ValueError(
            f"invalid gap sidecar shapes: token_ids={token_ids.shape}, lengths={lengths.shape}"
        )
    if np.any(lengths < 1) or np.any(lengths > token_ids.shape[1]):
        raise ValueError("gap sidecar contains an invalid history length")
    valid = np.arange(token_ids.shape[1])[None, :] < lengths[:, None]
    if np.any(token_ids[valid] >= len(tokens)):
        raise ValueError("gap sidecar contains an unknown token ID")
    if np.any(token_ids[~valid] != pad_gap_id):
        raise ValueError("gap sidecar padding cells disagree with the token definition")
    if np.any(token_ids[:, 0] != 0):
        raise ValueError("every gap sidecar row must begin with the start token")
    return (token_ids, lengths)


def parse_sid_list(value: Any) -> list[str]:
    if isinstance(value, str):
        parsed = ast.literal_eval(value)
    else:
        parsed = value
    if not isinstance(parsed, (list, tuple)):
        raise TypeError(f"history_item_sid is not a sequence: {type(parsed)!r}")
    return [str(item) for item in parsed]


def interleave_gap_tokens(
    history_sid_value: Any,
    sidecar_row: int,
    gap_token_ids: np.ndarray,
    gap_history_lengths: np.ndarray,
    gap_tokens: list[str],
) -> tuple[str, list[str]]:
    if sidecar_row < 0 or sidecar_row >= len(gap_history_lengths):
        raise IndexError(f"gap sidecar row {sidecar_row} is out of range")
    sids = parse_sid_list(history_sid_value)
    history_length = int(gap_history_lengths[sidecar_row])
    if len(sids) != history_length:
        raise ValueError(
            f"history/gap length mismatch at row {sidecar_row}: {len(sids)} != {history_length}"
        )
    ids = np.asarray(gap_token_ids[sidecar_row, :history_length], dtype=np.int64)
    rendered = ", ".join(
        (
            f"{gap_tokens[int(gap_id)]}{sid}"
            for (gap_id, sid) in zip(ids, sids, strict=True)
        )
    )
    return (rendered, sids)


def load_feedback_definition(
    path: str,
) -> tuple[list[str], list[float], list[str], list[int], int]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    feedback_tokens = [str(token) for token in payload["feedback_tokens"]]
    feedback_boundaries = [float(value) for value in payload["feedback_boundaries"]]
    skip_tokens = [str(token) for token in payload["skip_tokens"]]
    skip_boundaries = [int(value) for value in payload["skip_boundaries"]]
    pad_id = int(payload["pad_id"])
    if len(feedback_tokens) != len(feedback_boundaries) + 1:
        raise ValueError("feedback vocabulary and boundaries disagree")
    if len(skip_tokens) != len(skip_boundaries) + 2:
        raise ValueError("skip vocabulary must contain start plus all real bins")
    if int(payload.get("skip_start_id", -1)) != 0:
        raise ValueError("skip start token must occupy sidecar ID 0")
    all_tokens = feedback_tokens + skip_tokens
    if len(all_tokens) != len(set(all_tokens)):
        raise ValueError("feedback/skip vocabulary contains duplicate tokens")
    if any(
        (
            right <= left
            for (left, right) in zip(feedback_boundaries, feedback_boundaries[1:])
        )
    ):
        raise ValueError("feedback boundaries must be strictly increasing")
    if any(
        (right <= left for (left, right) in zip(skip_boundaries, skip_boundaries[1:]))
    ):
        raise ValueError("skip boundaries must be strictly increasing")
    if not 0 <= pad_id <= np.iinfo(np.uint8).max:
        raise ValueError("feedback padding ID does not fit uint8")
    return (feedback_tokens, feedback_boundaries, skip_tokens, skip_boundaries, pad_id)


def load_feedback_sidecars(
    feedback_ids_path: str,
    skip_ids_path: str,
    history_lengths_path: str,
    feedback_tokens: list[str],
    skip_tokens: list[str],
    pad_id: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    feedback_ids = np.load(feedback_ids_path, mmap_mode="r")
    skip_ids = np.load(skip_ids_path, mmap_mode="r")
    lengths = np.load(history_lengths_path, mmap_mode="r")
    if (
        feedback_ids.ndim != 2
        or skip_ids.shape != feedback_ids.shape
        or lengths.ndim != 1
        or (len(feedback_ids) != len(lengths))
    ):
        raise ValueError(
            f"invalid feedback sidecar shapes: feedback={feedback_ids.shape}, skip={skip_ids.shape}, lengths={lengths.shape}"
        )
    if np.any(lengths < 1) or np.any(lengths > feedback_ids.shape[1]):
        raise ValueError("feedback sidecar contains an invalid history length")
    valid = np.arange(feedback_ids.shape[1])[None, :] < lengths[:, None]
    if np.any(feedback_ids[valid] >= len(feedback_tokens)):
        raise ValueError("feedback sidecar contains an unknown feedback token ID")
    if np.any(skip_ids[valid] >= len(skip_tokens)):
        raise ValueError("feedback sidecar contains an unknown skip token ID")
    if np.any(feedback_ids[~valid] != pad_id) or np.any(skip_ids[~valid] != pad_id):
        raise ValueError("feedback sidecar padding disagrees with its definition")
    if np.any(skip_ids[:, 0] != 0):
        raise ValueError("every feedback row must begin with the skip-start token")
    return (feedback_ids, skip_ids, lengths)


def interleave_gap_feedback_tokens(
    history_sid_value: Any,
    gap_sidecar_row: int,
    feedback_sidecar_row: int,
    gap_token_ids: np.ndarray,
    gap_history_lengths: np.ndarray,
    gap_tokens: list[str],
    feedback_token_ids: np.ndarray,
    skip_token_ids: np.ndarray,
    feedback_history_lengths: np.ndarray,
    feedback_tokens: list[str],
    skip_tokens: list[str],
) -> tuple[str, list[str]]:
    if gap_sidecar_row < 0 or gap_sidecar_row >= len(gap_history_lengths):
        raise IndexError(f"gap sidecar row {gap_sidecar_row} is out of range")
    if feedback_sidecar_row < 0 or feedback_sidecar_row >= len(
        feedback_history_lengths
    ):
        raise IndexError(f"feedback sidecar row {feedback_sidecar_row} is out of range")
    sids = parse_sid_list(history_sid_value)
    gap_length = int(gap_history_lengths[gap_sidecar_row])
    feedback_length = int(feedback_history_lengths[feedback_sidecar_row])
    if len(sids) != gap_length or len(sids) != feedback_length:
        raise ValueError(
            f"history/context length mismatch at rows gap={gap_sidecar_row}, feedback={feedback_sidecar_row}: sid={len(sids)}, gap={gap_length}, feedback={feedback_length}"
        )
    gaps = np.asarray(gap_token_ids[gap_sidecar_row, :gap_length], dtype=np.int64)
    feedback = np.asarray(
        feedback_token_ids[feedback_sidecar_row, :feedback_length], dtype=np.int64
    )
    skips = np.asarray(
        skip_token_ids[feedback_sidecar_row, :feedback_length], dtype=np.int64
    )
    rendered = ", ".join(
        (
            f"{gap_tokens[int(gap_id)]}{skip_tokens[int(skip_id)]}{sid}{feedback_tokens[int(feedback_id)]}"
            for (gap_id, skip_id, sid, feedback_id) in zip(
                gaps, skips, sids, feedback, strict=True
            )
        )
    )
    return (rendered, sids)


class SidTierSwiGLU(nn.Module):
    def __init__(
        self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float
    ) -> None:
        super().__init__()
        self.input_norm = nn.LayerNorm(input_dim)
        self.gate_proj = nn.Linear(input_dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(input_dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, output_dim, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.SiLU()

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        values = self.input_norm(values)
        hidden = self.activation(self.gate_proj(values)) * self.up_proj(values)
        return self.down_proj(self.dropout(hidden))


class SidTierQwen2ForCausalLM(Qwen2ForCausalLM):
    def __init__(self, config) -> None:
        super().__init__(config)
        required = (
            "sid_tier_input_dim",
            "sid_tier_hidden_dim",
            "sid_tier_token_id",
            "sid_tier_dropout",
        )
        missing = [name for name in required if not hasattr(config, name)]
        if missing:
            raise ValueError(f"SID-Tier config is missing fields: {missing}")
        self.sid_tier_projector = SidTierSwiGLU(
            input_dim=int(config.sid_tier_input_dim),
            hidden_dim=int(config.sid_tier_hidden_dim),
            output_dim=int(config.hidden_size),
            dropout=float(config.sid_tier_dropout),
        )
        self.sid_tier_projector.apply(self._init_weights)

    def _inject_sid_tier(
        self,
        input_ids: torch.LongTensor,
        tier_features: torch.Tensor,
        tier_mask: torch.Tensor,
    ) -> torch.Tensor:
        inputs_embeds = self.get_input_embeddings()(input_ids).clone()
        active = tier_mask.to(device=input_ids.device, dtype=torch.bool)
        if tier_features.ndim != 2 or tier_features.shape[0] != input_ids.shape[0]:
            raise ValueError(
                f"tier_features must have shape [batch, sid_tier_input_dim], got {tuple(tier_features.shape)}"
            )
        expected_dim = int(self.config.sid_tier_input_dim)
        if tier_features.shape[1] != expected_dim:
            raise ValueError(
                f"tier feature width mismatch: {tier_features.shape[1]} != {expected_dim}"
            )
        projector_dtype = self.sid_tier_projector.gate_proj.weight.dtype
        projected = self.sid_tier_projector(
            tier_features.to(device=input_ids.device, dtype=projector_dtype)
        ).to(dtype=inputs_embeds.dtype)
        inputs_embeds = inputs_embeds + projected.sum() * 0.0
        if not torch.any(active):
            return inputs_embeds
        placeholder = input_ids.eq(int(self.config.sid_tier_token_id))
        active_counts = placeholder[active].sum(dim=1)
        if not torch.all(active_counts == 1):
            raise ValueError(
                f"every active SID-Tier row must contain exactly one placeholder; counts={active_counts.detach().cpu().tolist()}"
            )
        inactive_with_placeholder = placeholder[~active].sum()
        if int(inactive_with_placeholder) != 0:
            raise ValueError("inactive rows must not contain a SID-Tier placeholder")
        active_rows = torch.nonzero(active, as_tuple=False).flatten()
        active_positions = torch.argmax(placeholder[active].to(torch.int64), dim=1)
        inputs_embeds[active_rows, active_positions] = projected[active_rows]
        return inputs_embeds

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        tier_features: Optional[torch.Tensor] = None,
        tier_mask: Optional[torch.Tensor] = None,
        **kwargs: TransformersKwargs,
    ) -> CausalLMOutputWithPast:
        if (
            inputs_embeds is None
            and input_ids is not None
            and (tier_features is not None)
        ):
            if tier_mask is None:
                raise ValueError(
                    "tier_mask is required when tier_features are provided"
                )
            if (
                labels is not None
                or use_cache is False
                or torch.any(input_ids.eq(int(self.config.sid_tier_token_id)))
            ):
                inputs_embeds = self._inject_sid_tier(
                    input_ids, tier_features, tier_mask
                )
                input_ids = None
        return super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            cache_position=cache_position,
            logits_to_keep=logits_to_keep,
            **kwargs,
        )
