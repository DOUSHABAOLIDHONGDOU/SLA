"""Layer-level cascaded visual token pruning for LLaVA-NeXT-8B and Qwen3-VL-8B-Instruct."""

from __future__ import annotations

import functools
import inspect
import math
from typing import Any, Iterable

import torch
import torch.nn.functional as F

from .config import SLA_SELECTION_STRATEGIES


def non_image_indices(seq_len: int, image_indices: torch.Tensor, device: torch.device) -> torch.Tensor:
    is_image = torch.zeros(seq_len, dtype=torch.bool, device=device)
    is_image[image_indices] = True
    return (~is_image).nonzero(as_tuple=True)[0]


def remap_indices_after_keep(indices: torch.Tensor, keep_mask: torch.Tensor) -> torch.Tensor:
    new_positions = torch.cumsum(keep_mask.to(torch.long), dim=0) - 1
    kept_old = indices[keep_mask[indices]]
    return new_positions.index_select(0, kept_old)


def sla_query_indices(
    seq_len: int,
    image_indices: torch.Tensor,
    query_tokens: int,
    device: torch.device,
) -> torch.Tensor:
    text_indices = non_image_indices(seq_len, image_indices, device)
    if text_indices.numel() == 0:
        return torch.tensor([seq_len - 1], dtype=torch.long, device=device)
    return text_indices[-max(1, query_tokens) :]


def qk_cosine_importance(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    query_indices: torch.Tensor,
    image_indices: torch.Tensor,
) -> torch.Tensor:
    if image_indices.numel() == 0:
        return torch.empty(0, dtype=torch.float32, device=query_states.device)
    queries = F.normalize(query_states.index_select(2, query_indices).float(), dim=-1)
    keys = F.normalize(key_states.index_select(2, image_indices).float(), dim=-1)
    similarities = torch.matmul(queries, keys.transpose(2, 3))
    return similarities.mean(dim=(0, 1, 2))


def qk_attention_importance(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    attention_mask_4d: torch.Tensor | None,
    query_indices: torch.Tensor,
    image_indices: torch.Tensor,
    scaling: float,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Mean causal attention mass received by each visual token from query text."""
    if image_indices.numel() == 0:
        return torch.empty(0, dtype=torch.float32, device=query_states.device)
    if query_indices.numel() == 0:
        return torch.zeros(image_indices.numel(), dtype=torch.float32, device=query_states.device)

    key_t = key_states.float().transpose(2, 3)
    key_positions = torch.arange(key_states.shape[-2], device=query_states.device)
    accum = torch.zeros(image_indices.numel(), dtype=torch.float32, device=query_states.device)
    count = 0
    for start in range(0, int(query_indices.numel()), chunk_size):
        chunk = query_indices[start : start + chunk_size]
        queries = query_states.index_select(2, chunk).float()
        logits = torch.matmul(queries, key_t) * float(scaling)
        if attention_mask_4d is not None:
            logits = logits + attention_mask_4d[:, :, chunk, : key_states.shape[-2]].float()
        else:
            future = key_positions.unsqueeze(0) > chunk.unsqueeze(1)
            logits = logits.masked_fill(
                future.unsqueeze(0).unsqueeze(0),
                torch.finfo(logits.dtype).min,
            )
        probabilities = F.softmax(logits, dim=-1, dtype=torch.float32)
        accum += probabilities.index_select(-1, image_indices).sum(dim=(0, 1, 2))
        count += int(probabilities.shape[0] * probabilities.shape[1] * probabilities.shape[2])
    return accum / max(count, 1)


def sla_selection_scores(
    selection: str,
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    attention_mask_4d: torch.Tensor | None,
    query_indices: torch.Tensor,
    image_indices: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    if selection not in SLA_SELECTION_STRATEGIES:
        raise ValueError(f"Unknown SLA selection strategy: {selection}")
    if selection.startswith("semantic_"):
        return qk_cosine_importance(query_states, key_states, query_indices, image_indices)
    return qk_attention_importance(
        query_states,
        key_states,
        attention_mask_4d,
        query_indices,
        image_indices,
        scaling,
    )


def select_sla_token_indices(scores: torch.Tensor, keep_count: int, selection: str) -> torch.Tensor:
    if selection not in SLA_SELECTION_STRATEGIES:
        raise ValueError(f"Unknown SLA selection strategy: {selection}")
    if not 1 <= keep_count <= int(scores.numel()):
        raise ValueError(f"keep_count must be in [1, {scores.numel()}], got {keep_count}")
    descending = selection.endswith("_top")
    ranked = torch.argsort(scores, descending=descending, stable=True)
    return ranked[:keep_count].sort().values


def sla_layer_budget(
    scores: torch.Tensor,
    current_image_len: int,
    origin_image_len: int,
    stage_idx: int,
    num_stages: int,
    target_keep_ratio: float,
    cumulative_retention: float,
    score_temperature: float,
    redundancy_midpoint: float,
    redundancy_scale: float,
) -> tuple[int, float, float, float, float]:
    """Compute dynamic per-layer retention budget from score-distribution redundancy."""
    if not (0.0 < target_keep_ratio <= 1.0):
        raise ValueError(f"SLA keep ratio must be in (0, 1], got {target_keep_ratio}")
    if score_temperature <= 0.0:
        raise ValueError(f"SLA score temperature must be positive, got {score_temperature}")
    if current_image_len <= 1:
        return current_image_len, 1.0, 0.0, 1.0, cumulative_retention

    probs = F.softmax(scores.float() / score_temperature, dim=0)
    entropy = -(probs * torch.log(probs.clamp_min(1e-12))).sum()
    redundancy = 1.0 - float(entropy.item()) / math.log(current_image_len)
    redundancy = min(1.0, max(0.0, redundancy))
    allocation = math.exp(redundancy_scale * (redundancy - redundancy_midpoint))
    remaining_stages = max(0, num_stages - stage_idx)
    alpha = allocation / (allocation + remaining_stages) if remaining_stages else 1.0
    remaining_ratio = min(1.0, max(1e-12, target_keep_ratio / max(cumulative_retention, 1e-12)))
    layer_ratio = remaining_ratio**alpha
    next_cumulative = cumulative_retention * layer_ratio
    if stage_idx == num_stages:
        target_keep = max(1, int(math.ceil(origin_image_len * target_keep_ratio)))
        next_cumulative = target_keep_ratio
    else:
        target_keep = max(1, int(math.ceil(current_image_len * layer_ratio)))
    target_keep = min(current_image_len, target_keep)
    return target_keep, layer_ratio, redundancy, alpha, next_cumulative


def extract_sla_layer_budgets(layer_stats: Iterable[dict[str, Any]]) -> list[dict[str, int]]:
    budgets: list[dict[str, int]] = []
    for stat in layer_stats:
        budgets.append(
            {
                "layer": int(stat["layer"]),
                "before_image_tokens": int(stat["before_image_tokens"]),
                "after_image_tokens": int(stat["after_image_tokens"]),
            }
        )
    return budgets


def apply_sla_layer_pruning(
    hidden_states: torch.Tensor,
    attention_mask_2d: torch.Tensor,
    position_ids: torch.Tensor,
    image_indices: torch.Tensor,
    visual_original_indices: torch.Tensor,
    scores: torch.Tensor,
    layer_idx: int,
    stage_idx: int,
    num_stages: int,
    origin_image_len: int,
    target_keep_ratio: float,
    cumulative_retention: float,
    score_temperature: float,
    redundancy_midpoint: float,
    redundancy_scale: float,
    selection: str = "semantic_top",
    save_token_indices: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float, dict[str, Any]]:
    before = int(image_indices.numel())
    target_keep, layer_ratio, redundancy, alpha, next_cumulative = sla_layer_budget(
        scores=scores,
        current_image_len=before,
        origin_image_len=origin_image_len,
        stage_idx=stage_idx,
        num_stages=num_stages,
        target_keep_ratio=target_keep_ratio,
        cumulative_retention=cumulative_retention,
        score_temperature=score_temperature,
        redundancy_midpoint=redundancy_midpoint,
        redundancy_scale=redundancy_scale,
    )
    local_keep = select_sla_token_indices(scores, target_keep, selection)
    visual_keep = torch.zeros(before, dtype=torch.bool, device=hidden_states.device)
    visual_keep[local_keep] = True
    sequence_keep = torch.ones(hidden_states.shape[1], dtype=torch.bool, device=hidden_states.device)
    sequence_keep[image_indices] = visual_keep
    visual_original_indices = visual_original_indices.index_select(0, local_keep)
    image_indices = remap_indices_after_keep(image_indices, sequence_keep)
    hidden_states = hidden_states[:, sequence_keep, :]
    position_ids = position_ids[:, sequence_keep]
    attention_mask_2d = attention_mask_2d[:, sequence_keep]
    after = int(image_indices.numel())
    stat = {
        "layer": int(layer_idx),
        "stage": int(stage_idx),
        "before_image_tokens": before,
        "after_image_tokens": after,
        "deleted": before - after,
        "layer_keep_ratio": round(float(layer_ratio), 8),
        "actual_layer_keep_ratio": round(after / before, 8) if before else 0.0,
        "cumulative_retention": round(float(next_cumulative), 8),
        "actual_cumulative_retention": round(after / origin_image_len, 8) if origin_image_len else 0.0,
        "redundancy_score": round(float(redundancy), 8),
        "allocation_alpha": round(float(alpha), 8),
        "selection": selection,
        "retained_original_indices": (
            visual_original_indices.detach().cpu().tolist() if save_token_indices else None
        ),
    }
    return (
        hidden_states,
        position_ids,
        attention_mask_2d,
        image_indices,
        visual_original_indices,
        next_cumulative,
        stat,
    )


def qwen_text_position_ids(position_ids: torch.Tensor) -> torch.Tensor:
    if position_ids.ndim == 3:
        return position_ids[0]
    return position_ids


def qwen_select_position_ids(position_ids: torch.Tensor, keep_mask: torch.Tensor) -> torch.Tensor:
    if position_ids.ndim == 3:
        return position_ids[:, :, keep_mask]
    return position_ids[:, keep_mask]


def qwen_apply_sla_layer_pruning(
    hidden_states: torch.Tensor,
    attention_mask_2d: torch.Tensor,
    position_ids: torch.Tensor,
    visual_pos_mask: torch.Tensor,
    image_indices: torch.Tensor,
    visual_original_indices: torch.Tensor,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float, dict[str, Any]]:
    """mRoPE-safe Qwen3-VL layer pruning keeping 3D position_ids and DeepStack masks synchronized."""
    before_visual_original_indices = visual_original_indices
    (
        hidden_states,
        _,
        attention_mask_2d,
        image_indices,
        visual_original_indices,
        next_cumulative,
        stat,
    ) = apply_sla_layer_pruning(
        hidden_states=hidden_states,
        attention_mask_2d=attention_mask_2d,
        position_ids=qwen_text_position_ids(position_ids),
        image_indices=image_indices,
        visual_original_indices=visual_original_indices,
        **kwargs,
    )
    sequence_len = hidden_states.shape[1]
    old_len = visual_pos_mask.shape[1]
    if sequence_len == old_len:
        sequence_keep = torch.ones(old_len, dtype=torch.bool, device=hidden_states.device)
    else:
        kept_original_visual = torch.zeros(old_len, dtype=torch.bool, device=hidden_states.device)
        old_visual_positions = visual_pos_mask[0].nonzero(as_tuple=True)[0]
        local_keep = torch.isin(before_visual_original_indices, visual_original_indices)
        if int(old_visual_positions.numel()) != int(local_keep.numel()):
            raise RuntimeError("Qwen visual mask and SLA visual-index tracking disagree before pruning")
        kept_original_visual[old_visual_positions[local_keep]] = True
        sequence_keep = ~visual_pos_mask[0] | kept_original_visual
    visual_pos_mask = visual_pos_mask[:, sequence_keep]
    position_ids = qwen_select_position_ids(position_ids, sequence_keep)
    return (
        hidden_states,
        position_ids,
        attention_mask_2d,
        image_indices,
        visual_pos_mask,
        visual_original_indices,
        next_cumulative,
        stat,
    )


@functools.lru_cache(maxsize=16)
def _causal_mask_parameter_names(create_causal_mask: Any) -> frozenset[str]:
    try:
        return frozenset(inspect.signature(create_causal_mask).parameters)
    except (TypeError, ValueError) as error:
        raise RuntimeError(
            "Unsupported Transformers causal-mask helper: its signature is unavailable"
        ) from error


def _call_create_causal_mask_compat(
    create_causal_mask: Any,
    *,
    config: Any,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
    cache_position: torch.Tensor,
    position_ids: torch.Tensor,
):
    parameters = _causal_mask_parameter_names(create_causal_mask)
    required = {"config", "attention_mask", "past_key_values"}
    if not required.issubset(parameters):
        missing = sorted(required - parameters)
        raise RuntimeError(
            "Unsupported Transformers causal-mask API; missing parameters: " + ", ".join(missing)
        )
    kwargs: dict[str, Any] = {
        "config": config,
        "attention_mask": attention_mask,
        "past_key_values": None,
    }
    if "inputs_embeds" in parameters:
        kwargs["inputs_embeds"] = hidden_states
    elif "input_embeds" in parameters:
        kwargs["input_embeds"] = hidden_states
    else:
        raise RuntimeError(
            "Unsupported Transformers causal-mask API; neither inputs_embeds nor input_embeds is declared"
        )
    if "cache_position" in parameters:
        kwargs["cache_position"] = cache_position
    if "position_ids" in parameters:
        kwargs["position_ids"] = position_ids
    return create_causal_mask(**kwargs)


def llama_causal_mask(
    lm: Any,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
    position_ids: torch.Tensor,
):
    cache_position = torch.arange(hidden_states.shape[1], device=hidden_states.device)
    try:
        from transformers.models.llama.modeling_llama import create_causal_mask
    except ImportError:
        update_mask = getattr(lm, "_update_causal_mask", None)
        if update_mask is None:
            raise RuntimeError(
                "Unsupported Transformers Llama mask API: neither create_causal_mask nor _update_causal_mask is available"
            )
        return update_mask(
            attention_mask=attention_mask,
            input_tensor=hidden_states,
            cache_position=cache_position,
            past_key_values=None,
            output_attentions=False,
        )
    return _call_create_causal_mask_compat(
        create_causal_mask,
        config=lm.config,
        hidden_states=hidden_states,
        attention_mask=attention_mask,
        cache_position=cache_position,
        position_ids=position_ids,
    )


def qwen_causal_mask(
    lm: Any,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
    position_ids: torch.Tensor,
):
    from transformers.models.qwen3_vl.modeling_qwen3_vl import create_causal_mask

    cache_position = torch.arange(hidden_states.shape[1], device=hidden_states.device)
    return _call_create_causal_mask_compat(
        create_causal_mask,
        config=lm.config,
        hidden_states=hidden_states,
        attention_mask=attention_mask,
        cache_position=cache_position,
        position_ids=qwen_text_position_ids(position_ids),
    )


def qwen_self_attn_no_weights(
    decoder_layer: Any,
    normed_states: torch.Tensor,
    attention_mask_4d: torch.Tensor | None,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb, repeat_kv

    attn = decoder_layer.self_attn
    input_shape = normed_states.shape[:-1]
    hidden_shape = (*input_shape, -1, attn.head_dim)
    query_states = attn.q_proj(normed_states).view(hidden_shape)
    key_states = attn.k_proj(normed_states).view(hidden_shape)
    if hasattr(attn, "q_norm"):
        query_states = attn.q_norm(query_states)
        key_states = attn.k_norm(key_states)
    query_states = query_states.transpose(1, 2)
    key_states = key_states.transpose(1, 2)
    value_states = attn.v_proj(normed_states).view(hidden_shape).transpose(1, 2)
    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
    key_states = repeat_kv(key_states, attn.num_key_value_groups)
    value_states = repeat_kv(value_states, attn.num_key_value_groups)
    attn_mask = attention_mask_4d[:, :, :, : key_states.shape[-2]] if attention_mask_4d is not None else None
    attn_output = F.scaled_dot_product_attention(
        query_states,
        key_states,
        value_states,
        attn_mask=attn_mask,
        dropout_p=0.0,
        is_causal=attention_mask_4d is None and normed_states.shape[1] > 1,
        scale=attn.scaling,
    )
    attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
    attn_output = attn.o_proj(attn_output)
    return attn_output, query_states, key_states


def qwen_decoder_layer_with_qk(
    decoder_layer: Any,
    hidden_states: torch.Tensor,
    attention_mask_4d: torch.Tensor | None,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, dict[str, Any]]:
    residual = hidden_states
    normed_states = decoder_layer.input_layernorm(hidden_states)
    attn_output, query_states, key_states = qwen_self_attn_no_weights(
        decoder_layer,
        normed_states,
        attention_mask_4d,
        position_embeddings,
    )
    hidden_states = residual + attn_output
    residual = hidden_states
    hidden_states = decoder_layer.post_attention_layernorm(hidden_states)
    hidden_states = decoder_layer.mlp(hidden_states)
    return residual + hidden_states, {
        "query_states": query_states,
        "key_states": key_states,
        "attention_mask_4d": attention_mask_4d,
    }


def llama_decoder_layer_with_qk(
    decoder_layer: Any,
    hidden_states: torch.Tensor,
    attention_mask_4d: torch.Tensor | None,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, dict[str, Any]]:
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv

    residual = hidden_states
    normed_states = decoder_layer.input_layernorm(hidden_states)
    attn = decoder_layer.self_attn
    input_shape = normed_states.shape[:-1]
    hidden_shape = (*input_shape, -1, attn.head_dim)
    query_states = attn.q_proj(normed_states).view(hidden_shape).transpose(1, 2)
    key_states = attn.k_proj(normed_states).view(hidden_shape).transpose(1, 2)
    value_states = attn.v_proj(normed_states).view(hidden_shape).transpose(1, 2)
    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
    key_states = repeat_kv(key_states, attn.num_key_value_groups)
    value_states = repeat_kv(value_states, attn.num_key_value_groups)
    attn_mask = attention_mask_4d[:, :, :, : key_states.shape[-2]] if attention_mask_4d is not None else None
    attn_output = F.scaled_dot_product_attention(
        query_states,
        key_states,
        value_states,
        attn_mask=attn_mask,
        dropout_p=0.0,
        is_causal=attention_mask_4d is None and normed_states.shape[1] > 1,
        scale=attn.scaling,
    )
    attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
    hidden_states = residual + attn.o_proj(attn_output)
    residual = hidden_states
    hidden_states = decoder_layer.post_attention_layernorm(hidden_states)
    hidden_states = decoder_layer.mlp(hidden_states)
    return residual + hidden_states, {
        "query_states": query_states,
        "key_states": key_states,
        "attention_mask_4d": attention_mask_4d,
    }
