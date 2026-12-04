"""Hugging Face inference runner for LLaVA-NeXT-8B and Qwen3-VL-8B-Instruct with SLA."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

import torch
import torch.nn.functional as F
from PIL import Image

from .config import (
    SLA_DEFAULT_PRUNING_LAYERS,
    SLA_SELECTION_STRATEGIES,
    resolve_model_path,
    validate_model_name,
)
from .pruning import (
    apply_sla_layer_pruning,
    extract_sla_layer_budgets,
    llama_causal_mask,
    llama_decoder_layer_with_qk,
    qk_cosine_importance,
    qwen_apply_sla_layer_pruning,
    qwen_causal_mask,
    qwen_decoder_layer_with_qk,
    sla_query_indices,
    sla_selection_scores,
)
from .routing import compute_uncertainty_from_scores, strip_thinking


class MultimodalSample(Protocol):
    question: str
    image_ref: Any
    task_type: str
    answers: list[str]


class ImageLoader(Protocol):
    def load(self, ref: Any) -> Image.Image: ...


def format_question(sample: MultimodalSample) -> str:
    if sample.task_type == "multiple_choice":
        return f"{sample.question}\nAnswer with the option letter only."
    return f"Question: {sample.question}\nAnswer briefly."


def _resize_square(image: Image.Image, size: int) -> Image.Image:
    if image.size == (size, size):
        return image
    return image.resize((size, size), Image.Resampling.BICUBIC)


def _to_device(inputs: dict[str, Any], device: str) -> dict[str, Any]:
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}


class HFMultimodalRunner:
    """Inference wrapper supporting SLA and vanilla M-ICL on LLaVA-NeXT-8B and Qwen3-VL-8B-Instruct."""

    def __init__(
        self,
        model_name: str,
        device: str = "cuda:0",
        dtype: str = "bf16",
        model_path: str | None = None,
        attn_implementation: str | None = None,
        llava_support_image_size: int = 336,
        llava_support_token_budget: int = 0,
        qwen_min_image_tokens: int = 0,
        qwen_max_image_tokens: int = 0,
    ) -> None:
        validate_model_name(model_name)
        self.model_name = model_name
        self.model_path = resolve_model_path(model_name, explicit_path=model_path)
        self.device = device
        self.dtype = torch.bfloat16 if dtype == "bf16" else torch.float16
        self.attn_implementation = attn_implementation
        self.llava_support_image_size = llava_support_image_size
        self.llava_support_token_budget = llava_support_token_budget
        self.qwen_min_image_tokens = qwen_min_image_tokens
        self.qwen_max_image_tokens = qwen_max_image_tokens
        self.processor: Any = None
        self.model: Any = None
        self.last_pruning_stats: dict[str, Any] = {}
        self._llava_support_compaction_stats: dict[str, Any] = {}

        if self.qwen_min_image_tokens < 0 or self.qwen_max_image_tokens < 0:
            raise ValueError("Qwen image-token budgets must be non-negative")
        if (
            self.qwen_min_image_tokens
            and self.qwen_max_image_tokens
            and self.qwen_min_image_tokens > self.qwen_max_image_tokens
        ):
            raise ValueError("qwen_min_image_tokens cannot exceed qwen_max_image_tokens")

    def load(self) -> None:
        from transformers import (
            AutoProcessor,
            LlavaNextForConditionalGeneration,
            Qwen3VLForConditionalGeneration,
        )

        local_only = Path(self.model_path).exists()
        self.processor = AutoProcessor.from_pretrained(
            self.model_path,
            local_files_only=local_only,
            trust_remote_code=True,
        )
        cls = (
            Qwen3VLForConditionalGeneration
            if self.model_name == "qwen3vl"
            else LlavaNextForConditionalGeneration
        )
        load_kwargs: dict[str, Any] = {}
        if self.attn_implementation:
            load_kwargs["attn_implementation"] = self.attn_implementation
        self.model = cls.from_pretrained(
            self.model_path,
            torch_dtype=self.dtype,
            device_map=self.device,
            local_files_only=local_only,
            trust_remote_code=True,
            **load_kwargs,
        )
        self.model.eval()

    def uncertainty_signals(
        self,
        sample: MultimodalSample,
        image_store: ImageLoader,
        num_tokens: int,
    ) -> dict[str, Any]:
        """Run the SLA 0-shot pre-pass and compute normalized predictive entropy."""
        assert self.processor is not None and self.model is not None
        messages, images = self._build_messages(sample, image_store, [])
        text = self._apply_chat_template(messages)
        inputs = self.processor(
            text=[text],
            images=images,
            return_tensors="pt",
            **self._qwen_processor_kwargs(),
        )
        inputs = _to_device(inputs, self.device)
        vocab_size = getattr(
            getattr(self.model.config, "text_config", self.model.config),
            "vocab_size",
            None,
        )
        if vocab_size is None:
            vocab_size = self.model.config.vocab_size

        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                **self._generation_kwargs(num_tokens),
                return_dict_in_generate=True,
                output_scores=True,
            )

        metrics = compute_uncertainty_from_scores(output.scores, int(vocab_size))
        pred = self.processor.tokenizer.decode(metrics["token_ids"], skip_special_tokens=True).strip()
        return {
            "predictive_entropy": metrics["predictive_entropy"],
            "maximum_probability": metrics["maximum_probability"],
            "probability_margin": metrics["probability_margin"],
            "energy": metrics["energy"],
            "prediction": strip_thinking(pred),
            "num_tokens": metrics["num_tokens"],
        }

    def uncertainty(
        self,
        sample: MultimodalSample,
        image_store: ImageLoader,
        num_tokens: int,
    ) -> tuple[float, str]:
        signals = self.uncertainty_signals(sample, image_store, num_tokens)
        return float(signals["predictive_entropy"]), str(signals["prediction"])

    def generate(
        self,
        sample: MultimodalSample,
        image_store: ImageLoader,
        support: list[MultimodalSample],
        max_new_tokens: int,
        method: str = "sla",
        keep_ratio: float = 0.60,
        sla_pruning_layers: tuple[int, ...] = SLA_DEFAULT_PRUNING_LAYERS,
        sla_score_temperature: float = 0.07,
        sla_redundancy_midpoint: float = 0.5,
        sla_redundancy_scale: float = 5.0,
        sla_query_tokens: int = 30,
        sla_selection: str = "semantic_top",
        save_pruning_masks: bool = False,
    ) -> str:
        assert self.processor is not None and self.model is not None
        if method not in {"sla", "vanilla"}:
            raise ValueError(f"Unsupported generation method {method!r}. Expected 'sla' or 'vanilla'.")

        self.last_pruning_stats = {}
        self._llava_support_compaction_stats = {}
        messages, images = self._build_messages(sample, image_store, support)
        text = self._apply_chat_template(messages)
        inputs = self.processor(
            text=[text],
            images=images,
            return_tensors="pt",
            **self._qwen_processor_kwargs(),
        )
        inputs = _to_device(inputs, self.device)

        if method == "sla":
            if self.model_name == "qwen3vl":
                return self._generate_qwen_sla(
                    inputs=inputs,
                    max_new_tokens=max_new_tokens,
                    sla_keep_ratio=keep_ratio,
                    sla_pruning_layers=sla_pruning_layers,
                    sla_score_temperature=sla_score_temperature,
                    sla_redundancy_midpoint=sla_redundancy_midpoint,
                    sla_redundancy_scale=sla_redundancy_scale,
                    sla_query_tokens=sla_query_tokens,
                    sla_selection=sla_selection,
                    save_pruning_masks=save_pruning_masks,
                )
            return self._generate_llava_sla(
                inputs=inputs,
                max_new_tokens=max_new_tokens,
                sla_keep_ratio=keep_ratio,
                sla_pruning_layers=sla_pruning_layers,
                sla_score_temperature=sla_score_temperature,
                sla_redundancy_midpoint=sla_redundancy_midpoint,
                sla_redundancy_scale=sla_redundancy_scale,
                sla_query_tokens=sla_query_tokens,
                save_pruning_masks=save_pruning_masks,
            )

        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                **self._generation_kwargs(max_new_tokens),
            )
        input_len = inputs["input_ids"].shape[1]
        return self.processor.tokenizer.decode(output[0, input_len:], skip_special_tokens=True).strip()

    def _generation_kwargs(self, max_new_tokens: int) -> dict[str, Any]:
        assert self.processor is not None
        return {
            "max_new_tokens": max_new_tokens,
            "min_new_tokens": 1,
            "do_sample": False,
            "pad_token_id": self.processor.tokenizer.eos_token_id,
        }

    def _qwen_processor_kwargs(self) -> dict[str, Any]:
        assert self.processor is not None
        processor_kwargs: dict[str, Any] = {}
        if self.model_name == "qwen3vl" and (
            self.qwen_min_image_tokens > 0 or self.qwen_max_image_tokens > 0
        ):
            img_proc = self.processor.image_processor
            patch_size = int(img_proc.patch_size)
            merge_size = int(img_proc.merge_size)
            pixels_per_token = (patch_size * merge_size) ** 2
            proc_size = getattr(img_proc, "size", None)
            if isinstance(proc_size, dict) and (
                "longest_edge" in proc_size or "shortest_edge" in proc_size
            ):
                size_override = dict(proc_size)
                if self.qwen_min_image_tokens > 0:
                    size_override["shortest_edge"] = self.qwen_min_image_tokens * pixels_per_token
                if self.qwen_max_image_tokens > 0:
                    size_override["longest_edge"] = self.qwen_max_image_tokens * pixels_per_token
                processor_kwargs["size"] = size_override
            else:
                if self.qwen_min_image_tokens > 0:
                    processor_kwargs["min_pixels"] = self.qwen_min_image_tokens * pixels_per_token
                if self.qwen_max_image_tokens > 0:
                    processor_kwargs["max_pixels"] = self.qwen_max_image_tokens * pixels_per_token
        return processor_kwargs

    def _apply_chat_template(self, messages: list[dict[str, Any]]) -> str:
        assert self.processor is not None
        try:
            return self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

    def _build_messages(
        self,
        sample: MultimodalSample,
        image_store: ImageLoader,
        support: list[MultimodalSample],
    ) -> tuple[list[dict[str, Any]], list[Image.Image]]:
        messages: list[dict[str, Any]] = []
        images: list[Image.Image] = []
        for ex in support:
            image = image_store.load(ex.image_ref)
            if self.model_name == "llava_next" and self.llava_support_image_size > 0:
                image = _resize_square(image, self.llava_support_image_size)
            images.append(image)
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": format_question(ex)},
                    ],
                }
            )
            messages.append(
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": ex.answers[0] if ex.answers else ""}],
                }
            )
        query_image = image_store.load(sample.image_ref)
        images.append(query_image)
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": query_image},
                    {"type": "text", "text": format_question(sample)},
                ],
            }
        )
        return messages, images

    # ------------------------------------------------------------------
    # Qwen3-VL-8B-Instruct SLA Slow-path implementation
    # ------------------------------------------------------------------
    def _qwen_fused_inputs(self, inputs: dict[str, Any]) -> dict[str, Any]:
        assert self.model is not None
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        image_positions = (input_ids[0] == self.model.config.image_token_id).nonzero(as_tuple=True)[0]
        if image_positions.numel() == 0:
            raise RuntimeError("No expanded image tokens found in Qwen3-VL input_ids.")

        with torch.inference_mode():
            image_feature_output = self.model.get_image_features(
                inputs["pixel_values"], inputs["image_grid_thw"]
            )
            if hasattr(image_feature_output, "pooler_output"):
                image_features_list = image_feature_output.pooler_output
                deepstack_visual_embeds = image_feature_output.deepstack_features
            else:
                image_features_list, deepstack_visual_embeds = image_feature_output

            feature_lens = [int(feat.shape[0]) for feat in image_features_list]
            image_features = torch.cat(image_features_list, dim=0).to(input_ids.device, self.model.dtype)
            if int(sum(feature_lens)) != int(image_positions.numel()):
                raise RuntimeError(
                    f"Qwen3-VL image feature/token mismatch: features={sum(feature_lens)} "
                    f"tokens={image_positions.numel()}"
                )

            token_embeds = self.model.get_input_embeddings()(input_ids).to(image_features.dtype).clone()
            token_embeds[0, image_positions, :] = image_features
            rope_kwargs: dict[str, Any] = {}
            if "mm_token_type_ids" in inputs:
                rope_kwargs["mm_token_type_ids"] = inputs["mm_token_type_ids"]
            position_ids, rope_deltas = self.model.model.get_rope_index(
                input_ids,
                image_grid_thw=inputs["image_grid_thw"],
                video_grid_thw=None,
                attention_mask=attention_mask,
                **rope_kwargs,
            )
            visual_pos_mask = input_ids == self.model.config.image_token_id
            deepstack_visual_embeds = [
                emb.to(input_ids.device, token_embeds.dtype) for emb in deepstack_visual_embeds
            ]

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "inputs_embeds": token_embeds,
            "position_ids": position_ids,
            "rope_deltas": rope_deltas,
            "visual_pos_mask": visual_pos_mask,
            "image_positions": image_positions,
            "feature_lens": feature_lens,
            "image_features": image_features,
            "deepstack_visual_embeds": deepstack_visual_embeds,
        }

    def _generate_qwen_sla(
        self,
        inputs: dict[str, Any],
        max_new_tokens: int,
        sla_keep_ratio: float = 0.60,
        sla_pruning_layers: tuple[int, ...] = SLA_DEFAULT_PRUNING_LAYERS,
        sla_score_temperature: float = 0.07,
        sla_redundancy_midpoint: float = 0.5,
        sla_redundancy_scale: float = 5.0,
        sla_query_tokens: int = 30,
        sla_selection: str = "semantic_top",
        save_pruning_masks: bool = False,
    ) -> str:
        assert self.processor is not None and self.model is not None
        fused = self._qwen_fused_inputs(inputs)
        image_positions = fused["image_positions"]
        image_len = int(image_positions.numel())
        prompt_embeds = fused["inputs_embeds"]
        prompt_attention = fused["attention_mask"]
        prompt_position_ids = fused["position_ids"]
        visual_pos_mask = fused["visual_pos_mask"]
        deepstack_visual_embeds = fused["deepstack_visual_embeds"]
        eos_id = self.processor.tokenizer.eos_token_id
        generated_ids: list[int] = []
        final_stats: dict[str, Any] = {}

        for _ in range(max_new_tokens):
            with torch.inference_mode():
                hidden_states, stats = self._qwen_sla_forward(
                    inputs_embeds=prompt_embeds,
                    attention_mask=prompt_attention,
                    position_ids=prompt_position_ids,
                    visual_pos_mask=visual_pos_mask,
                    deepstack_visual_embeds=deepstack_visual_embeds,
                    image_indices=image_positions,
                    sla_keep_ratio=sla_keep_ratio,
                    sla_pruning_layers=sla_pruning_layers,
                    sla_score_temperature=sla_score_temperature,
                    sla_redundancy_midpoint=sla_redundancy_midpoint,
                    sla_redundancy_scale=sla_redundancy_scale,
                    sla_query_tokens=sla_query_tokens,
                    sla_selection=sla_selection,
                    save_pruning_masks=save_pruning_masks,
                )
                logits = self.model.lm_head(hidden_states[:, -1, :])
                next_token = int(torch.argmax(logits, dim=-1).item())
            if next_token == eos_id and not generated_ids:
                ranked = torch.topk(logits[0].float(), k=min(10, logits.shape[-1])).indices.tolist()
                next_token = next((int(token_id) for token_id in ranked if int(token_id) != eos_id), next_token)
            if next_token == eos_id:
                break
            generated_ids.append(next_token)
            next_ids = torch.tensor([[next_token]], dtype=torch.long, device=prompt_embeds.device)
            next_embed = self.model.get_input_embeddings()(next_ids).to(prompt_embeds.dtype)
            prompt_embeds = torch.cat((prompt_embeds, next_embed), dim=1)
            prompt_attention = torch.cat(
                (
                    prompt_attention,
                    torch.ones(1, 1, dtype=prompt_attention.dtype, device=prompt_attention.device),
                ),
                dim=1,
            )
            next_pos = int(prompt_position_ids.max().item()) + 1
            next_position_ids = torch.full(
                (3, 1, 1),
                next_pos,
                dtype=prompt_position_ids.dtype,
                device=prompt_position_ids.device,
            )
            prompt_position_ids = torch.cat((prompt_position_ids, next_position_ids), dim=2)
            visual_pos_mask = torch.cat(
                (
                    visual_pos_mask,
                    torch.zeros(1, 1, dtype=torch.bool, device=visual_pos_mask.device),
                ),
                dim=1,
            )
            final_stats = stats

        if not final_stats and "stats" in locals():
            final_stats = stats
        final_image_tokens = int(final_stats.get("final_image_tokens", image_len))
        self.last_pruning_stats = {
            "method": "sla",
            "qwen3vl_mrope_safe": True,
            "cache_mode": "no_cache_recompute",
            "original_image_tokens": image_len,
            "kept_image_tokens": final_image_tokens,
            "original_sequence_tokens": int(fused["input_ids"].shape[1]),
            "compact_sequence_tokens": int(
                final_stats.get("final_sequence_tokens", fused["input_ids"].shape[1])
            ),
            "keep_ratio_actual": round(final_image_tokens / image_len, 6) if image_len else 0.0,
            "keep_ratio_requested": float(sla_keep_ratio),
            "original_feature_lens": list(fused["feature_lens"]),
            **final_stats,
            "layer_budgets": (
                extract_sla_layer_budgets(final_stats.get("layer_stats", []))
                if sla_keep_ratio < 1.0
                else []
            ),
        }
        if not generated_ids:
            return ""
        return self.processor.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    def _qwen_sla_forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        visual_pos_mask: torch.Tensor,
        deepstack_visual_embeds: list[torch.Tensor],
        image_indices: torch.Tensor,
        sla_keep_ratio: float = 0.60,
        sla_pruning_layers: tuple[int, ...] = SLA_DEFAULT_PRUNING_LAYERS,
        sla_score_temperature: float = 0.07,
        sla_redundancy_midpoint: float = 0.5,
        sla_redundancy_scale: float = 5.0,
        sla_query_tokens: int = 30,
        sla_selection: str = "semantic_top",
        save_pruning_masks: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        assert self.model is not None
        if sla_selection not in SLA_SELECTION_STRATEGIES:
            raise ValueError(f"Unknown SLA selection strategy: {sla_selection}")

        lm = self.model.model.language_model
        hidden_states = inputs_embeds
        current_attention = attention_mask
        current_position_ids = position_ids
        current_visual_pos_mask = visual_pos_mask
        current_image_indices = image_indices.to(hidden_states.device)
        visual_original_indices = torch.arange(
            current_image_indices.numel(),
            dtype=torch.long,
            device=hidden_states.device,
        )
        origin_image_len = int(current_image_indices.numel())
        layer_stats: list[dict[str, Any]] = []
        sla_cumulative_retention = 1.0
        active_sla_layers = tuple(layer for layer in sla_pruning_layers if 0 <= layer < len(lm.layers))

        for layer_idx, decoder_layer in enumerate(lm.layers):
            use_native_causal = bool(current_attention.bool().all().item())
            causal_mask = (
                None
                if use_native_causal
                else qwen_causal_mask(lm, hidden_states, current_attention, current_position_ids)
            )
            position_embeddings = lm.rotary_emb(hidden_states, current_position_ids)
            hidden_states, qwen_attn_state = qwen_decoder_layer_with_qk(
                decoder_layer=decoder_layer,
                hidden_states=hidden_states,
                attention_mask_4d=causal_mask,
                position_embeddings=position_embeddings,
            )
            if sla_keep_ratio < 1.0 and layer_idx in active_sla_layers and current_image_indices.numel() > 0:
                stage_idx = active_sla_layers.index(layer_idx) + 1
                query_indices = sla_query_indices(
                    hidden_states.shape[1],
                    current_image_indices,
                    sla_query_tokens,
                    hidden_states.device,
                )
                scores = sla_selection_scores(
                    selection=sla_selection,
                    query_states=qwen_attn_state["query_states"],
                    key_states=qwen_attn_state["key_states"],
                    attention_mask_4d=qwen_attn_state["attention_mask_4d"],
                    query_indices=query_indices,
                    image_indices=current_image_indices,
                    scaling=decoder_layer.self_attn.scaling,
                )
                (
                    hidden_states,
                    current_position_ids,
                    current_attention,
                    current_image_indices,
                    current_visual_pos_mask,
                    visual_original_indices,
                    sla_cumulative_retention,
                    stat,
                ) = qwen_apply_sla_layer_pruning(
                    hidden_states=hidden_states,
                    attention_mask_2d=current_attention,
                    position_ids=current_position_ids,
                    visual_pos_mask=current_visual_pos_mask,
                    image_indices=current_image_indices,
                    visual_original_indices=visual_original_indices,
                    scores=scores,
                    layer_idx=layer_idx,
                    stage_idx=stage_idx,
                    num_stages=len(active_sla_layers),
                    origin_image_len=origin_image_len,
                    target_keep_ratio=sla_keep_ratio,
                    cumulative_retention=sla_cumulative_retention,
                    score_temperature=sla_score_temperature,
                    redundancy_midpoint=sla_redundancy_midpoint,
                    redundancy_scale=sla_redundancy_scale,
                    selection=sla_selection,
                    save_token_indices=save_pruning_masks,
                )
                layer_stats.append(stat)

            if layer_idx < len(deepstack_visual_embeds) and visual_original_indices.numel() > 0:
                current_deepstack = deepstack_visual_embeds[layer_idx].index_select(
                    0, visual_original_indices
                )
                hidden_states = lm._deepstack_process(
                    hidden_states,
                    current_visual_pos_mask,
                    current_deepstack,
                )

        hidden_states = lm.norm(hidden_states)
        return hidden_states, {
            "decoder_pruning": "sla_dynamic_qk_cascade",
            "sla_pruning_layers": list(active_sla_layers),
            "sla_score_temperature": float(sla_score_temperature),
            "sla_redundancy_midpoint": float(sla_redundancy_midpoint),
            "sla_redundancy_scale": float(sla_redundancy_scale),
            "sla_query_tokens": int(sla_query_tokens),
            "sla_selection": sla_selection,
            "retained_original_indices": (
                visual_original_indices.detach().cpu().tolist() if save_pruning_masks else None
            ),
            "final_image_tokens": int(current_image_indices.numel()),
            "final_sequence_tokens": int(hidden_states.shape[1]),
            "layer_stats": layer_stats,
        }

    # ------------------------------------------------------------------
    # LLaVA-NeXT-8B SLA Slow-path implementation
    # ------------------------------------------------------------------
    def _llava_core(self) -> Any:
        assert self.model is not None
        return getattr(self.model, "model", self.model)

    def _llava_image_token_id(self) -> int:
        assert self.model is not None
        config = self.model.config
        for name in ("image_token_id", "image_token_index"):
            value = getattr(config, name, None)
            if value is not None:
                return int(value)
        raise RuntimeError("LLaVA config exposes neither image_token_id nor image_token_index")

    def _llava_language_body(self) -> Any:
        candidate = self._llava_core().language_model
        visited: set[int] = set()
        for _ in range(3):
            if id(candidate) in visited:
                break
            visited.add(id(candidate))
            if hasattr(candidate, "layers") and hasattr(candidate, "norm"):
                return candidate
            nested = getattr(candidate, "model", None)
            if nested is None:
                break
            candidate = nested
        raise RuntimeError("Unsupported LLaVA language-model layout: decoder layers/norm not found")

    def _llava_lm_head(self) -> Any:
        assert self.model is not None
        direct = getattr(self.model, "lm_head", None)
        if direct is not None:
            return direct
        language_model = getattr(self._llava_core(), "language_model", None)
        nested = getattr(language_model, "lm_head", None)
        if nested is not None:
            return nested
        head = self.model.get_output_embeddings()
        if head is None:
            raise RuntimeError("LLaVA model exposes no output embedding / LM head")
        return head

    def _llava_packed_image_features(self, inputs: dict[str, Any]) -> list[torch.Tensor]:
        assert self.model is not None
        raw_output = self.model.get_image_features(
            pixel_values=inputs["pixel_values"],
            image_sizes=inputs["image_sizes"],
            vision_feature_layer=self.model.config.vision_feature_layer,
            vision_feature_select_strategy=self.model.config.vision_feature_select_strategy,
        )
        already_packed = False
        if (
            isinstance(raw_output, tuple)
            and len(raw_output) == 2
            and isinstance(raw_output[0], (list, tuple))
        ):
            raw_features = list(raw_output[0])
        elif isinstance(raw_output, (list, tuple)):
            raw_features = list(raw_output)
        else:
            from transformers.modeling_outputs import BaseModelOutputWithPooling

            if type(raw_output) is not BaseModelOutputWithPooling:
                raise RuntimeError(
                    f"Unsupported LLaVA get_image_features return type: {type(raw_output).__name__}"
                )
            pooler_output = getattr(raw_output, "pooler_output", None)
            if not isinstance(pooler_output, (list, tuple)) or not pooler_output:
                raise RuntimeError(
                    "Transformers BaseModelOutputWithPooling.pooler_output returned no packed LLaVA image features"
                )
            raw_features = list(pooler_output)
            already_packed = True

        dimensions = {int(feature.ndim) for feature in raw_features}
        if already_packed or dimensions == {2}:
            packed_features = raw_features
        elif dimensions == {3}:
            packer = getattr(self.model, "pack_image_features", None) or getattr(
                self._llava_core(), "pack_image_features", None
            )
            if packer is None:
                raise RuntimeError("LLaVA returned crop-wise features but exposes no pack_image_features")
            packed_output = packer(
                image_features=raw_features,
                image_sizes=inputs["image_sizes"],
                vision_feature_select_strategy=self.model.config.vision_feature_select_strategy,
                image_newline=self._llava_core().image_newline,
            )
            packed_lengths = None
            if isinstance(packed_output, tuple):
                packed_output, packed_lengths = packed_output
            if isinstance(packed_output, torch.Tensor):
                assert packed_lengths is not None
                lengths = [int(value) for value in packed_lengths]
                packed_features = list(torch.split(packed_output, lengths, dim=0))
            else:
                packed_features = list(packed_output)
        else:
            raise RuntimeError(
                f"LLaVA image features must be uniformly 2-D or 3-D, observed {sorted(dimensions)}"
            )
        return packed_features

    def _llava_image_segments(self, input_ids: torch.Tensor) -> list[torch.Tensor]:
        image_token_id = self._llava_image_token_id()
        image_positions = (input_ids[0] == image_token_id).nonzero(as_tuple=True)[0]
        if image_positions.numel() == 0:
            raise RuntimeError("No expanded image tokens found in LLaVA input_ids.")
        breaks = (image_positions[1:] - image_positions[:-1] != 1).nonzero(as_tuple=True)[0] + 1
        return list(torch.tensor_split(image_positions, breaks.cpu().tolist()))

    def _replace_image_segments_with_features(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        image_features: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.model is not None
        segments = self._llava_image_segments(input_ids)
        if len(segments) != len(image_features):
            raise RuntimeError(
                f"Image segment/feature mismatch: segments={len(segments)} features={len(image_features)}"
            )
        token_embeds = self.model.get_input_embeddings()(input_ids).to(image_features[0].dtype)
        embed_parts = []
        mask_parts = []
        cursor = 0
        for segment, features in zip(segments, image_features):
            if segment.numel() == 0:
                continue
            start = int(segment[0].item())
            end = int(segment[-1].item()) + 1
            embed_parts.append(token_embeds[:, cursor:start, :])
            mask_parts.append(attention_mask[:, cursor:start])
            features = features.to(input_ids.device, token_embeds.dtype).unsqueeze(0)
            embed_parts.append(features)
            mask_parts.append(
                torch.ones(1, features.shape[1], dtype=attention_mask.dtype, device=input_ids.device)
            )
            cursor = end
        embed_parts.append(token_embeds[:, cursor:, :])
        mask_parts.append(attention_mask[:, cursor:])
        return torch.cat(embed_parts, dim=1), torch.cat(mask_parts, dim=1)

    def _llava_fused_embeds(
        self,
        inputs: dict[str, Any],
        support_token_budget: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
        assert self.model is not None
        input_ids = inputs["input_ids"]
        image_token_id = self._llava_image_token_id()
        image_positions = (input_ids[0] == image_token_id).nonzero(as_tuple=True)[0]
        if image_positions.numel() == 0:
            raise RuntimeError("No expanded image tokens found in LLaVA input_ids.")

        with torch.inference_mode():
            image_features_list = self._llava_packed_image_features(inputs)
            feature_lens = [int(feat.shape[0]) for feat in image_features_list]
            image_features = torch.cat(image_features_list, dim=0).to(input_ids.device, self.model.dtype)
            if int(sum(feature_lens)) != int(image_positions.numel()):
                raise RuntimeError(
                    f"LLaVA image feature/token mismatch: features={sum(feature_lens)} tokens={image_positions.numel()}"
                )

            if support_token_budget > 0 and len(image_features_list) > 1:
                raw_feature_lens = list(feature_lens)
                compact_features = []
                for index, features in enumerate(image_features_list):
                    features = features.to(input_ids.device, self.model.dtype)
                    if index < len(image_features_list) - 1 and features.shape[0] > support_token_budget:
                        features = (
                            F.adaptive_avg_pool1d(
                                features.transpose(0, 1).unsqueeze(0),
                                support_token_budget,
                            )
                            .squeeze(0)
                            .transpose(0, 1)
                        )
                    compact_features.append(features)
                token_embeds, compact_attention = self._replace_image_segments_with_features(
                    input_ids,
                    inputs["attention_mask"],
                    compact_features,
                )
                compact_positions = []
                cumulative_shift = 0
                for segment, features in zip(self._llava_image_segments(input_ids), compact_features):
                    start = int(segment[0].item()) + cumulative_shift
                    compact_positions.append(
                        torch.arange(start, start + features.shape[0], device=input_ids.device)
                    )
                    cumulative_shift += int(features.shape[0]) - int(segment.numel())
                image_positions = torch.cat(compact_positions)
                feature_lens = [int(features.shape[0]) for features in compact_features]
                self._llava_support_compaction_stats = {
                    "support_token_budget": int(support_token_budget),
                    "num_support_images": len(image_features_list) - 1,
                    "raw_feature_lens": raw_feature_lens,
                    "compact_feature_lens": feature_lens,
                }
                inputs["attention_mask"] = compact_attention
            else:
                token_embeds = self.model.get_input_embeddings()(input_ids).to(image_features.dtype).clone()
                token_embeds[0, image_positions, :] = image_features
        return token_embeds, image_positions, feature_lens

    def _generate_llava_sla(
        self,
        inputs: dict[str, Any],
        max_new_tokens: int,
        sla_keep_ratio: float = 0.60,
        sla_pruning_layers: tuple[int, ...] = SLA_DEFAULT_PRUNING_LAYERS,
        sla_score_temperature: float = 0.07,
        sla_redundancy_midpoint: float = 0.5,
        sla_redundancy_scale: float = 5.0,
        sla_query_tokens: int = 30,
        save_pruning_masks: bool = False,
    ) -> str:
        assert self.processor is not None and self.model is not None
        input_ids = inputs["input_ids"]
        segments = self._llava_image_segments(input_ids)
        token_embeds, image_positions, feature_lens = self._llava_fused_embeds(
            inputs,
            support_token_budget=self.llava_support_token_budget,
        )
        attention_mask = inputs["attention_mask"]
        image_len = int(image_positions.numel())

        generated_ids: list[int] = []
        prompt_embeds = token_embeds
        prompt_attention = attention_mask
        final_stats: dict[str, Any] = {}
        eos_id = self.processor.tokenizer.eos_token_id
        generation_forward_calls = 0

        for _ in range(max_new_tokens):
            with torch.inference_mode():
                hidden_states, stats = self._llava_sla_forward(
                    inputs_embeds=prompt_embeds,
                    attention_mask=prompt_attention,
                    image_indices=image_positions,
                    sla_keep_ratio=sla_keep_ratio,
                    sla_pruning_layers=sla_pruning_layers,
                    sla_score_temperature=sla_score_temperature,
                    sla_redundancy_midpoint=sla_redundancy_midpoint,
                    sla_redundancy_scale=sla_redundancy_scale,
                    sla_query_tokens=sla_query_tokens,
                    save_pruning_masks=save_pruning_masks,
                )
                generation_forward_calls += 1
                final_stats = stats
                logits = self._llava_lm_head()(hidden_states[:, -1, :])
                next_token = int(torch.argmax(logits, dim=-1).item())
            if next_token == eos_id and not generated_ids:
                ranked = torch.topk(logits[0].float(), k=min(10, logits.shape[-1])).indices.tolist()
                next_token = next((int(token_id) for token_id in ranked if int(token_id) != eos_id), next_token)
            if next_token == eos_id:
                break
            generated_ids.append(next_token)
            next_ids = torch.tensor([[next_token]], dtype=input_ids.dtype, device=input_ids.device)
            next_embed = self.model.get_input_embeddings()(next_ids).to(prompt_embeds.dtype)
            prompt_embeds = torch.cat((prompt_embeds, next_embed), dim=1)
            prompt_attention = torch.cat(
                (
                    prompt_attention,
                    torch.ones(1, 1, dtype=prompt_attention.dtype, device=prompt_attention.device),
                ),
                dim=1,
            )

        if not final_stats and "stats" in locals():
            final_stats = stats
        final_image_tokens = int(final_stats.get("final_image_tokens", image_len))
        self.last_pruning_stats = {
            "method": "sla",
            "cache_mode": "no_cache_recompute",
            "multi_image_segments": int(len(segments)),
            "original_image_tokens": image_len,
            "kept_image_tokens": final_image_tokens,
            "original_sequence_tokens": int(token_embeds.shape[1]),
            "compact_sequence_tokens": int(final_stats.get("final_sequence_tokens", input_ids.shape[1])),
            "keep_ratio_actual": round(final_image_tokens / image_len, 6) if image_len else 0.0,
            "keep_ratio_requested": float(sla_keep_ratio),
            "original_feature_lens": list(feature_lens),
            "support_compaction": dict(self._llava_support_compaction_stats),
            **final_stats,
            "prompt_tokens": int(token_embeds.shape[1]),
            "generation_forward_calls": generation_forward_calls,
        }
        if not generated_ids:
            return ""
        return self.processor.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    def _llava_sla_forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        image_indices: torch.Tensor,
        sla_keep_ratio: float = 0.60,
        sla_pruning_layers: tuple[int, ...] = SLA_DEFAULT_PRUNING_LAYERS,
        sla_score_temperature: float = 0.07,
        sla_redundancy_midpoint: float = 0.5,
        sla_redundancy_scale: float = 5.0,
        sla_query_tokens: int = 30,
        save_pruning_masks: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        lm = self._llava_language_body()
        hidden_states = inputs_embeds
        position_ids = attention_mask.long().cumsum(-1) - 1
        position_ids.masked_fill_(attention_mask == 0, 1)
        current_attention = attention_mask
        current_image_indices = image_indices.to(hidden_states.device)
        visual_original_indices = torch.arange(
            current_image_indices.numel(),
            dtype=torch.long,
            device=hidden_states.device,
        )
        origin_image_len = int(current_image_indices.numel())
        layer_stats: list[dict[str, Any]] = []
        sla_cumulative_retention = 1.0
        active_sla_layers = tuple(layer for layer in sla_pruning_layers if 0 <= layer < len(lm.layers))

        for layer_idx, decoder_layer in enumerate(lm.layers):
            use_native_causal = bool(current_attention.bool().all().item())
            causal_mask = (
                None
                if use_native_causal
                else llama_causal_mask(lm, hidden_states, current_attention, position_ids)
            )
            position_embeddings = lm.rotary_emb(hidden_states, position_ids)
            hidden_states, llama_attn_state = llama_decoder_layer_with_qk(
                decoder_layer=decoder_layer,
                hidden_states=hidden_states,
                attention_mask_4d=causal_mask,
                position_embeddings=position_embeddings,
            )
            if sla_keep_ratio < 1.0 and layer_idx in active_sla_layers and current_image_indices.numel() > 0:
                stage_idx = active_sla_layers.index(layer_idx) + 1
                query_indices = sla_query_indices(
                    hidden_states.shape[1],
                    current_image_indices,
                    sla_query_tokens,
                    hidden_states.device,
                )
                scores = qk_cosine_importance(
                    llama_attn_state["query_states"],
                    llama_attn_state["key_states"],
                    query_indices,
                    current_image_indices,
                )
                (
                    hidden_states,
                    position_ids,
                    current_attention,
                    current_image_indices,
                    visual_original_indices,
                    sla_cumulative_retention,
                    stat,
                ) = apply_sla_layer_pruning(
                    hidden_states=hidden_states,
                    attention_mask_2d=current_attention,
                    position_ids=position_ids,
                    image_indices=current_image_indices,
                    visual_original_indices=visual_original_indices,
                    scores=scores,
                    layer_idx=layer_idx,
                    stage_idx=stage_idx,
                    num_stages=len(active_sla_layers),
                    origin_image_len=origin_image_len,
                    target_keep_ratio=sla_keep_ratio,
                    cumulative_retention=sla_cumulative_retention,
                    score_temperature=sla_score_temperature,
                    redundancy_midpoint=sla_redundancy_midpoint,
                    redundancy_scale=sla_redundancy_scale,
                    save_token_indices=save_pruning_masks,
                )
                layer_stats.append(stat)

        hidden_states = lm.norm(hidden_states)
        return hidden_states, {
            "decoder_pruning": "sla_dynamic_qk_cascade",
            "sla_pruning_layers": list(active_sla_layers),
            "sla_score_temperature": float(sla_score_temperature),
            "sla_redundancy_midpoint": float(sla_redundancy_midpoint),
            "sla_redundancy_scale": float(sla_redundancy_scale),
            "sla_query_tokens": int(sla_query_tokens),
            "retained_original_indices": (
                visual_original_indices.detach().cpu().tolist() if save_pruning_masks else None
            ),
            "final_image_tokens": int(current_image_indices.numel()),
            "final_sequence_tokens": int(hidden_states.shape[1]),
            "layer_stats": layer_stats,
        }
