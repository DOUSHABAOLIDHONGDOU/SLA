import unittest
from types import SimpleNamespace

import torch

from sla import (
    DEFAULT_MODEL_TAU,
    HFMultimodalRunner,
    SLAConfig,
    SLA_DEFAULT_PRUNING_LAYERS,
    SUPPORTED_MODELS,
    apply_sla_layer_pruning,
    compute_uncertainty_from_scores,
    decide_route,
    qk_cosine_importance,
    qwen_apply_sla_layer_pruning,
    sla_query_indices,
    validate_model_name,
)


class SLACoreTest(unittest.TestCase):
    def test_strict_two_model_scope_and_tau_defaults(self):
        self.assertEqual(SUPPORTED_MODELS, ("llava_next", "qwen3vl"))
        self.assertEqual(DEFAULT_MODEL_TAU, {"llava_next": 0.02, "qwen3vl": 0.015})
        self.assertEqual(SLAConfig(model="llava_next").effective_tau, 0.02)
        self.assertEqual(SLAConfig(model="qwen3vl").effective_tau, 0.015)
        for excluded in ("unsupported_vlm", "other_8b"):
            with self.assertRaises(ValueError):
                validate_model_name(excluded)

    def test_uncertainty_and_fast_slow_routing(self):
        peaked = torch.tensor([[-20.0, 20.0, -20.0, -20.0]])
        uniform = torch.zeros((1, 4))

        low_u = compute_uncertainty_from_scores([peaked, peaked], vocab_size=4)
        high_u = compute_uncertainty_from_scores([uniform, uniform], vocab_size=4)

        self.assertLess(low_u["predictive_entropy"], 0.001)
        self.assertAlmostEqual(high_u["predictive_entropy"], 1.0, places=4)

        fast_decision = decide_route(low_u["predictive_entropy"], tau=0.015, fast_prediction="<think>x</think> B")
        slow_decision = decide_route(high_u["predictive_entropy"], tau=0.02, fast_prediction="B")
        self.assertEqual(fast_decision.route, "fast")
        self.assertEqual(fast_decision.fast_prediction, "B")
        self.assertEqual(slow_decision.route, "slow")

    def test_cascaded_layer_pruning_reaches_exact_final_keep_ratio(self):
        torch.manual_seed(0)
        seq_len = 30
        image_indices = torch.arange(4, 24, dtype=torch.long)  # 20 visual tokens
        hidden = torch.randn(1, seq_len, 16)
        attn_mask = torch.ones(1, seq_len, dtype=torch.long)
        pos_ids = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)
        orig_vis = torch.arange(image_indices.numel(), dtype=torch.long)

        origin_len = int(image_indices.numel())
        cumulative = 1.0
        num_stages = len(SLA_DEFAULT_PRUNING_LAYERS)
        for stage_idx, layer_idx in enumerate(SLA_DEFAULT_PRUNING_LAYERS, start=1):
            q_states = torch.randn(1, 2, hidden.shape[1], 8)
            k_states = torch.randn(1, 2, hidden.shape[1], 8)
            q_idx = sla_query_indices(hidden.shape[1], image_indices, 6, hidden.device)
            scores = qk_cosine_importance(q_states, k_states, q_idx, image_indices)
            (
                hidden,
                pos_ids,
                attn_mask,
                image_indices,
                orig_vis,
                cumulative,
                stat,
            ) = apply_sla_layer_pruning(
                hidden_states=hidden,
                attention_mask_2d=attn_mask,
                position_ids=pos_ids,
                image_indices=image_indices,
                visual_original_indices=orig_vis,
                scores=scores,
                layer_idx=layer_idx,
                stage_idx=stage_idx,
                num_stages=num_stages,
                origin_image_len=origin_len,
                target_keep_ratio=0.60,
                cumulative_retention=cumulative,
                score_temperature=0.07,
                redundancy_midpoint=0.5,
                redundancy_scale=5.0,
            )
            self.assertGreaterEqual(stat["before_image_tokens"], stat["after_image_tokens"])

        self.assertEqual(int(image_indices.numel()), 12)  # 20 * 0.60 = 12
        self.assertEqual(hidden.shape[1], 10 + 12)

    def test_qwen_mrope_pruning_keeps_3d_position_ids_and_visual_mask_in_sync(self):
        seq_len = 14
        image_indices = torch.tensor([2, 3, 4, 5, 6, 7, 8, 9, 10, 11], dtype=torch.long)
        hidden = torch.randn(1, seq_len, 8)
        attn_mask = torch.ones(1, seq_len, dtype=torch.long)
        pos_ids_3d = torch.arange(seq_len, dtype=torch.long).view(1, 1, seq_len).repeat(3, 1, 1)
        vis_mask = torch.zeros(1, seq_len, dtype=torch.bool)
        vis_mask[0, image_indices] = True
        orig_vis = torch.arange(image_indices.numel(), dtype=torch.long)
        scores = torch.linspace(0.1, 1.0, steps=image_indices.numel())

        (
            hidden_out,
            pos_out,
            attn_out,
            img_idx_out,
            vis_mask_out,
            orig_vis_out,
            _,
            _,
        ) = qwen_apply_sla_layer_pruning(
            hidden_states=hidden,
            attention_mask_2d=attn_mask,
            position_ids=pos_ids_3d,
            visual_pos_mask=vis_mask,
            image_indices=image_indices,
            visual_original_indices=orig_vis,
            scores=scores,
            layer_idx=25,
            stage_idx=1,
            num_stages=1,
            origin_image_len=10,
            target_keep_ratio=0.60,
            cumulative_retention=1.0,
            score_temperature=0.07,
            redundancy_midpoint=0.5,
            redundancy_scale=5.0,
        )
        self.assertEqual(int(img_idx_out.numel()), 6)
        self.assertEqual(pos_out.shape, (3, 1, hidden_out.shape[1]))
        self.assertEqual(attn_out.shape, (1, hidden_out.shape[1]))
        self.assertEqual(int(vis_mask_out.sum().item()), int(orig_vis_out.numel()))

    def test_qwen_processor_kwargs_fast_and_legacy_modes(self):
        runner = HFMultimodalRunner(
            "qwen3vl",
            device="cpu",
            dtype="bf16",
            qwen_min_image_tokens=576,
            qwen_max_image_tokens=1280,
        )
        runner.processor = SimpleNamespace(
            image_processor=SimpleNamespace(
                patch_size=16,
                merge_size=2,
                size={"shortest_edge": 65536, "longest_edge": 16777216},
            )
        )
        self.assertEqual(
            runner._qwen_processor_kwargs(),
            {"size": {"shortest_edge": 576 * 1024, "longest_edge": 1280 * 1024}},
        )

        runner.processor = SimpleNamespace(
            image_processor=SimpleNamespace(patch_size=14, merge_size=2, size=None)
        )
        self.assertEqual(
            runner._qwen_processor_kwargs(),
            {"min_pixels": 576 * 784, "max_pixels": 1280 * 784},
        )


if __name__ == "__main__":
    unittest.main()
