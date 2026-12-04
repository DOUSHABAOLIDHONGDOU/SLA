"""Sample-level zero-shot uncertainty estimation and Fast/Slow routing."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn.functional as F


def strip_thinking(text: str) -> str:
    """Strip chain-of-thought wrapper tags if present."""
    if "</think>" in text:
        text = text.split("</think>")[-1]
    return text.strip()


@dataclass(frozen=True)
class RoutingDecision:
    """Sample-level SLA routing outcome."""

    route: str
    uncertainty: float
    tau: float
    fast_prediction: str


def compute_uncertainty_from_scores(
    scores: Sequence[torch.Tensor],
    vocab_size: int,
) -> dict[str, Any]:
    """Compute normalized predictive entropy and auxiliary confidence signals from decoding logits."""
    if vocab_size <= 1:
        raise ValueError(f"vocab_size must be > 1, got {vocab_size}")

    entropies: list[float] = []
    max_prob_uncertainties: list[float] = []
    margin_uncertainties: list[float] = []
    energies: list[float] = []
    token_ids: list[int] = []
    log_vocab = math.log(vocab_size)

    for step_score in scores:
        logits = step_score.float()
        probs = F.softmax(logits, dim=-1)
        entropy = -(probs * torch.log(probs + 1e-10)).sum(dim=-1)
        entropies.append(float((entropy / log_vocab).item()))

        top2 = probs.topk(k=min(2, probs.shape[-1]), dim=-1).values
        max_prob_uncertainties.append(float((1.0 - top2[:, 0]).item()))
        if top2.shape[-1] > 1:
            margin_uncertainties.append(float((1.0 - (top2[:, 0] - top2[:, 1])).item()))
        else:
            margin_uncertainties.append(0.0)
        energies.append(float((-torch.logsumexp(logits, dim=-1)).item()))
        token_ids.append(int(step_score.argmax(dim=-1).item()))

    def _mean(values: list[float], fallback: float) -> float:
        return sum(values) / len(values) if values else fallback

    return {
        "predictive_entropy": _mean(entropies, 1.0),
        "maximum_probability": _mean(max_prob_uncertainties, 1.0),
        "probability_margin": _mean(margin_uncertainties, 1.0),
        "energy": _mean(energies, 0.0),
        "token_ids": token_ids,
        "num_tokens": len(token_ids),
    }


def decide_route(uncertainty: float, tau: float, fast_prediction: str) -> RoutingDecision:
    """Route easy samples (U(q) < tau) to the 0-shot Fast path, and hard samples to the M-ICL Slow path."""
    route = "fast" if uncertainty < tau else "slow"
    return RoutingDecision(
        route=route,
        uncertainty=float(uncertainty),
        tau=float(tau),
        fast_prediction=strip_thinking(fast_prediction),
    )
