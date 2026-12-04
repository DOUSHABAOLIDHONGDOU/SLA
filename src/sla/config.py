"""Core SLA configuration and model definitions."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

SUPPORTED_MODELS: tuple[str, ...] = ("llava_next", "qwen3vl")

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "llava_next": "LLaVA-NeXT-8B",
    "qwen3vl": "Qwen3-VL-8B-Instruct",
}

MODEL_ENV_VARS: dict[str, str] = {
    "llava_next": "SLA_LLAVA_NEXT_MODEL",
    "qwen3vl": "SLA_QWEN3VL_MODEL",
}

MODEL_LOCAL_DIRS: dict[str, str] = {
    "llava_next": "llama3-llava-next-8b-hf",
    "qwen3vl": "Qwen3-VL-8B-Instruct",
}

MODEL_HF_REPOS: dict[str, str] = {
    "llava_next": "llava-hf/llama3-llava-next-8b-hf",
    "qwen3vl": "Qwen/Qwen3-VL-8B-Instruct",
}

# Paper Section 5.1 calibrated routing thresholds (tau)
DEFAULT_MODEL_TAU: dict[str, float] = {
    "llava_next": 0.02,
    "qwen3vl": 0.015,
}

SLA_DEFAULT_PRUNING_LAYERS: tuple[int, ...] = (5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25)
SLA_SELECTION_STRATEGIES: tuple[str, ...] = (
    "semantic_top",
    "semantic_bottom",
    "attention_top",
    "attention_bottom",
)


def validate_model_name(model_name: str) -> str:
    if model_name not in SUPPORTED_MODELS:
        supported = ", ".join(SUPPORTED_MODELS)
        raise ValueError(f"Unsupported model {model_name!r}. Supported models: {supported}")
    return model_name


def resolve_model_path(
    model_name: str,
    explicit_path: str | None = None,
    project_root: Path | None = None,
) -> str:
    """Resolve model checkpoint path from CLI flag, environment variable, local models/, or HF repo ID."""
    validate_model_name(model_name)
    if explicit_path:
        return str(Path(explicit_path).expanduser())
    env_value = os.environ.get(MODEL_ENV_VARS[model_name])
    if env_value:
        return str(Path(env_value).expanduser())
    root = project_root or Path(__file__).resolve().parents[2]
    local_candidate = root / "models" / MODEL_LOCAL_DIRS[model_name]
    if local_candidate.exists():
        return str(local_candidate)
    return MODEL_HF_REPOS[model_name]


@dataclass(frozen=True)
class SLAConfig:
    """Hyperparameters for Sample-and-Layer Adaptive Acceleration (SLA)."""

    model: str = "qwen3vl"
    tau: float | None = None
    uncertainty_tokens: int = 5
    num_shots: int = 4
    keep_ratio: float = 0.60
    pruning_layers: tuple[int, ...] = SLA_DEFAULT_PRUNING_LAYERS
    score_temperature: float = 0.07
    redundancy_midpoint: float = 0.5
    redundancy_scale: float = 5.0
    query_tokens: int = 30
    selection: str = "semantic_top"

    def __post_init__(self) -> None:
        validate_model_name(self.model)
        if not (0.0 < self.keep_ratio <= 1.0):
            raise ValueError(f"keep_ratio must be in (0, 1], got {self.keep_ratio}")
        if self.uncertainty_tokens < 1:
            raise ValueError("uncertainty_tokens must be >= 1")
        if self.num_shots < 0:
            raise ValueError("num_shots must be >= 0")
        if self.selection not in SLA_SELECTION_STRATEGIES:
            raise ValueError(f"Unsupported selection strategy: {self.selection!r}")

    @property
    def effective_tau(self) -> float:
        if self.tau is not None:
            return float(self.tau)
        return DEFAULT_MODEL_TAU[self.model]
