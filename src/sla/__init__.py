"""SLA: Sample-and-Layer Adaptive Acceleration for Multimodal In-Context Learning."""

from .config import (
    DEFAULT_MODEL_TAU,
    MODEL_DISPLAY_NAMES,
    SLA_DEFAULT_PRUNING_LAYERS,
    SLA_SELECTION_STRATEGIES,
    SUPPORTED_MODELS,
    SLAConfig,
    resolve_model_path,
    validate_model_name,
)
from .pruning import (
    apply_sla_layer_pruning,
    qk_attention_importance,
    qk_cosine_importance,
    qwen_apply_sla_layer_pruning,
    select_sla_token_indices,
    sla_layer_budget,
    sla_query_indices,
    sla_selection_scores,
)
from .routing import (
    RoutingDecision,
    compute_uncertainty_from_scores,
    decide_route,
    strip_thinking,
)
from .runner import HFMultimodalRunner

__version__ = "0.2.0"

__all__ = [
    "DEFAULT_MODEL_TAU",
    "HFMultimodalRunner",
    "MODEL_DISPLAY_NAMES",
    "RoutingDecision",
    "SLAConfig",
    "SLA_DEFAULT_PRUNING_LAYERS",
    "SLA_SELECTION_STRATEGIES",
    "SUPPORTED_MODELS",
    "apply_sla_layer_pruning",
    "compute_uncertainty_from_scores",
    "decide_route",
    "qk_attention_importance",
    "qk_cosine_importance",
    "qwen_apply_sla_layer_pruning",
    "resolve_model_path",
    "select_sla_token_indices",
    "sla_layer_budget",
    "sla_query_indices",
    "sla_selection_scores",
    "strip_thinking",
    "validate_model_name",
]
