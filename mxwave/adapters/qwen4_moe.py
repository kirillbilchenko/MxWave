"""Qwen4-MoE fused routed-expert layout adapter."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from ..expert_ir import ExpertQuantizationLayout
from ..shard import TensorInfo
from .qwen3_5_moe import build_fused_expert_layout

POLICY_NAME = "qwen4-moe-routed-experts"
_ARCHITECTURE = "Qwen4MoeForConditionalGeneration"
_TEXT_MODEL_TYPE = "qwen4_moe_text"
# The MTP head stores its own fused expert bank. It is kept in source precision,
# like the rest of the MTP module, and is excluded from the quantization targets.
_MTP_STACK = "mtp.layers"

__all__ = ["POLICY_NAME", "build_expert_layout", "matches"]


def matches(config: Mapping[str, object]) -> bool:
    """Return whether ``config`` declares the supported Qwen4-MoE family."""
    architectures = config.get("architectures")
    text_config = config.get("text_config")
    return (
        config.get("model_type") == "qwen4_moe"
        and isinstance(architectures, list)
        and _ARCHITECTURE in architectures
        and isinstance(text_config, Mapping)
        and text_config.get("model_type") == _TEXT_MODEL_TYPE
    )


def build_expert_layout(
    config: Mapping[str, object],
    tensor_infos: Iterable[TensorInfo],
) -> ExpertQuantizationLayout:
    """Build the routed-expert layout for Qwen4-MoE from config and tensor headers.

    Qwen4-MoE uses the same fused bank layout as Qwen3.5-MoE: ``gate_up_proj``
    stores the gate rows before the up rows. Only the decoder's routed experts
    are targeted; the MTP head, vision tower, hyper-connections and n-gram
    embedding tables stay in source precision.
    """
    if not matches(config):
        raise ValueError("Qwen4-MoE adapter received an incompatible model config")
    return build_fused_expert_layout(
        config,
        tensor_infos,
        architecture=_TEXT_MODEL_TYPE,
        policy_name=POLICY_NAME,
        ignored_patterns=(r"re:.*mtp.*", r"re:.*hyper.*", r"re:.*visual.*"),
        unquantized_stacks=frozenset({_MTP_STACK}),
    )
