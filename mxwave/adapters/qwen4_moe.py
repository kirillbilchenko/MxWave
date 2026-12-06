"""Qwen4-MoE fused routed-expert layout adapter."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from ..expert_ir import ExpertQuantizationLayout
from ..shard import TensorInfo
from .qwen3_5_moe import build_fused_expert_layout

POLICY_NAME = "qwen4-moe-routed-experts"
_ARCHITECTURE = "Qwen4MoeForConditionalGeneration"
_TEXT_MODEL_TYPE = "qwen4_moe_text"
# The MTP head stores its own fused expert bank. The routed-expert converter keeps
# it in source precision; ``mxwave-compose mxfp4-experts --preset qwen4-mtp-experts``
# can convert it afterwards.
_MTP_STACK = "mtp.layers"

_LAYER = r"model\.language_model\.layers\.\d+\."
_MODULE_LAYER = r"(?:model\.)?language_model(?:\.model)?\.layers\.\d+\."
_FP8_PROJECTIONS = (
    r"linear_attn\.(?:in_proj_qkv|in_proj_z|out_proj)",
    r"self_attn\.(?:q_proj|k_proj|v_proj|o_proj)",
    r"mlp\.shared_expert\.(?:gate_proj|up_proj|down_proj)",
)
# Linear layers read on every decode step that FP8 can serve without custom
# kernels. Every member of vLLM's fused qkv_proj, in_proj_qkvz and gate_up_proj
# groups is included so each fused module has a single scheme. Routers, the QSA
# indexer and in_proj_a/b stay BF16; the LM head, the hyper-connections and the
# MTP layer have their own presets below.
FP8_LINEAR_WEIGHT_PATTERNS = tuple(rf"{_LAYER}{p}\.weight" for p in _FP8_PROJECTIONS)
FP8_LINEAR_MODULE_PATTERNS = tuple(f"^{_MODULE_LAYER}{p}$" for p in _FP8_PROJECTIONS)
# The output head is read in full twice per MTP step: once for the target and
# once for the drafter, which shares the target's head after loading. FP8 halves
# both reads, but vLLM must pass its quantization config to the drafter's
# ParallelLMHead too, or the FP8 checkpoint fails to load.
FP8_LM_HEAD_WEIGHT_PATTERNS = (r"lm_head\.weight",)
FP8_LM_HEAD_MODULE_PATTERNS = (r"^(?:.*\.)?lm_head$",)
# The MTP drafter layer (full attention + MoE) runs once per decode step. Its
# checkpoint names start with "mtp."; vLLM names the drafter's modules "model.",
# so module patterns accept both prefixes. The fc projections, router, indexer
# and hyper-connections stay BF16, matching the decoder layers.
_MTP_LAYER = r"mtp\.layers\.\d+\."
_MTP_MODULE_LAYER = r"(?:mtp|model)\.layers\.\d+\."
_MTP_FP8_PROJECTIONS = (
    r"self_attn\.(?:q_proj|k_proj|v_proj|o_proj)",
    r"mlp\.shared_expert\.(?:gate_proj|up_proj|down_proj)",
)
FP8_MTP_WEIGHT_PATTERNS = tuple(rf"{_MTP_LAYER}{p}\.weight" for p in _MTP_FP8_PROJECTIONS)
FP8_MTP_MODULE_PATTERNS = tuple(f"^{_MTP_MODULE_LAYER}{p}$" for p in _MTP_FP8_PROJECTIONS)
MTP_EXPERT_BANK_PATTERNS = (rf"{_MTP_LAYER}mlp\.experts\.(?:gate_up_proj|down_proj)",)
MTP_EXPERT_TARGET_PATTERNS = (
    rf"^{_MTP_MODULE_LAYER}mlp\.experts\.\d+\.(?:gate_proj|up_proj|down_proj)$",
)
# Hyper-connection mixing projections (input_mix_weight_up, and input_mix_weight_down
# + block_inject_weight, which vLLM merges into one module) are read twice per
# decoder layer per decode step. With channel-wise FP8 weights, vLLM's Qwen4
# GatedResidual runs them through FP8 weight-only HC kernels. Module patterns
# match checkpoint names and vLLM's names for the decoder ("model.layers.") and
# the MTP drafter. The final hyper_connection_mixer stays BF16.
_HC_PROJECTIONS = (
    r"(?:attn|mlp)_hyper_connection\.(?:input_mix_weight_up|input_mix_weight_down"
    r"|block_inject_weight)"
)
FP8_HC_WEIGHT_PATTERNS = (
    rf"(?:model\.language_model|mtp)\.layers\.\d+\.{_HC_PROJECTIONS}\.weight",
)
FP8_HC_MODULE_PATTERNS = (rf"^(?:{_MODULE_LAYER}|{_MTP_MODULE_LAYER}){_HC_PROJECTIONS}$",)
# Qwen's official FP8 checkpoint stores the n-gram (PLE) table as 128 FP8 shards
# plus one per-table scale; vLLM selects that layout from ple_embedding_dtype.
PLE_TABLE_PATTERNS = (r".*\.ple\.ple_embedding\.ngram_embedding\..*",)
PLE_FP8_TEXT_CONFIG = {"ple_embedding_dtype": "float8_e4m3fn"}

__all__ = [
    "FP8_HC_MODULE_PATTERNS",
    "FP8_HC_WEIGHT_PATTERNS",
    "FP8_LINEAR_MODULE_PATTERNS",
    "FP8_LINEAR_WEIGHT_PATTERNS",
    "FP8_LM_HEAD_MODULE_PATTERNS",
    "FP8_LM_HEAD_WEIGHT_PATTERNS",
    "FP8_MTP_MODULE_PATTERNS",
    "FP8_MTP_WEIGHT_PATTERNS",
    "MTP_EXPERT_BANK_PATTERNS",
    "MTP_EXPERT_TARGET_PATTERNS",
    "PLE_FP8_TEXT_CONFIG",
    "PLE_TABLE_PATTERNS",
    "POLICY_NAME",
    "build_expert_layout",
    "matches",
]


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
