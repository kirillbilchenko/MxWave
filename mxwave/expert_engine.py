"""Bounded, adapter-driven MXFP4 emission for fused MoE expert banks.

This engine is intentionally separate from the calibrated dense converter. It
supports one narrow contract: unfold validated routed-expert banks, quantize
each logical two-dimensional matrix with memoryless RTN or unweighted MSE scale
search, and preserve all other tensors in their source representation.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Iterator
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Literal, cast

import torch
from safetensors import safe_open

from . import __version__
from .activation_stats import (
    ExpertActivationStats,
    open_expert_activation_stats,
)
from .adapters import resolve_expert_layout
from .checkpoint import (
    _INTEGRITY_SIDECAR_FILENAME,
    DEFAULT_TENSOR_CHUNK_MAX_ELEMENTS,
    _canonical_sha256,
    _commit_shard,
    _prepare_integrity_records,
    _prepare_run_marker,
    _ShardIntegrityRecord,
    _source_checkpoint_identity,
    _validate_output_path,
    _validate_resumed_shard_integrity,
    iter_quantized_row_chunks,
    locked_output_directory,
    tensor_chunk_rows,
)
from .core import QUANTIZATION_REVISION, QuantizationMethod, dequant_mxfp4, quantize_mxfp4
from .expert_ir import ExpertQuantizationLayout, LogicalExpertMatrix
from .format import InputFormat, detect_input_format, load_config_json
from .incremental_safetensors import IncrementalSafeTensorsWriter, source_data_start
from .output import assemble_output_dir, verify_emitted_config
from .shard import (
    ShardFile,
    TensorInfo,
    discover_shards,
    read_tensor,
    shard_tensor_info,
    tensor_payload_sha256,
)
from .verify import sqnr

__all__ = [
    "ExpertQuantizationConfig",
    "ExpertQuantizationPlan",
    "ExpertQuantizationUnit",
    "PlannedExpertSource",
    "emit_expert_unit",
    "plan_expert_model",
    "quantize_expert_model",
]

_DEFAULT_HOST_TENSOR_CAP_BYTES = 1024**3
_DEFAULT_MSE_SCALE_PERCENTILE = 99.5
_DEFAULT_MSE_CLIP_DEPTH = 4
_DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}
UnitKind = Literal["expert-bank", "passthrough"]
TensorSpec = tuple[tuple[int, ...], str]


@dataclass
class ExpertQuantizationConfig:
    """Options for the experimental routed-expert converter."""

    model_dir: str | Path = ""
    output_dir: str | Path = ""
    device: torch.device | str = "cuda"
    method: QuantizationMethod = "rtn"
    scale_percentile: float = _DEFAULT_MSE_SCALE_PERCENTILE
    mse_clip_depth: int = _DEFAULT_MSE_CLIP_DEPTH
    tensor_row_chunk_size: int = 2048
    tensor_chunk_max_elements: int = DEFAULT_TENSOR_CHUNK_MAX_ELEMENTS
    host_tensor_cap_bytes: int = _DEFAULT_HOST_TENSOR_CAP_BYTES
    resume: bool = False
    verify_sqnr: bool = False
    sqnr_rows: int = 16
    source_repository: str | None = None
    source_revision: str | None = None
    activation_stats: str | Path | None = None
    verbose: bool = True


@dataclass(frozen=True)
class PlannedExpertSource:
    """One source tensor and its exact emitted representation."""

    info: TensorInfo
    shard_name: str
    logical_matrices: tuple[LogicalExpertMatrix, ...] = ()

    @property
    def is_expert_bank(self) -> bool:
        """Return whether this source tensor is unfolded and quantized."""
        return bool(self.logical_matrices)

    def output_specs(self) -> dict[str, TensorSpec]:
        """Return all emitted keys, shapes, and safetensors dtypes."""
        if not self.is_expert_bank:
            return {self.info.name: (self.info.shape, self.info.dtype)}
        result: dict[str, TensorSpec] = {}
        for matrix in self.logical_matrices:
            for spec in matrix.output_specs():
                if spec.name in result:
                    raise ValueError(f"Repeated expert output tensor: {spec.name}")
                result[spec.name] = (spec.shape, spec.dtype)
        return result

    @property
    def projected_data_bytes(self) -> int:
        """Return emitted tensor-data bytes for this source tensor."""
        if not self.is_expert_bank:
            return _tensor_data_bytes(self.info)
        return sum(
            math.prod(shape) * _dtype_bytes(dtype) for shape, dtype in self.output_specs().values()
        )


@dataclass(frozen=True)
class ExpertQuantizationUnit:
    """One independently resumable, cap-bounded output safetensors shard."""

    filename: str
    kind: UnitKind
    sources: tuple[PlannedExpertSource, ...]
    projected_data_bytes: int

    def __post_init__(self) -> None:
        """Validate unit identity and source grouping."""
        if not self.filename.endswith(".safetensors"):
            raise ValueError(f"Invalid output shard filename: {self.filename}")
        if not self.sources or self.projected_data_bytes <= 0:
            raise ValueError("An emission unit must contain source tensor data")
        selected = sum(source.is_expert_bank for source in self.sources)
        if self.kind == "expert-bank" and (len(self.sources) != 1 or selected != 1):
            raise ValueError("An expert-bank unit must contain exactly one fused bank")
        if self.kind == "passthrough" and selected:
            raise ValueError("A passthrough unit cannot contain a selected expert bank")

    def expected_specs(self) -> dict[str, TensorSpec]:
        """Return the exact output contract for this shard."""
        result: dict[str, TensorSpec] = {}
        for source in self.sources:
            for name, spec in source.output_specs().items():
                if name in result:
                    raise ValueError(f"Repeated output tensor in {self.filename}: {name}")
                result[name] = spec
        return result


@dataclass(frozen=True)
class ExpertQuantizationPlan:
    """Header-only, exact-coverage plan for expert-only MXFP4 emission."""

    input_format: InputFormat
    layout: ExpertQuantizationLayout
    shards: tuple[ShardFile, ...]
    tensors: tuple[PlannedExpertSource, ...]
    units: tuple[ExpertQuantizationUnit, ...]
    source_data_bytes: int
    projected_output_data_bytes: int
    host_tensor_cap_bytes: int
    method: QuantizationMethod
    scale_percentile: float
    mse_clip_depth: int
    activation_stats: ExpertActivationStats | None = None

    @property
    def target_modules(self) -> list[str]:
        """Return concrete routed-expert modules selected for MXFP4."""
        return sorted(
            matrix.output_module for source in self.tensors for matrix in source.logical_matrices
        )

    @property
    def real_modules(self) -> list[str]:
        """Return every runtime weighted module after bank unfolding."""
        passthrough = {
            source.info.name.removesuffix(".weight")
            for source in self.tensors
            if not source.is_expert_bank and source.info.name.endswith(".weight")
        }
        return sorted(passthrough.union(self.target_modules))

    @property
    def ignored_modules(self) -> list[str]:
        """Return concrete weighted modules intentionally left unquantized."""
        return sorted(set(self.real_modules).difference(self.target_modules))

    @property
    def config_target_patterns(self) -> list[str]:
        """Return adapter-declared selectors for validated runtime experts."""
        return list(self.layout.target_patterns)

    @property
    def config_ignored_patterns(self) -> list[str]:
        """Return concrete passthrough modules plus adapter-declared ignores."""
        return [*self.ignored_modules, *self.layout.ignored_patterns]

    @property
    def emitted_tensor_count(self) -> int:
        """Return the exact number of tensors in the output checkpoint."""
        return sum(len(unit.expected_specs()) for unit in self.units)

    @property
    def maximum_unit_bytes(self) -> int:
        """Return the largest planned resident tensor payload."""
        return max(unit.projected_data_bytes for unit in self.units)

    def summary(self) -> dict[str, Any]:
        """Return a compact JSON-serializable conversion summary."""
        passthrough_count = sum(not tensor.is_expert_bank for tensor in self.tensors)
        if self.method == "rtn":
            policy_description = "adapter-validated routed experts only; RTN baseline"
        elif self.activation_stats is not None:
            policy_description = (
                "adapter-validated routed experts only; activation-weighted (gamma) "
                "MSE scale-search candidate"
            )
        else:
            policy_description = (
                "adapter-validated routed experts only; unweighted-MSE scale-search candidate"
            )
        summary: dict[str, Any] = {
            "input_format": self.input_format.kind,
            "policy": self.layout.policy_name,
            "policy_description": policy_description,
            "method": _method_label(self.method, self.activation_stats),
            "source_shards": len(self.shards),
            "output_shards": len(self.units),
            "source_tensors": len(self.tensors),
            "target_source_banks": self.layout.source_bank_count,
            "logical_matrices": self.layout.logical_matrix_count,
            "target_tensors": self.layout.logical_matrix_count,
            "quantized_output_tensors": self.layout.output_tensor_count,
            "passthrough_tensors": passthrough_count,
            "emitted_tensors": self.emitted_tensor_count,
            "source_data_bytes": self.source_data_bytes,
            "projected_output_data_bytes": self.projected_output_data_bytes,
            "projected_compression_ratio": round(
                self.source_data_bytes / self.projected_output_data_bytes, 4
            ),
            "host_tensor_cap_bytes": self.host_tensor_cap_bytes,
            "maximum_planned_unit_bytes": self.maximum_unit_bytes,
        }
        if self.method == "mse":
            summary.update(
                {
                    "scale_search": _scale_search_metadata(
                        self.scale_percentile,
                        self.mse_clip_depth,
                    ),
                }
            )
        if self.activation_stats is not None:
            summary["calibration"] = self.activation_stats.summary()
        return summary


def _method_label(method: QuantizationMethod, stats: ExpertActivationStats | None) -> str:
    """Return the stable manifest label for the scale-selection method."""
    if method == "rtn":
        return "rtn"
    return "unweighted-mse" if stats is None else "gamma-weighted-mse"


def _dtype_bytes(dtype: str) -> int:
    try:
        return _DTYPE_BYTES[dtype]
    except KeyError as exc:
        raise ValueError(f"Unsupported safetensors dtype: {dtype}") from exc


def _tensor_data_bytes(info: TensorInfo) -> int:
    size = info.data_offsets[1] - info.data_offsets[0]
    expected = math.prod(info.shape) * _dtype_bytes(info.dtype)
    if size != expected:
        raise ValueError(
            f"Tensor {info.name!r} has inconsistent shape/dtype/data offsets in its header"
        )
    return expected


def _scale_search_metadata(
    scale_percentile: float,
    mse_clip_depth: int,
) -> dict[str, float | int | bool]:
    """Describe the exact unweighted-MSE candidate set used by the core."""
    return {
        "scale_percentile": scale_percentile,
        "mse_clip_depth": mse_clip_depth,
        "includes_no_clipping_candidate": True,
    }


def _mse_selection_name(
    scale_percentile: float, mse_clip_depth: int, *, weighted: bool = False
) -> str:
    """Return the stable manifest label for one MSE search."""
    percentile = format(scale_percentile, "g")
    kind = "gamma-weighted-mse" if weighted else "unweighted-mse"
    return f"{kind}-p{percentile}-depth{mse_clip_depth}-plus-no-clipping"


def _matches_config_pattern(pattern: str, module: str) -> bool:
    if pattern.startswith("re:"):
        return re.match(pattern[3:], module) is not None
    return pattern == module


def _validate_config_classification(plan: ExpertQuantizationPlan) -> None:
    targets = set(plan.target_modules)
    real_modules = plan.real_modules
    target_patterns = tuple(plan.config_target_patterns)
    ignored_patterns = tuple(plan.config_ignored_patterns)
    for module in real_modules:
        target_match = any(_matches_config_pattern(pattern, module) for pattern in target_patterns)
        ignore_match = any(_matches_config_pattern(pattern, module) for pattern in ignored_patterns)
        if target_match != (module in targets):
            raise ValueError(f"Compact expert target regex misclassifies {module!r}")
        if target_match and ignore_match:
            raise ValueError(f"Module is both targeted and ignored: {module!r}")
        if not target_match and not ignore_match:
            raise ValueError(f"Module is neither targeted nor ignored: {module!r}")


def _validate_options(cfg: ExpertQuantizationConfig) -> None:
    if cfg.method not in ("rtn", "mse"):
        raise ValueError(f"Unsupported quantization method: {cfg.method}")
    if cfg.activation_stats is not None and cfg.method != "mse":
        raise ValueError("activation_stats requires method='mse'; RTN does not use gamma")
    if (
        isinstance(cfg.scale_percentile, bool)
        or not isinstance(cfg.scale_percentile, (int, float))
        or not math.isfinite(cfg.scale_percentile)
        or not 0.0 < cfg.scale_percentile <= 100.0
    ):
        raise ValueError("scale_percentile must be finite and in (0, 100]")
    if (
        isinstance(cfg.mse_clip_depth, bool)
        or not isinstance(cfg.mse_clip_depth, int)
        or not 0 <= cfg.mse_clip_depth <= 8
    ):
        raise ValueError("mse_clip_depth must be an integer in [0, 8]")
    if not isinstance(cfg.tensor_row_chunk_size, int) or cfg.tensor_row_chunk_size <= 0:
        raise ValueError("tensor_row_chunk_size must be a positive integer")
    if not isinstance(cfg.tensor_chunk_max_elements, int) or cfg.tensor_chunk_max_elements <= 0:
        raise ValueError("tensor_chunk_max_elements must be a positive integer")
    if not isinstance(cfg.host_tensor_cap_bytes, int) or cfg.host_tensor_cap_bytes <= 0:
        raise ValueError("host_tensor_cap_bytes must be a positive integer")
    if not isinstance(cfg.sqnr_rows, int) or cfg.sqnr_rows <= 0:
        raise ValueError("sqnr_rows must be a positive integer")


def _build_units(
    tensors: tuple[PlannedExpertSource, ...],
    layout: ExpertQuantizationLayout,
    cap_bytes: int,
) -> tuple[ExpertQuantizationUnit, ...]:
    by_name = {tensor.info.name: tensor for tensor in tensors}
    raw_units: list[tuple[UnitKind, tuple[PlannedExpertSource, ...]]] = []

    for bank in layout.banks:
        source = by_name[bank.source_name]
        if source.projected_data_bytes > cap_bytes:
            raise ValueError(
                f"Expert bank {bank.source_name!r} projects to "
                f"{source.projected_data_bytes} bytes, above host tensor cap {cap_bytes}"
            )
        raw_units.append(("expert-bank", (source,)))

    passthrough_group: list[PlannedExpertSource] = []
    passthrough_bytes = 0
    for source in tensors:
        if source.is_expert_bank:
            continue
        size = source.projected_data_bytes
        if size > cap_bytes:
            raise ValueError(
                f"Passthrough tensor {source.info.name!r} needs {size} bytes, "
                f"above host tensor cap {cap_bytes}; raise the cap explicitly"
            )
        if passthrough_group and passthrough_bytes + size > cap_bytes:
            raw_units.append(("passthrough", tuple(passthrough_group)))
            passthrough_group = []
            passthrough_bytes = 0
        passthrough_group.append(source)
        passthrough_bytes += size
    if passthrough_group:
        raw_units.append(("passthrough", tuple(passthrough_group)))

    total = len(raw_units)
    units = tuple(
        ExpertQuantizationUnit(
            filename=f"model-{index:05d}-of-{total:05d}.safetensors",
            kind=kind,
            sources=sources,
            projected_data_bytes=sum(source.projected_data_bytes for source in sources),
        )
        for index, (kind, sources) in enumerate(raw_units, start=1)
    )
    if any(unit.projected_data_bytes > cap_bytes for unit in units):
        raise AssertionError("Emission unit exceeded the validated host tensor cap")
    return units


def plan_expert_model(cfg: ExpertQuantizationConfig) -> ExpertQuantizationPlan:
    """Inspect a supported checkpoint header-only and plan exact expert emission."""
    _validate_options(cfg)
    model_dir = Path(cfg.model_dir)
    input_format = detect_input_format(model_dir)
    if input_format.kind != "fp16":
        raise ValueError(
            f"Input checkpoint is {input_format.kind!r}; expert conversion requires "
            "plain float weights"
        )
    config = load_config_json(model_dir)
    shards, source_weight_map = discover_shards(model_dir)

    infos: list[tuple[TensorInfo, str]] = []
    seen: set[str] = set()
    for shard in shards:
        if not shard.path.is_file():
            raise FileNotFoundError(f"Missing source shard: {shard.path}")
        for info in shard_tensor_info(shard).values():
            if info.name in seen:
                raise ValueError(f"Duplicate source tensor key: {info.name}")
            seen.add(info.name)
            if (
                source_weight_map is not None
                and source_weight_map.get(info.name) != shard.path.name
            ):
                raise ValueError(
                    f"Source index maps {info.name!r} inconsistently with {shard.path.name!r}"
                )
            infos.append((info, shard.path.name))
    if source_weight_map is not None:
        missing = sorted(set(source_weight_map).difference(seen))
        extra = sorted(seen.difference(source_weight_map))
        if missing or extra:
            raise ValueError(
                "Source index and shard headers disagree: "
                f"missing={missing[:5]}, unindexed={extra[:5]}"
            )

    layout = resolve_expert_layout(config, (info for info, _ in infos))
    matrices_by_source: dict[str, list[LogicalExpertMatrix]] = {
        name: [] for name in layout.source_names
    }
    for matrix in layout.iter_logical_matrices():
        matrices_by_source[matrix.source_name].append(matrix)
    planned = tuple(
        PlannedExpertSource(
            info=info,
            shard_name=shard_name,
            logical_matrices=tuple(matrices_by_source.get(info.name, ())),
        )
        for info, shard_name in infos
    )
    selected_names = {source.info.name for source in planned if source.is_expert_bank}
    if selected_names != layout.source_names:
        raise AssertionError("Expert source-bank coverage changed after layout validation")

    output_owners: dict[str, str] = {}
    for source in planned:
        for output_name in source.output_specs():
            previous = output_owners.setdefault(output_name, source.info.name)
            if previous != source.info.name:
                raise ValueError(
                    f"Output tensor {output_name!r} collides between {previous!r} "
                    f"and {source.info.name!r}"
                )

    activation_stats = (
        None
        if cfg.activation_stats is None
        else open_expert_activation_stats(
            cfg.activation_stats,
            {matrix.output_module: matrix.shape[-1] for matrix in layout.iter_logical_matrices()},
        )
    )
    units = _build_units(planned, layout, cfg.host_tensor_cap_bytes)
    for matrix in layout.iter_logical_matrices():
        tensor_chunk_rows(
            matrix.shape[-1], cfg.tensor_row_chunk_size, cfg.tensor_chunk_max_elements
        )
    covered_sources = [source.info.name for unit in units for source in unit.sources]
    if len(covered_sources) != len(planned) or set(covered_sources) != seen:
        raise AssertionError("Emission units do not cover each source tensor exactly once")

    source_bytes = sum(_tensor_data_bytes(source.info) for source in planned)
    projected_bytes = sum(unit.projected_data_bytes for unit in units)
    plan = ExpertQuantizationPlan(
        input_format=input_format,
        layout=layout,
        shards=tuple(shards),
        tensors=planned,
        units=units,
        source_data_bytes=source_bytes,
        projected_output_data_bytes=projected_bytes,
        host_tensor_cap_bytes=cfg.host_tensor_cap_bytes,
        method=cfg.method,
        scale_percentile=cfg.scale_percentile,
        mse_clip_depth=cfg.mse_clip_depth,
        activation_stats=activation_stats,
    )
    _validate_config_classification(plan)
    return plan


def _quantize_logical_matrix(
    source_slice: Any,
    matrix: LogicalExpertMatrix,
    cfg: ExpertQuantizationConfig,
    activation_stats: ExpertActivationStats | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, columns = matrix.shape
    packed_result = torch.empty((rows, columns // 2), dtype=torch.uint8)
    scale_result = torch.empty((rows, columns // 32), dtype=torch.uint8)
    for start, stop, packed, scales in _logical_chunks(
        source_slice, matrix, cfg, activation_stats
    ):
        packed_result[start:stop].copy_(packed)
        scale_result[start:stop].copy_(scales)
        del packed, scales
    return packed_result, scale_result


def _logical_chunks(
    source_slice: Any,
    matrix: LogicalExpertMatrix,
    cfg: ExpertQuantizationConfig,
    activation_stats: ExpertActivationStats | None = None,
) -> Iterator[tuple[int, int, torch.Tensor, torch.Tensor]]:
    # ``gamma`` is added only for calibrated experts so the call (and the output)
    # is identical to the unweighted path when no statistics are supplied.
    gamma_kwargs: dict[str, torch.Tensor] = {}
    if activation_stats is not None:
        gamma = activation_stats.gamma(matrix.output_module)
        if gamma is not None:
            gamma_kwargs["gamma"] = gamma
    return iter_quantized_row_chunks(
        partial(_read_logical_rows, source_slice, matrix, device=cfg.device),
        partial(
            quantize_mxfp4,
            method=cfg.method,
            scale_percentile=cfg.scale_percentile,
            mse_clip_depth=cfg.mse_clip_depth,
            **gamma_kwargs,
        ),
        rows=matrix.shape[0],
        columns=matrix.shape[1],
        max_rows=cfg.tensor_row_chunk_size,
        max_elements=cfg.tensor_chunk_max_elements,
        name=matrix.output_module,
    )


def _read_logical_rows(
    source_slice: Any,
    matrix: LogicalExpertMatrix,
    start: int,
    stop: int,
    *,
    device: torch.device | str,
) -> torch.Tensor:
    """Slice logical rows from an already-open fused bank handle."""
    if not 0 <= start < stop <= matrix.shape[0]:
        raise ValueError(f"Logical row range [{start}, {stop}) is outside {matrix.output_module!r}")
    sliced = cast(
        torch.Tensor,
        source_slice[
            matrix.expert_index,
            matrix.row_start + start : matrix.row_start + stop,
            :,
        ],
    )
    expected = (stop - start, matrix.shape[1])
    if tuple(sliced.shape) != expected:
        raise ValueError(
            f"Expert bank returned {tuple(sliced.shape)} for {matrix.output_module!r}, "
            f"expected {expected}"
        )
    return sliced.to(device)


def emit_expert_unit(
    unit: ExpertQuantizationUnit,
    cfg: ExpertQuantizationConfig,
    *,
    shards_by_name: dict[str, ShardFile],
    sqnr_results: dict[str, float] | None = None,
    activation_stats: ExpertActivationStats | None = None,
) -> dict[str, torch.Tensor]:
    """Build one cap-bounded output shard without loading a full expert bank.

    When ``cfg.activation_stats`` is set, pass the validated ``plan.activation_stats``.
    """
    _validate_activation_stats_argument(cfg, activation_stats)
    _validate_unit_cap(unit, cfg)
    result: dict[str, torch.Tensor] = {}
    for source in unit.sources:
        shard = shards_by_name[source.shard_name]
        if source.is_expert_bank:
            # Keep one safetensors handle open for the complete bank task.  The
            # PySafeSlice object performs bounded expert/row reads and never
            # materializes the rank-3 bank.
            with safe_open(str(shard.path), framework="pt", device="cpu") as handle:
                source_slice = handle.get_slice(source.info.name)
                if tuple(source_slice.get_shape()) != source.info.shape:
                    raise ValueError(
                        f"Expert bank {source.info.name!r} changed shape after planning"
                    )
                for matrix in source.logical_matrices:
                    packed, scales = _quantize_logical_matrix(
                        source_slice,
                        matrix,
                        cfg,
                        activation_stats,
                    )
                    packed_key = f"{matrix.output_module}.weight_packed"
                    scale_key = f"{matrix.output_module}.weight_scale"
                    result[packed_key] = packed
                    result[scale_key] = scales
                    if sqnr_results is not None:
                        rows = min(cfg.sqnr_rows, matrix.shape[0])
                        original = _read_logical_rows(
                            source_slice,
                            matrix,
                            0,
                            rows,
                            device=cfg.device,
                        )
                        reconstructed = dequant_mxfp4(
                            packed[:rows].to(cfg.device),
                            scales[:rows].to(cfg.device),
                            (rows, matrix.shape[1]),
                        )
                        sqnr_results[matrix.output_module] = sqnr(original, reconstructed)
                        del original, reconstructed
        else:
            result[source.info.name] = read_tensor(
                shard, source.info.name, device="cpu"
            ).contiguous()
    resident_bytes = sum(tensor.numel() * tensor.element_size() for tensor in result.values())
    if resident_bytes > cfg.host_tensor_cap_bytes:
        raise AssertionError(
            f"Emission unit {unit.filename} materialized {resident_bytes} bytes above "
            f"the configured cap {cfg.host_tensor_cap_bytes}"
        )
    return result


def _validate_activation_stats_argument(
    cfg: ExpertQuantizationConfig, activation_stats: ExpertActivationStats | None
) -> None:
    if (cfg.activation_stats is None) != (activation_stats is None):
        raise ValueError("activation statistics must be passed exactly when cfg.activation_stats is set")


def _validate_unit_cap(unit: ExpertQuantizationUnit, cfg: ExpertQuantizationConfig) -> None:
    actual_bytes = sum(source.projected_data_bytes for source in unit.sources)
    if actual_bytes != unit.projected_data_bytes:
        raise ValueError(f"Emission unit {unit.filename} has inconsistent planned bytes")
    if actual_bytes > cfg.host_tensor_cap_bytes:
        raise ValueError(
            f"Emission unit {unit.filename} needs {actual_bytes} bytes above "
            f"host_tensor_cap_bytes={cfg.host_tensor_cap_bytes}"
        )


def _atomic_emit_expert_unit(
    unit: ExpertQuantizationUnit,
    cfg: ExpertQuantizationConfig,
    path: Path,
    shards_by_name: dict[str, ShardFile],
    *,
    integrity_path: Path,
    run_identity_sha256: str,
    integrity_records: dict[str, _ShardIntegrityRecord],
    activation_stats: ExpertActivationStats | None = None,
) -> None:
    """Stream an expert or passthrough unit to disk before its durable rename."""
    _validate_activation_stats_argument(cfg, activation_stats)
    _validate_unit_cap(unit, cfg)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.incomplete")
    try:
        with temporary.open("w+b") as destination:
            writer = IncrementalSafeTensorsWriter(destination, unit.expected_specs())
            for source in unit.sources:
                shard = shards_by_name[source.shard_name]
                if not source.is_expert_bank:
                    with shard.path.open("rb") as stream:
                        writer.copy_tensor_payload(
                            source.info.name,
                            stream,
                            shard.path,
                            source.info,
                            source_payload_start=source_data_start(stream, shard.path),
                            chunk_size_bytes=min(8 * 1024**2, cfg.host_tensor_cap_bytes),
                        )
                    continue
                with safe_open(str(shard.path), framework="pt", device="cpu") as handle:
                    source_slice = handle.get_slice(source.info.name)
                    if tuple(source_slice.get_shape()) != source.info.shape:
                        raise ValueError(f"Expert bank {source.info.name!r} changed shape")
                    for matrix in source.logical_matrices:
                        for _start, _stop, packed, scales in _logical_chunks(
                            source_slice, matrix, cfg, activation_stats
                        ):
                            writer.write_u8_chunk(f"{matrix.output_module}.weight_packed", packed)
                            writer.write_u8_chunk(f"{matrix.output_module}.weight_scale", scales)
                            del packed, scales
            writer.finish()
            os.fsync(destination.fileno())
        _verify_output_shard(temporary, unit.expected_specs())
        _commit_shard(
            temporary,
            path,
            integrity_path=integrity_path,
            run_identity_sha256=run_identity_sha256,
            records=integrity_records,
        )
    finally:
        temporary.unlink(missing_ok=True)


def _verify_output_shard(path: Path, expected: dict[str, TensorSpec]) -> None:
    actual = shard_tensor_info(ShardFile(path=path, weight_map={}))
    if set(actual) != set(expected):
        missing = sorted(set(expected).difference(actual))
        extra = sorted(set(actual).difference(expected))
        raise ValueError(
            f"Emitted shard {path.name} has wrong keys: missing={missing[:5]}, extra={extra[:5]}"
        )
    for name, (shape, dtype) in expected.items():
        info = actual[name]
        if info.shape != shape or info.dtype != dtype:
            raise ValueError(
                f"Emitted tensor {name!r} is {info.shape}/{info.dtype}, expected {shape}/{dtype}"
            )


def _verify_passthrough_payloads(
    unit: ExpertQuantizationUnit,
    output_path: Path,
    shards_by_name: dict[str, ShardFile],
    results: dict[str, str],
) -> None:
    """Prove that one passthrough unit preserves every raw payload bit."""
    if unit.kind != "passthrough":
        return
    output_shard = ShardFile(path=output_path, weight_map={})
    for source in unit.sources:
        if source.is_expert_bank:
            raise AssertionError("Passthrough verification received an expert bank")
        source_shard = shards_by_name[source.shard_name]
        source_digest = tensor_payload_sha256(source_shard, source.info.name)
        output_digest = tensor_payload_sha256(output_shard, source.info.name)
        if output_digest != source_digest:
            raise ValueError(f"Passthrough tensor {source.info.name!r} changed raw payload bytes")
        results[source.info.name] = source_digest


def _sample_existing_unit_sqnr(
    unit: ExpertQuantizationUnit,
    output_path: Path,
    cfg: ExpertQuantizationConfig,
    shards_by_name: dict[str, ShardFile],
    results: dict[str, float],
) -> None:
    """Recompute bounded SQNR for a resumed expert-bank output shard."""
    if unit.kind != "expert-bank":
        return
    source = unit.sources[0]
    source_shard = shards_by_name[source.shard_name]
    with (
        safe_open(str(source_shard.path), framework="pt", device="cpu") as source_handle,
        safe_open(str(output_path), framework="pt", device="cpu") as output_handle,
    ):
        source_slice = source_handle.get_slice(source.info.name)
        for matrix in source.logical_matrices:
            rows = min(cfg.sqnr_rows, matrix.shape[0])
            original = _read_logical_rows(
                source_slice,
                matrix,
                0,
                rows,
                device=cfg.device,
            )
            packed = cast(
                torch.Tensor,
                output_handle.get_slice(f"{matrix.output_module}.weight_packed")[:rows],
            ).to(cfg.device)
            scales = cast(
                torch.Tensor,
                output_handle.get_slice(f"{matrix.output_module}.weight_scale")[:rows],
            ).to(cfg.device)
            reconstructed = dequant_mxfp4(
                packed,
                scales,
                (rows, matrix.shape[1]),
            )
            results[matrix.output_module] = sqnr(original, reconstructed)
            del original, packed, scales, reconstructed


def _run_identity(cfg: ExpertQuantizationConfig, plan: ExpertQuantizationPlan) -> dict[str, Any]:
    plan_description = {
        "layout": plan.layout.summary(),
        "banks": [
            {"name": bank.source_name, "shape": list(bank.shape), "dtype": bank.dtype}
            for bank in plan.layout.banks
        ],
        "matrices": [
            {
                "source": matrix.source_name,
                "expert_index": matrix.expert_index,
                "row_start": matrix.row_start,
                "row_stop": matrix.row_stop,
                "output_module": matrix.output_module,
            }
            for matrix in plan.layout.iter_logical_matrices()
        ],
        "target_patterns": plan.config_target_patterns,
        "ignored_patterns": list(plan.layout.ignored_patterns),
        "units": [
            {
                "filename": unit.filename,
                "kind": unit.kind,
                "sources": [source.info.name for source in unit.sources],
            }
            for unit in plan.units
        ],
    }
    plan_sha256 = hashlib.sha256(
        json.dumps(plan_description, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    source_identity = _source_checkpoint_identity(
        Path(cfg.model_dir),
        [shard.path for shard in plan.shards],
        repository=cfg.source_repository,
        revision=cfg.source_revision,
    )
    identity: dict[str, Any] = {
        "schema_version": 2,
        "engine": "adapter-driven-expert-quantization-v1",
        "producer": {"name": "mxwave", "version": __version__},
        "quantization_revision": QUANTIZATION_REVISION,
        "layout_policy": plan.layout.policy_name,
        "method": _method_label(cfg.method, plan.activation_stats),
        "calibration": (
            {"kind": "none"}
            if plan.activation_stats is None
            else plan.activation_stats.identity()
        ),
        "tensor_row_chunk_size": cfg.tensor_row_chunk_size,
        "tensor_chunk_max_elements": cfg.tensor_chunk_max_elements,
        "host_tensor_cap_bytes": cfg.host_tensor_cap_bytes,
        "target_plan_sha256": plan_sha256,
        "source": source_identity,
    }
    if cfg.method == "mse":
        identity.update(
            {
                "scale_search": _scale_search_metadata(
                    cfg.scale_percentile,
                    cfg.mse_clip_depth,
                ),
            }
        )
    return identity


def _manifest(
    cfg: ExpertQuantizationConfig,
    plan: ExpertQuantizationPlan,
    sqnr_results: dict[str, float],
    passthrough_payload_hashes: dict[str, str],
    *,
    source_identity: dict[str, Any],
    run_identity_sha256: str,
    shard_integrity: dict[str, _ShardIntegrityRecord],
) -> dict[str, Any]:
    summary = plan.summary()
    values = list(sqnr_results.values())
    ordered_payload_hashes = sorted(passthrough_payload_hashes.items())
    aggregate_payload_hash = hashlib.sha256(
        json.dumps(ordered_payload_hashes, separators=(",", ":")).encode()
    ).hexdigest()
    passthrough_bytes = sum(
        source.projected_data_bytes for source in plan.tensors if not source.is_expert_bank
    )
    ordered_shard_integrity = {
        name: record.as_json() for name, record in sorted(shard_integrity.items())
    }
    raw_source_shards = source_identity.get("shards")
    if not isinstance(raw_source_shards, dict):
        raise TypeError("Run identity source shards must be an object")
    source_shards = cast(dict[str, dict[str, int | str]], raw_source_shards)
    summary.update(
        {
            "manifest_version": 1,
            "producer": {"name": "mxwave", "version": __version__},
            "quantization_revision": QUANTIZATION_REVISION,
            "source": source_identity,
            "method": _method_label(cfg.method, plan.activation_stats),
            "experimental": True,
            "experimental_scope": (
                "routed-expert RTN baseline; no activation calibration"
                if cfg.method == "rtn"
                else (
                    "routed-expert unweighted-MSE scale-search candidate; no activation calibration"
                    if plan.activation_stats is None
                    else (
                        "routed-expert gamma-weighted-MSE scale-search candidate; experts "
                        "without activation statistics fall back to unweighted MSE"
                    )
                )
            ),
            "weight_scale_selection": (
                "rtn-memoryless-minmax"
                if cfg.method == "rtn"
                else _mse_selection_name(
                    cfg.scale_percentile,
                    cfg.mse_clip_depth,
                    weighted=plan.activation_stats is not None,
                )
            ),
            "tensor_row_chunk_size": cfg.tensor_row_chunk_size,
            "tensor_chunk_max_elements": cfg.tensor_chunk_max_elements,
            "activation_quantization": "none",
            "activation_calibration": (
                None if plan.activation_stats is None else plan.activation_stats.summary()
            ),
            "gamma_proxy": None if plan.activation_stats is None else "rms-max-normalized",
            "required_backends": ["linear=marlin", "moe=marlin"],
            "target_modules": plan.target_modules,
            "ignored_modules": plan.ignored_modules,
            "config_target_patterns": plan.config_target_patterns,
            "config_ignored_patterns": plan.config_ignored_patterns,
            "host_memory_contract": {
                "output_emission": "incremental-safetensors",
                "resident_tensor_cap_bytes": cfg.host_tensor_cap_bytes,
                "maximum_planned_unit_bytes": plan.maximum_unit_bytes,
                "scope": (
                    "planned output tensor payload per unit; output is streamed, and "
                    "allocator, device workspace, mmap, and filesystem cache are additional"
                ),
            },
            "passthrough_payload_verification": {
                "algorithm": "sha256",
                "canonical_aggregate": "sha256(JSON(sorted([tensor_name,payload_sha256])))",
                "source_output_match": True,
                "tensor_count": len(ordered_payload_hashes),
                "data_bytes": passthrough_bytes,
                "aggregate_sha256": aggregate_payload_hash,
                "per_tensor_sha256": dict(ordered_payload_hashes),
            },
            "source_weight_shard_integrity": {
                "algorithm": "sha256",
                "scope": "source safetensors files; copied model assets are excluded",
                "canonical_aggregate": "sha256(canonical-json(per_shard))",
                "shard_count": len(source_shards),
                "file_bytes": sum(cast(int, record["bytes"]) for record in source_shards.values()),
                "aggregate_sha256": _canonical_sha256(source_shards),
                "per_shard": source_shards,
            },
            "shard_integrity": {
                "algorithm": "sha256",
                "sidecar": _INTEGRITY_SIDECAR_FILENAME,
                "run_identity_sha256": run_identity_sha256,
                "canonical_aggregate": "sha256(canonical-json(per_shard))",
                "complete": len(ordered_shard_integrity) == len(plan.units),
                "shard_count": len(ordered_shard_integrity),
                "file_bytes": sum(record.bytes for record in shard_integrity.values()),
                "aggregate_sha256": _canonical_sha256(ordered_shard_integrity),
                "per_shard": ordered_shard_integrity,
            },
            "fingerprint_excluded_metadata_assets": [
                "mxwave-run.json",
                _INTEGRITY_SIDECAR_FILENAME,
            ],
            "sqnr_sample_rows": cfg.sqnr_rows if cfg.verify_sqnr else None,
            "sqnr_db": (
                {
                    "count": len(values),
                    "coverage": len(values) / plan.layout.logical_matrix_count,
                    "minimum": min(values),
                    "mean": sum(values) / len(values),
                    "per_tensor": sqnr_results,
                }
                if values
                else None
            ),
            "calibration_weighted_sqnr_db": None,
            "gamma_weighted_sqnr_db": None,
        }
    )
    return summary


def _verify_complete_index(output_dir: Path, plan: ExpertQuantizationPlan) -> None:
    raw = json.loads((output_dir / "model.safetensors.index.json").read_text())
    if not isinstance(raw, dict) or not isinstance(raw.get("weight_map"), dict):
        raise TypeError("Emitted checkpoint index has no weight_map object")
    weight_map: dict[str, object] = raw["weight_map"]
    expected: dict[str, str] = {}
    for unit in plan.units:
        expected.update({name: unit.filename for name in unit.expected_specs()})
    if weight_map != expected:
        missing = sorted(set(expected).difference(weight_map))
        extra = sorted(set(weight_map).difference(expected))
        raise ValueError(
            f"Emitted checkpoint index coverage failed: missing={missing[:5]}, extra={extra[:5]}"
        )


def quantize_expert_model(cfg: ExpertQuantizationConfig) -> int:
    """Emit and structurally verify an expert-only, weight-only MXFP4 checkpoint."""
    plan = plan_expert_model(cfg)
    with locked_output_directory(Path(cfg.output_dir), source_dir=Path(cfg.model_dir)):
        return _quantize_expert_model_locked(cfg, plan)


def _quantize_expert_model_locked(
    cfg: ExpertQuantizationConfig, plan: ExpertQuantizationPlan
) -> int:
    model_dir = Path(cfg.model_dir)
    output_dir = Path(cfg.output_dir)
    _validate_output_path(model_dir, output_dir, cfg.resume, {unit.filename for unit in plan.units})
    if cfg.verbose:
        print(json.dumps(plan.summary(), indent=2))

    output_dir.mkdir(parents=True, exist_ok=True)
    expected_filenames = {unit.filename for unit in plan.units}
    if cfg.resume:
        unexpected = sorted(
            path.name
            for path in output_dir.glob("*.safetensors")
            if path.name not in expected_filenames
        )
        if unexpected:
            raise ValueError(
                f"Cannot safely resume with unexpected output shards: {unexpected[:5]}"
            )
    run_identity = _run_identity(cfg, plan)
    run_identity_sha256 = _canonical_sha256(run_identity)
    _prepare_run_marker(output_dir, run_identity, cfg.resume)
    integrity_path, integrity_records = _prepare_integrity_records(
        output_dir,
        run_identity_sha256=run_identity_sha256,
        expected_filenames=expected_filenames,
        resume=cfg.resume,
    )

    shards_by_name = {shard.path.name: shard for shard in plan.shards}
    sqnr_results: dict[str, float] = {}
    passthrough_payload_hashes: dict[str, str] = {}
    output_shards: list[Path] = []
    for index, unit in enumerate(plan.units, start=1):
        output_path = output_dir / unit.filename
        expected = unit.expected_specs()
        reused = cfg.resume and output_path.exists()
        if reused:
            _validate_resumed_shard_integrity(output_path, integrity_records)
            _verify_output_shard(output_path, expected)
            if cfg.verify_sqnr:
                _sample_existing_unit_sqnr(
                    unit,
                    output_path,
                    cfg,
                    shards_by_name,
                    sqnr_results,
                )
            if cfg.verbose:
                print(f"[mxwave] [{index}/{len(plan.units)}] resume {unit.filename}")
        else:
            if output_path.exists():
                raise FileExistsError(f"Refusing to replace existing shard: {output_path}")
            if cfg.verbose:
                print(f"[mxwave] [{index}/{len(plan.units)}] emit {unit.kind} {unit.filename}")
            _atomic_emit_expert_unit(
                unit,
                cfg,
                output_path,
                shards_by_name,
                integrity_path=integrity_path,
                run_identity_sha256=run_identity_sha256,
                integrity_records=integrity_records,
                activation_stats=plan.activation_stats,
            )
            _verify_output_shard(output_path, expected)
            if cfg.verify_sqnr:
                _sample_existing_unit_sqnr(unit, output_path, cfg, shards_by_name, sqnr_results)
            if torch.device(cfg.device).type == "cuda":
                torch.cuda.empty_cache()
        _verify_passthrough_payloads(
            unit,
            output_path,
            shards_by_name,
            passthrough_payload_hashes,
        )
        output_shards.append(output_path)

    expected_passthrough = {
        source.info.name for source in plan.tensors if not source.is_expert_bank
    }
    if set(passthrough_payload_hashes) != expected_passthrough:
        missing = sorted(expected_passthrough.difference(passthrough_payload_hashes))
        extra = sorted(set(passthrough_payload_hashes).difference(expected_passthrough))
        raise AssertionError(
            f"Passthrough payload verification coverage failed: "
            f"missing={missing[:5]}, extra={extra[:5]}"
        )
    if set(integrity_records) != expected_filenames:
        missing = sorted(expected_filenames.difference(integrity_records))
        extra = sorted(set(integrity_records).difference(expected_filenames))
        raise AssertionError(
            "Shard integrity coverage failed before final assembly: "
            f"missing={missing[:5]}, extra={extra[:5]}"
        )
    if plan.activation_stats is not None:
        plan.activation_stats.verify_unchanged()
    manifest = _manifest(
        cfg,
        plan,
        sqnr_results,
        passthrough_payload_hashes,
        source_identity=cast(dict[str, Any], run_identity["source"]),
        run_identity_sha256=run_identity_sha256,
        shard_integrity=integrity_records,
    )
    assemble_output_dir(
        model_dir,
        output_dir,
        output_shards,
        target_modules=plan.config_target_patterns,
        ignored_modules=plan.config_ignored_patterns,
        real_modules=plan.real_modules,
        manifest=manifest,
        weight_only=True,
    )
    gaps = verify_emitted_config(output_dir, plan.real_modules)
    if gaps:
        raise ValueError(f"Emitted expert config coverage failed: {gaps[:10]}")
    _verify_complete_index(output_dir, plan)
    return len(plan.units)
