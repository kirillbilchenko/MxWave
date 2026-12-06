"""Per-expert activation statistics for gamma-weighted MXFP4 scale selection.

The statistics file is an MxWave activation-stats v1 safetensors artifact (see
:mod:`mxwave.calibration`) with an ``rms`` objective. Each key is
``rms::<module>.weight`` where ``<module>`` is one routed-expert projection such
as ``model.language_model.layers.3.mlp.experts.17.gate_proj``; the value is a
float32 vector with one max-normalized magnitude per input channel.

Unlike dense calibration, coverage is deliberately partial: an expert that was
never routed during capture has no entry and is quantized with unweighted MSE.
Entries for a different stack family (for example ``mtp.`` experts while
quantizing the decoder) are ignored and counted. Any other entry that does not
name a module of the current job is an error, so a stale or mismatched file
cannot be applied silently.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch
from safetensors import safe_open

from .calibration import (
    _FORMAT_VERSION,
    _KEY_SEPARATOR,
    _OBJECTIVES,
    _SUPPORTED_FORMATS,
    CalibrationObjective,
    _calibration_file_identity,
    _CalibrationFileIdentity,
    _parse_objectives,
    _require_calibration_file_identity,
    _sha256_file,
    _validate_statistic,
    _validate_statistic_header,
)

__all__ = [
    "ACTIVATION_STATS_KIND",
    "ExpertActivationStats",
    "open_expert_activation_stats",
]

ACTIVATION_STATS_KIND = "activation-rms-gamma"
_OBJECTIVE: CalibrationObjective = "rms"
_KEY_PREFIX = f"{_OBJECTIVE}{_KEY_SEPARATOR}"
_EXPERT_KEY = re.compile(r"^(?P<module>.+\.mlp\.experts\.\d+\.(?:gate|up|down)_proj)\.weight$")
_FALLBACK_SAMPLE = 20


def _family(module: str) -> str:
    return "mtp" if module.startswith("mtp.") else "decoder"


@dataclass(frozen=True)
class ExpertActivationStats:
    """Validated, lazily read per-expert gamma vectors for one quantization job."""

    path: Path
    file_sha256: str
    metadata: dict[str, str]
    expected_widths: dict[str, int]
    available: frozenset[str]
    out_of_scope: int
    _identity: _CalibrationFileIdentity

    @property
    def calibrated_targets(self) -> int:
        """Return the number of target modules that have statistics."""
        return len(self.available)

    @property
    def fallback_modules(self) -> list[str]:
        """Return sorted target modules that fall back to unweighted MSE."""
        return sorted(set(self.expected_widths).difference(self.available))

    @property
    def fallback_targets(self) -> int:
        """Return the number of target modules without statistics."""
        return len(self.expected_widths) - len(self.available)

    def gamma(self, module: str) -> torch.Tensor | None:
        """Return the validated gamma for ``module`` or ``None`` to use unweighted MSE."""
        if module not in self.available:
            return None
        _require_calibration_file_identity(self.path, self._identity)
        key = f"{_KEY_PREFIX}{module}.weight"
        with safe_open(str(self.path), framework="pt", device="cpu") as artifact:
            tensor = cast(torch.Tensor, artifact.get_tensor(key))
        _validate_statistic(module, _OBJECTIVE, tensor, self.expected_widths[module])
        return tensor

    def verify_unchanged(self) -> None:
        """Fail if the statistics file changed since it was opened."""
        _require_calibration_file_identity(self.path, self._identity)

    def summary(self) -> dict[str, Any]:
        """Return the JSON-serializable record stored in plans, runs and reports."""
        fallback = self.fallback_modules
        return {
            "kind": ACTIVATION_STATS_KIND,
            "file": str(self.path),
            "sha256": self.file_sha256,
            "objective": _OBJECTIVE,
            "weighted_tensors": self.calibrated_targets,
            "unweighted_tensors": self.fallback_targets,
            "num_sequences": self.metadata.get("num_sequences", "unknown"),
            "calibrated_targets": self.calibrated_targets,
            "fallback_targets": self.fallback_targets,
            "out_of_scope_stat_tensors": self.out_of_scope,
            "fallback_sample": fallback[:_FALLBACK_SAMPLE],
            "metadata": dict(self.metadata),
        }

    def identity(self) -> dict[str, Any]:
        """Return the compact record that defines run identity (resume compatibility)."""
        return {
            "kind": ACTIVATION_STATS_KIND,
            "sha256": self.file_sha256,
            "calibrated_targets": self.calibrated_targets,
            "fallback_targets": self.fallback_targets,
        }


def open_expert_activation_stats(
    path: str | Path,
    expected_widths: Mapping[str, int],
) -> ExpertActivationStats:
    """Validate an ``rms`` statistics file against the modules a job will quantize.

    ``expected_widths`` maps each target module to its input width. Header shape
    and dtype are checked for every matching entry and every value is checked to
    be finite, non-negative and not all zero, so bad statistics fail before any
    quantization starts.
    """
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Activation statistics file is missing: {source}")
    widths = dict(expected_widths)
    if not widths:
        raise ValueError("No target modules were provided for activation statistics")
    identity = _calibration_file_identity(source)
    families = {_family(module) for module in widths}
    available: set[str] = set()
    unknown: list[str] = []
    out_of_scope = 0
    with safe_open(str(source), framework="pt", device="cpu") as artifact:
        raw_metadata = artifact.metadata()
        metadata = dict(raw_metadata) if raw_metadata is not None else {}
        if (
            metadata.get("format") not in _SUPPORTED_FORMATS
            or metadata.get("format_version") != _FORMAT_VERSION
        ):
            raise ValueError("File is not a supported MxWave activation-stats v1 artifact")
        if _OBJECTIVE not in _parse_objectives(metadata):
            raise ValueError(f"Activation statistics do not contain objective {_OBJECTIVE!r}")
        for key in artifact.keys():  # noqa: SIM118 - safe_open is not a mapping
            if not key.startswith(_KEY_PREFIX):
                prefix = key.split(_KEY_SEPARATOR, 1)[0]
                if _KEY_SEPARATOR in key and prefix in _OBJECTIVES:
                    continue
                unknown.append(key)
                continue
            match = _EXPERT_KEY.match(key[len(_KEY_PREFIX) :])
            if match is None:
                unknown.append(key)
                continue
            module = match.group("module")
            if module in widths:
                statistic = artifact.get_slice(key)
                _validate_statistic_header(
                    module,
                    _OBJECTIVE,
                    tuple(statistic.get_shape()),
                    statistic.get_dtype(),
                    widths[module],
                )
                _validate_statistic(
                    module,
                    _OBJECTIVE,
                    cast(torch.Tensor, artifact.get_tensor(key)),
                    widths[module],
                )
                available.add(module)
            elif _family(module) not in families:
                out_of_scope += 1
            else:
                unknown.append(key)
    if unknown:
        raise ValueError(
            f"Activation statistics contain {len(unknown)} key(s) that match no expert "
            f"module of this model: {sorted(unknown)[:5]}"
        )
    if not available:
        raise ValueError("Activation statistics cover none of the target expert modules")
    return ExpertActivationStats(
        path=source,
        file_sha256=_sha256_file(source),
        metadata=metadata,
        expected_widths=widths,
        available=frozenset(available),
        out_of_scope=out_of_scope,
        _identity=identity,
    )
