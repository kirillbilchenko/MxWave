"""Tests for per-expert activation statistics validation."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from mxwave.activation_stats import ACTIVATION_STATS_KIND, open_expert_activation_stats
from mxwave.calibration import save_calibration_data

LAYER = "model.language_model.layers.0.mlp.experts"
WIDTHS = {f"{LAYER}.{e}.{p}": 64 for e in range(2) for p in ("gate_proj", "up_proj")}


def _write(path: Path, names: dict[str, torch.Tensor]) -> Path:
    save_calibration_data(path, {"rms": {f"{n}.weight": t for n, t in names.items()}}, {})
    return path


def _ones(width: int = 64) -> torch.Tensor:
    return torch.ones(width)


def test_partial_coverage_counts_fallback_and_ignores_other_stack(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "s.safetensors",
        {f"{LAYER}.0.gate_proj": _ones(), "mtp.layers.0.mlp.experts.0.up_proj": _ones()},
    )
    stats = open_expert_activation_stats(path, WIDTHS)
    assert stats.calibrated_targets == 1 and stats.fallback_targets == 3
    assert stats.out_of_scope == 1
    assert stats.gamma(f"{LAYER}.0.gate_proj") is not None
    assert stats.gamma(f"{LAYER}.1.up_proj") is None
    summary = stats.summary()
    assert summary["kind"] == ACTIVATION_STATS_KIND and len(summary["sha256"]) == 64
    assert summary["calibrated_targets"] == 1 and summary["fallback_targets"] == 3


@pytest.mark.parametrize(
    ("name", "tensor", "message"),
    [
        (f"{LAYER}.9.gate_proj", _ones(), "match no expert module"),
        (f"{LAYER}.0.gate_proj", _ones(32), "has shape"),
        (f"{LAYER}.0.gate_proj", torch.full((64,), float("nan")), "NaN or infinity"),
        (f"{LAYER}.0.gate_proj", -_ones(), "non-negative"),
        (f"{LAYER}.0.gate_proj", torch.zeros(64), "nonzero"),
        ("model.language_model.layers.0.mlp.gate", _ones(), "match no expert module"),
    ],
)
def test_invalid_statistics_are_rejected(
    tmp_path: Path, name: str, tensor: torch.Tensor, message: str
) -> None:
    path = _write(tmp_path / "s.safetensors", {name: tensor, f"{LAYER}.1.up_proj": _ones()})
    with pytest.raises(ValueError, match=message):
        open_expert_activation_stats(path, WIDTHS)


def test_wrong_dtype_wrong_format_and_empty_overlap_are_rejected(tmp_path: Path) -> None:
    half = tmp_path / "half.safetensors"
    save_file({f"rms::{LAYER}.0.gate_proj.weight": _ones().half()}, str(half))
    with pytest.raises(ValueError, match="activation-stats"):
        open_expert_activation_stats(half, WIDTHS)
    only_other = _write(tmp_path / "o.safetensors", {"mtp.layers.0.mlp.experts.0.up_proj": _ones()})
    with pytest.raises(ValueError, match="none of the target"):
        open_expert_activation_stats(only_other, WIDTHS)
    with pytest.raises(FileNotFoundError):
        open_expert_activation_stats(tmp_path / "missing.safetensors", WIDTHS)
