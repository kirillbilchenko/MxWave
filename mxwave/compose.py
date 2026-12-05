"""Compose new checkpoints from an existing compressed-tensors checkpoint.

Two bounded, shard-at-a-time operations derive a new checkpoint directory:

* :func:`compose_fp8_linears` converts selected source-precision passthrough
  linear weights to channel-wise FP8 E4M3 with dynamic per-token FP8
  activations (``compressed-tensors`` ``float-quantized``).
* :func:`compose_donor_tensors` replaces selected tensors with byte-identical
  tensors read from a donor checkpoint, for example an official FP8 table.

Shards that contain no selected tensor are hard-linked from the source (copied
when hard links are unavailable). Only affected shards are rewritten. Every
operation writes a JSON report next to the checkpoint.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from .checkpoint import (
    _atomic_save_shard,
    _atomic_write_text,
    _directory_has_artifacts,
    locked_output_directory,
)

__all__ = [
    "FP8_LINEAR_GROUP_NAME",
    "compose_donor_tensors",
    "compose_fp8_linears",
    "quantize_fp8_channelwise",
]

INDEX_FILENAME = "model.safetensors.index.json"
FP8_LINEAR_GROUP_NAME = "mxwave_fp8_linears"
FP8_REPORT_FILENAME = "mxwave-fp8-linears.json"
DONOR_REPORT_FILENAME = "mxwave-donor-tensors.json"
_FP8_MAX = float(torch.finfo(torch.float8_e4m3fn).max)
_FLOAT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise TypeError(f"{path} must contain a JSON object")
    return value


def _validated_weight_map(model_dir: Path, raw: object) -> dict[str, str]:
    """Return an index weight map whose shard names are plain files inside ``model_dir``.

    Index files may come from downloaded checkpoints, so every shard name must be
    a bare ``*.safetensors`` filename that resolves to a regular file in the
    checkpoint directory; path separators, ``..`` and escaping symlinks are rejected.
    """
    if not isinstance(raw, dict) or not raw:
        raise TypeError(f"{model_dir / INDEX_FILENAME} has no weight_map")
    root = model_dir.resolve()
    checked: dict[str, bool] = {}
    weight_map: dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError(f"{model_dir / INDEX_FILENAME} has a non-string weight_map entry")
        if value not in checked:
            path = model_dir / value
            checked[value] = (
                Path(value).name == value
                and value not in (".", "..")
                and value.endswith(".safetensors")
                and path.resolve().parent == root
                and path.resolve().is_file()
            )
        if not checked[value]:
            raise ValueError(f"Unsafe or missing shard name in {model_dir / INDEX_FILENAME}: {value!r}")
        weight_map[key] = value
    return weight_map


def _load_checkpoint(model_dir: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, str]]:
    """Return config, index and weight map of a sharded compressed-tensors checkpoint."""
    config = _read_json(model_dir / "config.json")
    quantization = config.get("quantization_config")
    if not isinstance(quantization, dict) or quantization.get("quant_method") != "compressed-tensors":
        raise ValueError(f"{model_dir} is not a compressed-tensors checkpoint")
    index = _read_json(model_dir / INDEX_FILENAME)
    return config, index, _validated_weight_map(model_dir, index.get("weight_map"))


def _reject_external_symlinks(path: Path, root: Path) -> None:
    """Refuse symlinks that resolve outside ``root``, so no outside file is copied."""
    candidates = [path, *path.rglob("*")] if path.is_dir() and not path.is_symlink() else [path]
    for candidate in candidates:
        if candidate.is_symlink() and not candidate.resolve().is_relative_to(root):
            raise ValueError(f"Refusing to copy {candidate}: its symlink target is outside {root}")


def _select(names: Sequence[str], patterns: Sequence[str]) -> list[str]:
    if not patterns:
        raise ValueError("At least one selection pattern is required")
    compiled = [re.compile(pattern) for pattern in patterns]
    return sorted(name for name in names if any(c.fullmatch(name) for c in compiled))


def _prepare_output(source_dir: Path, output_dir: Path, rewritten: set[str]) -> None:
    """Link untouched shards and copy every non-weight asset into ``output_dir``."""
    root = source_dir.resolve()
    items = [
        item for item in sorted(source_dir.iterdir())
        if not item.name.startswith(".") and item.name not in (INDEX_FILENAME, "config.json")
    ]
    for item in items:
        _reject_external_symlinks(item, root)
    for item in items:
        target = output_dir / item.name
        if item.is_dir():
            shutil.copytree(item, target)
        elif item.suffix == ".safetensors" and item.name not in rewritten:
            try:
                os.link(item, target)
            except OSError:
                shutil.copy2(item, target)
        elif item.suffix != ".safetensors":
            shutil.copy2(item, target)


def _save_shard(tensors: dict[str, torch.Tensor], path: Path) -> None:
    _atomic_save_shard(tensors, path)
    path.chmod(0o644)


def _finish(
    output_dir: Path,
    index: dict[str, Any],
    weight_map: dict[str, str],
    size_delta: int,
    config: dict[str, Any],
    report_name: str,
    report: dict[str, Any],
) -> None:
    index["weight_map"] = dict(sorted(weight_map.items()))
    metadata = index.setdefault("metadata", {})
    metadata["total_size"] = int(metadata.get("total_size", 0)) + size_delta
    _atomic_write_text(output_dir / INDEX_FILENAME, json.dumps(index, indent=2) + "\n")
    _atomic_write_text(output_dir / "config.json", json.dumps(config, indent=2) + "\n")
    _atomic_write_text(output_dir / report_name, json.dumps(report, indent=2) + "\n")


def _require_empty_output(source_dir: Path, output_dir: Path) -> None:
    if output_dir.exists() and _directory_has_artifacts(output_dir):
        raise FileExistsError(f"Output directory is not empty: {output_dir}")
    if output_dir.resolve() == source_dir.resolve():
        raise ValueError("output_dir must differ from the source directory")


def quantize_fp8_channelwise(
    weight: torch.Tensor, *, chunk_rows: int = 8192
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Return FP8 E4M3 weights, one BF16 scale per output row, and the SQNR in dB.

    Rows are processed in chunks so float32 temporaries stay bounded for very
    large matrices such as a full-vocabulary output head.
    """
    if weight.ndim != 2 or weight.dtype not in _FLOAT_DTYPES:
        raise ValueError("FP8 conversion requires a floating two-dimensional weight")
    if chunk_rows <= 0:
        raise ValueError("chunk_rows must be positive")
    rows = weight.shape[0]
    quantized = torch.empty(weight.shape, dtype=torch.float8_e4m3fn, device=weight.device)
    scale = torch.empty((rows, 1), dtype=torch.float32, device=weight.device)
    signal = noise = 0.0
    for start in range(0, rows, chunk_rows):
        stop = min(start + chunk_rows, rows)
        values = weight[start:stop].to(torch.float32)
        chunk_scale = (values.abs().amax(dim=1, keepdim=True) / _FP8_MAX).clamp(
            min=torch.finfo(torch.float32).tiny
        )
        chunk = (values / chunk_scale).clamp_(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
        signal += float(values.pow(2).sum())
        noise += float((values - chunk.to(torch.float32) * chunk_scale).pow(2).sum())
        quantized[start:stop] = chunk
        scale[start:stop] = chunk_scale
    sqnr = math.inf if noise == 0.0 else 10.0 * math.log10(signal / noise)
    return quantized, scale.to(torch.bfloat16), sqnr


def _fp8_group(module_patterns: Sequence[str]) -> dict[str, Any]:
    return {
        "format": "float-quantized",
        "targets": [f"re:{pattern}" for pattern in module_patterns],
        "weights": {
            "num_bits": 8, "type": "float", "symmetric": True, "strategy": "channel",
            "dynamic": False, "group_size": None, "block_structure": None,
            "actorder": None, "observer": "minmax", "observer_kwargs": {},
        },
        "input_activations": {
            "num_bits": 8, "type": "float", "symmetric": True, "strategy": "token",
            "dynamic": True, "group_size": None, "block_structure": None,
            "actorder": None, "observer": None, "observer_kwargs": {},
        },
        "output_activations": None,
    }


def compose_fp8_linears(
    source_dir: str | Path,
    output_dir: str | Path,
    weight_patterns: Sequence[str],
    module_patterns: Sequence[str],
) -> dict[str, Any]:
    """Convert selected passthrough linear weights of a checkpoint to channel-wise FP8.

    ``weight_patterns`` select ``*.weight`` tensors by full-name regex.
    ``module_patterns`` are the module regexes written to the new config group;
    they must match every selected module and are also used by vLLM to resolve
    fused modules. Selected modules must currently be listed in ``ignore``.
    """
    source, output = Path(source_dir), Path(output_dir)
    _require_empty_output(source, output)
    config, index, weight_map = _load_checkpoint(source)
    selected = _select(list(weight_map), weight_patterns)
    if not selected:
        raise ValueError("No tensors matched the FP8 selection")
    quantization = config["quantization_config"]
    ignored = set(quantization.get("ignore", []))
    compiled_modules = [re.compile(pattern) for pattern in module_patterns]
    modules = []
    for name in selected:
        if not name.endswith(".weight"):
            raise ValueError(f"FP8 selection must contain only .weight tensors: {name}")
        module = name[: -len(".weight")]
        if module not in ignored:
            raise ValueError(f"{module} is not a source-precision passthrough module")
        if not any(pattern.fullmatch(module) for pattern in compiled_modules):
            raise ValueError(f"No module pattern matches the selected module {module}")
        modules.append(module)
    if FP8_LINEAR_GROUP_NAME in quantization.get("config_groups", {}):
        raise ValueError(f"Checkpoint already contains the {FP8_LINEAR_GROUP_NAME} group")

    shards = sorted({weight_map[name] for name in selected})
    chosen = set(selected)
    sqnr: dict[str, float] = {}
    size_delta = 0
    with locked_output_directory(output, source_dir=source):
        _prepare_output(source, output, set(shards))
        for shard in shards:
            tensors: dict[str, torch.Tensor] = {}
            with safe_open(str(source / shard), "pt") as handle:
                for key in handle.keys():  # noqa: SIM118 - safe_open is not a mapping
                    tensor = handle.get_tensor(key)
                    if key not in chosen:
                        tensors[key] = tensor.contiguous()
                        continue
                    quantized, scale, value = quantize_fp8_channelwise(tensor)
                    tensors[key] = quantized
                    scale_name = key[: -len("weight")] + "weight_scale"
                    tensors[scale_name] = scale
                    weight_map[scale_name] = shard
                    sqnr[key] = round(value, 3)
                    size_delta += quantized.numel() + scale.numel() * 2 - tensor.numel() * tensor.element_size()
            _save_shard(tensors, output / shard)

        quantization["ignore"] = [m for m in quantization.get("ignore", []) if m not in set(modules)]
        quantization.setdefault("config_groups", {})[FP8_LINEAR_GROUP_NAME] = _fp8_group(module_patterns)
        quantization["format"] = "mixed-precision"
        for group in quantization["config_groups"].values():
            if isinstance(group, dict) and group.get("format") is None:
                group["format"] = "mxfp4-pack-quantized"
        values = list(sqnr.values())
        report = {
            "operation": "fp8-linears",
            "source_dir": str(source),
            "weight_patterns": list(weight_patterns),
            "module_patterns": list(module_patterns),
            "fp8_tensors": len(values),
            "rewritten_shards": shards,
            "sqnr_db_mean": round(sum(values) / len(values), 3),
            "sqnr_db_min": min(values),
            "size_delta_bytes": size_delta,
            "per_tensor_sqnr_db": sqnr,
        }
        _finish(output, index, weight_map, size_delta, config, FP8_REPORT_FILENAME, report)
    return report


def _tensor_sha256(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def compose_donor_tensors(
    source_dir: str | Path,
    donor_dir: str | Path,
    output_dir: str | Path,
    tensor_patterns: Sequence[str],
    *,
    text_config_overrides: Mapping[str, Any] | None = None,
    shard_bytes: int = 2 * 1024**3,
) -> dict[str, Any]:
    """Replace selected tensors with byte-identical copies from a donor checkpoint.

    Every source tensor matching ``tensor_patterns`` is removed and every donor
    tensor matching them is added in new ``model-donor-*.safetensors`` shards.
    Each written donor tensor is re-read and verified against its SHA-256.
    """
    source, donor, output = Path(source_dir), Path(donor_dir), Path(output_dir)
    _require_empty_output(source, output)
    config, index, weight_map = _load_checkpoint(source)
    donor_map = _validated_weight_map(donor, _read_json(donor / INDEX_FILENAME).get("weight_map"))
    removed = _select(list(weight_map), tensor_patterns)
    added = _select(list(donor_map), tensor_patterns)
    if not removed or not added:
        raise ValueError(f"Selection matched {len(removed)} source and {len(added)} donor tensors")

    touched = sorted({weight_map[name] for name in removed})
    dropping = set(removed)
    digests: dict[str, str] = {}
    size_delta = 0
    written: list[str] = []
    with locked_output_directory(output, source_dir=source):
        _prepare_output(source, output, set(touched))
        for shard in touched:
            kept: dict[str, torch.Tensor] = {}
            with safe_open(str(source / shard), "pt") as handle:
                for key in handle.keys():  # noqa: SIM118
                    tensor = handle.get_tensor(key)
                    if key in dropping:
                        size_delta -= tensor.numel() * tensor.element_size()
                        del weight_map[key]
                    else:
                        kept[key] = tensor.contiguous()
            if kept:
                _save_shard(kept, output / shard)

        group: dict[str, torch.Tensor] = {}
        group_bytes = 0

        def flush() -> None:
            nonlocal group, group_bytes
            if not group:
                return
            name = f"model-donor-{len(written) + 1:05d}.safetensors"
            _save_shard(group, output / name)
            for key in group:
                weight_map[key] = name
            written.append(name)
            group, group_bytes = {}, 0

        by_file: dict[str, list[str]] = {}
        for key in added:
            by_file.setdefault(str(donor_map[key]), []).append(key)
        for filename, keys in sorted(by_file.items()):
            with safe_open(str(donor / filename), "pt") as handle:
                for key in keys:
                    tensor = handle.get_tensor(key).contiguous()
                    digests[key] = _tensor_sha256(tensor)
                    nbytes = tensor.numel() * tensor.element_size()
                    size_delta += nbytes
                    group[key] = tensor
                    group_bytes += nbytes
                    if group_bytes >= shard_bytes:
                        flush()
        flush()

        mismatches = []
        for key in added:
            with safe_open(str(output / weight_map[key]), "pt") as handle:
                if _tensor_sha256(handle.get_tensor(key)) != digests[key]:
                    mismatches.append(key)
        if mismatches:
            raise RuntimeError(f"Donor tensors changed while writing: {mismatches[:5]}")

        if text_config_overrides:
            target = config.get("text_config", config)
            target.update(dict(text_config_overrides))
        report = {
            "operation": "donor-tensors",
            "source_dir": str(source),
            "donor_dir": str(donor),
            "tensor_patterns": list(tensor_patterns),
            "removed_tensors": len(removed),
            "added_tensors": len(added),
            "donor_shards": written,
            "size_delta_bytes": size_delta,
            "text_config_overrides": dict(text_config_overrides or {}),
            "sha256": digests,
        }
        _finish(output, index, weight_map, size_delta, config, DONOR_REPORT_FILENAME, report)
    return report
