"""Tests for deriving checkpoints with FP8 linears and donor tensors."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from mxwave.adapters import qwen4_moe
from mxwave.calibration import save_calibration_data
from mxwave.compose import (
    FP8_LINEAR_GROUP_NAME,
    MXFP4_EXPERT_GROUP_NAME,
    compose_donor_tensors,
    compose_fp8_linears,
    compose_mxfp4_experts,
    compose_replace_tensors,
    quantize_fp8_channelwise,
)
from mxwave.compose_cli import main
from mxwave.core import quantize_mxfp4

PREFIX = "model.language_model.layers.0"
QKV = f"{PREFIX}.linear_attn.in_proj_qkv"
Z = f"{PREFIX}.linear_attn.in_proj_z"
INDEXER = f"{PREFIX}.self_attn.indexer.index_qk_proj"
PLE = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"


def _write_checkpoint(root: Path) -> None:
    root.mkdir()
    generator = torch.Generator().manual_seed(0)
    shard_a = {
        f"{QKV}.weight": torch.randn(64, 32, generator=generator).to(torch.bfloat16),
        f"{Z}.weight": torch.randn(32, 32, generator=generator).to(torch.bfloat16),
        f"{INDEXER}.weight": torch.randn(16, 32, generator=generator).to(torch.bfloat16),
    }
    shard_b = {
        f"{PLE}.shard_0.weight": torch.randn(8, 4, generator=generator).to(torch.bfloat16),
        f"{PLE}.shard_1.weight": torch.randn(8, 4, generator=generator).to(torch.bfloat16),
    }
    shard_c = {"lm_head.weight": torch.randn(8, 32, generator=generator).to(torch.bfloat16)}
    weight_map: dict[str, str] = {}
    for name, tensors in (("model-a.safetensors", shard_a), ("model-b.safetensors", shard_b),
                          ("model-c.safetensors", shard_c)):
        save_file(tensors, str(root / name))
        weight_map.update(dict.fromkeys(tensors, name))
    total = sum(t.numel() * 2 for s in (shard_a, shard_b, shard_c) for t in s.values())
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map})
    )
    (root / "config.json").write_text(json.dumps({
        "model_type": "qwen4_moe",
        "text_config": {"model_type": "qwen4_moe_text"},
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "format": "mxfp4-pack-quantized",
            "config_groups": {"group_0": {"targets": ["re:.*experts.*"]}},
            "ignore": ["lm_head", QKV, Z, INDEXER],
        },
    }))
    (root / "tokenizer_config.json").write_text("{}")


def _write_donor(root: Path) -> dict[str, torch.Tensor]:
    root.mkdir()
    generator = torch.Generator().manual_seed(1)
    tensors = {
        f"{PLE}.shard_0.weight": torch.randn(8, 4, generator=generator).to(torch.float8_e4m3fn),
        f"{PLE}.shard_1.weight": torch.randn(8, 4, generator=generator).to(torch.float8_e4m3fn),
        f"{PLE}.weight_scale": torch.tensor([0.5], dtype=torch.bfloat16),
        "unrelated.weight": torch.zeros(2, 2, dtype=torch.bfloat16),
    }
    save_file(tensors, str(root / "donor.safetensors"))
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(tensors, "donor.safetensors")})
    )
    return tensors


def _read(root: Path, name: str) -> torch.Tensor:
    index = json.loads((root / "model.safetensors.index.json").read_text())
    with safe_open(str(root / index["weight_map"][name]), "pt") as handle:
        return handle.get_tensor(name)


def test_quantize_fp8_channelwise_reconstructs_rows() -> None:
    weight = torch.randn(32, 64).to(torch.bfloat16)
    quantized, scale, sqnr = quantize_fp8_channelwise(weight)
    assert quantized.dtype == torch.float8_e4m3fn
    assert scale.shape == (32, 1) and scale.dtype == torch.bfloat16
    assert 25.0 < sqnr < math.inf
    with pytest.raises(ValueError, match="two-dimensional"):
        quantize_fp8_channelwise(torch.zeros(2, 2, 2))


def test_fp8_linears_rewrites_only_selected_shards(tmp_path: Path) -> None:
    source, output = tmp_path / "src", tmp_path / "out"
    _write_checkpoint(source)
    report = compose_fp8_linears(
        source, output, qwen4_moe.FP8_LINEAR_WEIGHT_PATTERNS, qwen4_moe.FP8_LINEAR_MODULE_PATTERNS
    )

    assert report["fp8_tensors"] == 2
    assert report["rewritten_shards"] == ["model-a.safetensors"]
    assert _read(output, f"{QKV}.weight").dtype == torch.float8_e4m3fn
    assert _read(output, f"{QKV}.weight_scale").shape == (64, 1)
    assert _read(output, f"{INDEXER}.weight").dtype == torch.bfloat16
    for untouched in ("model-b.safetensors", "model-c.safetensors"):
        assert (output / untouched).read_bytes() == (source / untouched).read_bytes()
    assert (output / "tokenizer_config.json").exists()

    quantization = json.loads((output / "config.json").read_text())["quantization_config"]
    assert quantization["format"] == "mixed-precision"
    assert quantization["config_groups"]["group_0"]["format"] == "mxfp4-pack-quantized"
    group = quantization["config_groups"][FP8_LINEAR_GROUP_NAME]
    assert group["weights"]["strategy"] == "channel"
    assert group["input_activations"]["dynamic"] is True
    assert set(quantization["ignore"]) == {"lm_head", INDEXER}

    index = json.loads((output / "model.safetensors.index.json").read_text())
    source_index = json.loads((source / "model.safetensors.index.json").read_text())
    assert index["metadata"]["total_size"] == source_index["metadata"]["total_size"] + report["size_delta_bytes"]
    assert report["size_delta_bytes"] < 0
    assert json.loads((output / "mxwave-fp8-linears.json").read_text())["sqnr_db_min"] > 25.0


def test_fp8_linears_rejects_already_quantized_or_unmatched_modules(tmp_path: Path) -> None:
    source = tmp_path / "src"
    _write_checkpoint(source)
    config = json.loads((source / "config.json").read_text())
    config["quantization_config"]["ignore"].remove(QKV)
    (source / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="not a source-precision passthrough"):
        compose_fp8_linears(source, tmp_path / "out1", qwen4_moe.FP8_LINEAR_WEIGHT_PATTERNS,
                            qwen4_moe.FP8_LINEAR_MODULE_PATTERNS)
    with pytest.raises(ValueError, match="No module pattern matches"):
        compose_fp8_linears(source, tmp_path / "out2", (rf"{Z}\.weight",), (r"^nothing$",))
    with pytest.raises(ValueError, match="No tensors matched"):
        compose_fp8_linears(source, tmp_path / "out3", (r"missing\.weight",), (r".*",))


def test_fp8_linears_refuses_a_non_empty_output(tmp_path: Path) -> None:
    source, output = tmp_path / "src", tmp_path / "out"
    _write_checkpoint(source)
    output.mkdir()
    (output / "existing").write_text("x")
    with pytest.raises(FileExistsError, match="not empty"):
        compose_fp8_linears(source, output, qwen4_moe.FP8_LINEAR_WEIGHT_PATTERNS,
                            qwen4_moe.FP8_LINEAR_MODULE_PATTERNS)


def test_donor_tensors_copy_is_byte_identical(tmp_path: Path) -> None:
    source, donor, output = tmp_path / "src", tmp_path / "donor", tmp_path / "out"
    _write_checkpoint(source)
    donor_tensors = _write_donor(donor)
    report = compose_donor_tensors(
        source, donor, output, qwen4_moe.PLE_TABLE_PATTERNS,
        text_config_overrides=qwen4_moe.PLE_FP8_TEXT_CONFIG,
    )

    assert report["removed_tensors"] == 2 and report["added_tensors"] == 3
    for name in (f"{PLE}.shard_0.weight", f"{PLE}.shard_1.weight", f"{PLE}.weight_scale"):
        assert torch.equal(_read(output, name).view(torch.uint8), donor_tensors[name].view(torch.uint8))
    index = json.loads((output / "model.safetensors.index.json").read_text())
    assert "unrelated.weight" not in index["weight_map"]
    assert not (output / "model-b.safetensors").exists()
    assert (output / "model-a.safetensors").read_bytes() == (source / "model-a.safetensors").read_bytes()
    config = json.loads((output / "config.json").read_text())
    assert config["text_config"]["ple_embedding_dtype"] == "float8_e4m3fn"


def test_cli_runs_both_presets(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source, donor = tmp_path / "src", tmp_path / "donor"
    _write_checkpoint(source)
    _write_donor(donor)
    assert main(["fp8-linears", "--source-dir", str(source), "--output-dir", str(tmp_path / "fp8"),
                 "--preset", "qwen4-attention"]) == 0
    assert json.loads(capsys.readouterr().out)["fp8_tensors"] == 2
    assert main(["donor-tensors", "--source-dir", str(tmp_path / "fp8"), "--donor-dir", str(donor),
                 "--output-dir", str(tmp_path / "both"), "--preset", "qwen4-fp8-ple"]) == 0
    assert json.loads(capsys.readouterr().out)["added_tensors"] == 3
    assert main(["fp8-linears", "--source-dir", str(source), "--output-dir", str(tmp_path / "x")]) == 2


@pytest.mark.parametrize("shard_name", ["../model-a.safetensors", "sub/model-a.safetensors", "missing.safetensors"])
def test_unsafe_or_missing_shard_names_are_rejected(tmp_path: Path, shard_name: str) -> None:
    source = tmp_path / "src"
    _write_checkpoint(source)
    index = json.loads((source / "model.safetensors.index.json").read_text())
    index["weight_map"][f"{QKV}.weight"] = shard_name
    (source / "model.safetensors.index.json").write_text(json.dumps(index))
    with pytest.raises(ValueError, match="Unsafe or missing shard name"):
        compose_fp8_linears(source, tmp_path / "out", qwen4_moe.FP8_LINEAR_WEIGHT_PATTERNS,
                            qwen4_moe.FP8_LINEAR_MODULE_PATTERNS)


def test_symlinks_escaping_the_source_are_refused(tmp_path: Path) -> None:
    source = tmp_path / "src"
    _write_checkpoint(source)
    secret = tmp_path / "secret.txt"
    secret.write_text("private")
    (source / "notes.txt").symlink_to(secret)
    output = tmp_path / "out"
    with pytest.raises(ValueError, match="symlink target is outside"):
        compose_fp8_linears(source, output, qwen4_moe.FP8_LINEAR_WEIGHT_PATTERNS,
                            qwen4_moe.FP8_LINEAR_MODULE_PATTERNS)
    assert not (output / "notes.txt").exists()


def test_symlinks_inside_the_source_are_allowed(tmp_path: Path) -> None:
    source = tmp_path / "src"
    _write_checkpoint(source)
    (source / "tokenizer_alias.json").symlink_to(source / "tokenizer_config.json")
    compose_fp8_linears(source, tmp_path / "out", qwen4_moe.FP8_LINEAR_WEIGHT_PATTERNS,
                        qwen4_moe.FP8_LINEAR_MODULE_PATTERNS)
    assert (tmp_path / "out" / "tokenizer_alias.json").read_text() == "{}"


def test_fp8_quantization_uses_the_stored_bf16_scale() -> None:
    """The reported SQNR is what the stored (BF16) scales reconstruct."""
    weight = torch.randn(256, 512, generator=torch.Generator().manual_seed(4)) * 0.02
    quantized, scale, sqnr = quantize_fp8_channelwise(weight.to(torch.bfloat16))
    values = weight.to(torch.bfloat16).float()
    noise = values - quantized.float() * scale.float()
    assert sqnr == pytest.approx(10 * math.log10(values.pow(2).sum() / noise.pow(2).sum()), abs=1e-3)


def test_chunked_fp8_quantization_matches_single_pass() -> None:
    weight = torch.randn(37, 64).to(torch.bfloat16)
    whole = quantize_fp8_channelwise(weight, chunk_rows=1024)
    chunked = quantize_fp8_channelwise(weight, chunk_rows=5)
    assert torch.equal(whole[0].view(torch.uint8), chunked[0].view(torch.uint8))
    assert torch.equal(whole[1], chunked[1])
    assert whole[2] == pytest.approx(chunked[2], abs=1e-6)
    with pytest.raises(ValueError, match="chunk_rows"):
        quantize_fp8_channelwise(weight, chunk_rows=0)


MTP_EXPERTS = "mtp.layers.0.mlp.experts"
MTP_Q = "mtp.layers.0.self_attn.q_proj"


def _add_mtp(root: Path) -> dict[str, torch.Tensor]:
    """Add an MTP shard (4 experts, hidden 64, intermediate 32) ignored by regex and name."""
    generator = torch.Generator().manual_seed(2)
    tensors = {
        f"{MTP_EXPERTS}.gate_up_proj": torch.randn(4, 64, 64, generator=generator).to(torch.bfloat16),
        f"{MTP_EXPERTS}.down_proj": torch.randn(4, 64, 32, generator=generator).to(torch.bfloat16),
        f"{MTP_Q}.weight": torch.randn(64, 64, generator=generator).to(torch.bfloat16),
        "mtp.fc_embedding.weight": torch.randn(64, 64, generator=generator).to(torch.bfloat16),
    }
    save_file(tensors, str(root / "model-d.safetensors"))
    index = json.loads((root / "model.safetensors.index.json").read_text())
    index["weight_map"].update(dict.fromkeys(tensors, "model-d.safetensors"))
    index["metadata"]["total_size"] += sum(t.numel() * 2 for t in tensors.values())
    (root / "model.safetensors.index.json").write_text(json.dumps(index))
    config = json.loads((root / "config.json").read_text())
    quantization = config["quantization_config"]
    quantization["config_groups"]["group_0"]["weights"] = {
        "num_bits": 4, "type": "float", "group_size": 32, "strategy": "group",
    }
    quantization["ignore"] += ["re:.*mtp.*", MTP_Q, "mtp.fc_embedding"]
    (root / "config.json").write_text(json.dumps(config))
    return tensors


def test_mxfp4_experts_unfuses_and_quantizes_the_mtp_bank(tmp_path: Path) -> None:
    source, output = tmp_path / "src", tmp_path / "out"
    _write_checkpoint(source)
    source_tensors = _add_mtp(source)
    report = compose_mxfp4_experts(
        source, output, qwen4_moe.MTP_EXPERT_BANK_PATTERNS, qwen4_moe.MTP_EXPERT_TARGET_PATTERNS
    )

    assert report["expert_matrices"] == 12 and report["rewritten_shards"] == ["model-d.safetensors"]
    assert report["sqnr_db_min"] > 15.0
    index = json.loads((output / "model.safetensors.index.json").read_text())
    assert f"{MTP_EXPERTS}.gate_up_proj" not in index["weight_map"]
    gate_up = source_tensors[f"{MTP_EXPERTS}.gate_up_proj"]
    expected = quantize_mxfp4(gate_up[2, 32:], scale_percentile=99.5, method="mse", mse_clip_depth=4)
    assert torch.equal(_read(output, f"{MTP_EXPERTS}.2.up_proj.weight_packed"), expected[0])
    assert torch.equal(_read(output, f"{MTP_EXPERTS}.2.up_proj.weight_scale"), expected[1])
    assert _read(output, f"{MTP_EXPERTS}.3.down_proj.weight_packed").shape == (64, 16)
    assert _read(output, f"{MTP_Q}.weight").dtype == torch.bfloat16
    assert (output / "model-a.safetensors").read_bytes() == (source / "model-a.safetensors").read_bytes()

    quantization = json.loads((output / "config.json").read_text())["quantization_config"]
    group = quantization["config_groups"][MXFP4_EXPERT_GROUP_NAME]
    assert group["format"] == "mxfp4-pack-quantized" and group["weights"]["num_bits"] == 4
    assert "re:.*mtp.*" not in quantization["ignore"]
    assert {MTP_Q, "mtp.fc_embedding"} <= set(quantization["ignore"])
    assert not any(entry.startswith(f"{MTP_EXPERTS}.") for entry in quantization["ignore"])


def test_mtp_presets_compose_fp8_linears_twice_into_one_group(tmp_path: Path) -> None:
    source, head, mtp = tmp_path / "src", tmp_path / "head", tmp_path / "mtp"
    _write_checkpoint(source)
    _add_mtp(source)
    compose_fp8_linears(source, head, qwen4_moe.FP8_LM_HEAD_WEIGHT_PATTERNS,
                        qwen4_moe.FP8_LM_HEAD_MODULE_PATTERNS)
    report = compose_fp8_linears(head, mtp, qwen4_moe.FP8_MTP_WEIGHT_PATTERNS,
                                 qwen4_moe.FP8_MTP_MODULE_PATTERNS)

    assert report["fp8_tensors"] == 1
    assert _read(mtp, f"{MTP_Q}.weight").dtype == torch.float8_e4m3fn
    quantization = json.loads((mtp / "config.json").read_text())["quantization_config"]
    targets = quantization["config_groups"][FP8_LINEAR_GROUP_NAME]["targets"]
    assert len(targets) == 1 + len(qwen4_moe.FP8_MTP_MODULE_PATTERNS)
    assert MTP_Q not in quantization["ignore"] and "re:.*mtp.*" not in quantization["ignore"]
    assert "mtp.fc_embedding" in quantization["ignore"]
    assert any(re.fullmatch(t[3:], "model.layers.0.self_attn.q_proj") for t in targets)


def test_mxfp4_experts_rejects_non_bank_selections(tmp_path: Path) -> None:
    source = tmp_path / "src"
    _write_checkpoint(source)
    _add_mtp(source)
    with pytest.raises(ValueError, match="only fused expert banks"):
        compose_mxfp4_experts(source, tmp_path / "o1", (rf"{MTP_Q}\.weight",), (r".*",))
    with pytest.raises(ValueError, match="No target pattern matches"):
        compose_mxfp4_experts(source, tmp_path / "o2", qwen4_moe.MTP_EXPERT_BANK_PATTERNS,
                              (r"^nothing$",))


def test_cli_lm_head_preset_converts_only_the_head(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source, output = tmp_path / "src", tmp_path / "head"
    _write_checkpoint(source)
    assert main(["fp8-linears", "--source-dir", str(source), "--output-dir", str(output),
                 "--preset", "qwen4-lm-head"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["fp8_tensors"] == 1
    assert report["rewritten_shards"] == ["model-c.safetensors"]
    assert _read(output, "lm_head.weight").dtype == torch.float8_e4m3fn
    assert _read(output, "lm_head.weight_scale").shape == (8, 1)
    assert _read(output, f"{QKV}.weight").dtype == torch.bfloat16
    quantization = json.loads((output / "config.json").read_text())["quantization_config"]
    assert "lm_head" not in quantization["ignore"]


def _mtp_gamma(width: int) -> torch.Tensor:
    gamma = torch.full((width,), 1e-3)
    gamma[0::32] = 1.0
    return gamma


def test_mxfp4_experts_use_activation_stats_and_report_fallbacks(tmp_path: Path) -> None:
    source = tmp_path / "src"
    _write_checkpoint(source)
    source_tensors = _add_mtp(source)
    covered = f"{MTP_EXPERTS}.2.up_proj"
    stats = {
        f"{covered}.weight": _mtp_gamma(64),
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight": _mtp_gamma(64),
    }
    stats_path = tmp_path / "stats.safetensors"
    save_calibration_data(stats_path, {"rms": stats}, {})

    plain = compose_mxfp4_experts(
        source, tmp_path / "plain", qwen4_moe.MTP_EXPERT_BANK_PATTERNS,
        qwen4_moe.MTP_EXPERT_TARGET_PATTERNS,
    )
    report = compose_mxfp4_experts(
        source, tmp_path / "out", qwen4_moe.MTP_EXPERT_BANK_PATTERNS,
        qwen4_moe.MTP_EXPERT_TARGET_PATTERNS, activation_stats=stats_path,
    )
    assert plain["calibration"] == {"kind": "none"}
    assert report["scale_search"]["method"] == "gamma-weighted-mse"
    assert report["calibration"]["calibrated_targets"] == 1
    assert report["calibration"]["fallback_targets"] == 11
    assert report["calibration"]["out_of_scope_stat_tensors"] == 1

    up = source_tensors[f"{MTP_EXPERTS}.gate_up_proj"][2, 32:]
    expected = quantize_mxfp4(up, method="mse", mse_clip_depth=4, gamma=_mtp_gamma(64))
    assert torch.equal(_read(tmp_path / "out", f"{covered}.weight_packed"), expected[0])
    assert torch.equal(_read(tmp_path / "out", f"{covered}.weight_scale"), expected[1])
    assert not torch.equal(
        _read(tmp_path / "out", f"{covered}.weight_scale"),
        _read(tmp_path / "plain", f"{covered}.weight_scale"),
    )
    other = f"{MTP_EXPERTS}.0.gate_proj.weight_scale"
    assert torch.equal(_read(tmp_path / "out", other), _read(tmp_path / "plain", other))


def test_mxfp4_experts_reject_stats_for_unknown_mtp_experts(tmp_path: Path) -> None:
    source = tmp_path / "src"
    _write_checkpoint(source)
    _add_mtp(source)
    stats_path = tmp_path / "stats.safetensors"
    save_calibration_data(
        stats_path, {"rms": {f"{MTP_EXPERTS}.9.up_proj.weight": _mtp_gamma(64)}}, {}
    )
    with pytest.raises(ValueError, match="match no expert module"):
        compose_mxfp4_experts(
            source, tmp_path / "out", qwen4_moe.MTP_EXPERT_BANK_PATTERNS,
            qwen4_moe.MTP_EXPERT_TARGET_PATTERNS, activation_stats=stats_path,
        )
    assert not (tmp_path / "out").exists()


DECODER_EXPERTS = "model.language_model.layers.{layer}.mlp.experts"


def _write_expert_checkpoint(
    root: Path, seed: int, *, drop: str | None = None, dtype_swap: str | None = None,
    reshape: str | None = None,
) -> dict[str, torch.Tensor]:
    """Two decoder layers of packed MXFP4 experts (one shard each) plus unrelated tensors."""
    root.mkdir()
    generator = torch.Generator().manual_seed(seed)
    shards: dict[str, dict[str, torch.Tensor]] = {}
    for layer in range(2):
        tensors: dict[str, torch.Tensor] = {}
        for expert in range(2):
            for projection in ("gate_proj", "up_proj", "down_proj"):
                module = f"{DECODER_EXPERTS.format(layer=layer)}.{expert}.{projection}"
                tensors[f"{module}.weight_packed"] = torch.randint(
                    0, 255, (8, 16), generator=generator, dtype=torch.uint8
                )
                tensors[f"{module}.weight_scale"] = torch.randint(
                    100, 130, (8, 1), generator=generator, dtype=torch.uint8
                )
        shards[f"model-{layer}.safetensors"] = tensors
    shards["model-0.safetensors"]["model.language_model.layers.0.mlp.gate.weight"] = torch.zeros(
        2, 4, dtype=torch.bfloat16
    )
    shards["model-0.safetensors"]["mtp.layers.0.mlp.experts.0.up_proj.weight_packed"] = (
        torch.ones(8, 16, dtype=torch.uint8)
    )
    weight_map: dict[str, str] = {}
    flat: dict[str, torch.Tensor] = {}
    for name, tensors in shards.items():
        if drop is not None:
            tensors.pop(drop, None)
        if dtype_swap in tensors:
            tensors[dtype_swap] = tensors[dtype_swap].to(torch.int8)
        if reshape in tensors:
            tensors[reshape] = tensors[reshape].reshape(16, 8)
        save_file(tensors, str(root / name))
        weight_map.update(dict.fromkeys(tensors, name))
        flat.update(tensors)
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 1}, "weight_map": weight_map})
    )
    (root / "config.json").write_text(json.dumps({
        "quantization_config": {"quant_method": "compressed-tensors", "ignore": []},
        "text_config": {"hidden_size": 4},
    }))
    (root / "tokenizer_config.json").write_text("{}")
    return flat


def _shard_1_keys(root: Path) -> set[str]:
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    return {name for name, shard in index.items() if shard == "model-1.safetensors"}


def test_replace_tensors_swaps_only_decoder_expert_tensors_in_place(tmp_path: Path) -> None:
    source, donor, output = tmp_path / "src", tmp_path / "donor", tmp_path / "out"
    old = _write_expert_checkpoint(source, seed=0)
    new = _write_expert_checkpoint(donor, seed=1)
    # One donor tensor is identical so the report separates changed from identical.
    same = f"{DECODER_EXPERTS.format(layer=1)}.1.down_proj.weight_scale"
    shard = {k: v for k, v in new.items() if k in _shard_1_keys(donor)}
    shard[same] = old[same]
    save_file(shard, str(donor / "model-1.safetensors"))
    new[same] = old[same]

    report = compose_replace_tensors(source, donor, output, qwen4_moe.DECODER_EXPERT_TENSOR_PATTERNS)
    assert report["replaced_tensors"] == 24 and report["identical_tensors"] == 1
    assert report["changed_tensors"] == 23
    assert report["rewritten_shards"] == ["model-0.safetensors", "model-1.safetensors"]
    assert report["size_delta_bytes"] == 0

    for name, tensor in new.items():
        if name.startswith("model.language_model.layers") and ".experts." in name:
            assert torch.equal(_read(output, name), tensor), name
    # Non-expert tensors, including MTP experts, keep the source bytes.
    for name in ("model.language_model.layers.0.mlp.gate.weight",
                 "mtp.layers.0.mlp.experts.0.up_proj.weight_packed"):
        assert torch.equal(_read(output, name), old[name])
    assert (json.loads((output / "model.safetensors.index.json").read_text())
            == json.loads((source / "model.safetensors.index.json").read_text()))
    assert json.loads((output / "config.json").read_text()) == json.loads(
        (source / "config.json").read_text()
    )
    assert (output / "mxwave-replace-tensors.json").is_file()


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"drop": f"{DECODER_EXPERTS.format(layer=1)}.0.up_proj.weight_scale"}, "selections differ"),
        ({"dtype_swap": f"{DECODER_EXPERTS.format(layer=0)}.0.up_proj.weight_scale"}, "donor is"),
        ({"reshape": f"{DECODER_EXPERTS.format(layer=0)}.1.down_proj.weight_packed"}, "donor is"),
    ],
)
def test_replace_tensors_requires_identical_names_shapes_and_dtypes(
    tmp_path: Path, kwargs: dict[str, str], message: str
) -> None:
    source, donor, output = tmp_path / "src", tmp_path / "donor", tmp_path / "out"
    _write_expert_checkpoint(source, seed=0)
    _write_expert_checkpoint(donor, seed=1, **kwargs)
    with pytest.raises(ValueError, match=message):
        compose_replace_tensors(source, donor, output, qwen4_moe.DECODER_EXPERT_TENSOR_PATTERNS)
    assert not output.exists() or not any(output.iterdir())


def test_cli_replace_tensors_preset(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source, donor = tmp_path / "src", tmp_path / "donor"
    _write_expert_checkpoint(source, seed=0)
    _write_expert_checkpoint(donor, seed=1)
    assert main(["replace-tensors", "--source-dir", str(source), "--donor-dir", str(donor),
                 "--output-dir", str(tmp_path / "out"), "--preset", "qwen4-decoder-experts"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["replaced_tensors"] == 24 and "sha256" not in report
    assert main(["replace-tensors", "--source-dir", str(source), "--donor-dir", str(donor),
                 "--output-dir", str(tmp_path / "x")]) == 2
