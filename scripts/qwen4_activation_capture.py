"""Capture routing-weighted expert activation RMS for Qwen4-MoE through the vLLM BF16 teacher.

Subcommands (run inside the vLLM container, with MxWave on PYTHONPATH):

* ``prepare-corpus``: tokenize WikiText-2 *train* into fixed-length sequences (JSONL).
* ``capture``: run prompt-only forward passes and write ``{"rms": ...}`` calibration data.

Routed IDs and weights are taken from the actual vLLM router output of every MoE layer. The
down-projection input is recomputed from the captured layer input with the teacher's BF16 expert
weights, and checked against the real fused-kernel output on sample layers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import torch

from mxwave.calibration import save_calibration_data
from mxwave.routed_calibration import RoutedLayerMoments

PREFIX = "model.language_model.layers"
_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp$")


def routed_down_inputs(
    x: torch.Tensor, ids: torch.Tensor, w13: torch.Tensor, intermediate: int
) -> torch.Tensor:
    """Return token-major ``silu(gate) * up`` rows, one per ``[token, top_k]`` route."""
    flat = ids.reshape(-1).long()
    top_k = ids.shape[1]
    out = torch.empty((flat.numel(), intermediate), dtype=torch.float32, device=x.device)
    order = torch.argsort(flat)
    counts = torch.bincount(flat, minlength=w13.shape[0]).tolist()
    start = 0
    for expert, count in enumerate(counts):
        if not count:
            continue
        rows = order[start : start + count]
        start += count
        gate_up = x[rows // top_k] @ w13[expert].T
        hidden = torch.nn.functional.silu(gate_up[:, :intermediate]) * gate_up[:, intermediate:]
        out[rows] = hidden.float()
    return out


def _validate(state: dict, layer: int, mlp: Any, output: torch.Tensor, tokens: int = 64) -> None:
    """Compare recomputed routed output (from our down inputs) with the real kernel output."""
    x, ids, weights, hidden = state["last"]
    w2 = mlp.experts.routed_experts.w2_weight
    top_k = ids.shape[1]
    n = min(tokens, x.shape[0])
    ref = torch.zeros((n, w2.shape[1]), dtype=torch.float32, device=x.device)
    for t in range(n):
        for k in range(top_k):
            h = hidden[t * top_k + k].to(w2.dtype)
            ref[t] += weights[t, k].float() * (h @ w2[int(ids[t, k])].T).float()
    got = (output[0] if isinstance(output, tuple) else output)[:n].float()
    rel = float((ref - got).norm() / got.norm().clamp_min(1e-12))
    state["validation"][layer] = rel
    if rel >= 1e-2:
        raise ValueError(f"layer {layer}: recomputed MoE output differs from kernel ({rel:.3e})")


def install_capture(model: Any, validate_layers: tuple[int, ...] = (0, 1, 19, 39)) -> dict:
    """Install process-local observers on every decoder layer's routed MoE block."""
    if hasattr(model, "_mxwave_routed_capture"):
        raise RuntimeError("A routed activation capture is already installed")
    config = model.config
    config = config.get_text_config() if hasattr(config, "get_text_config") else config
    state: dict[str, Any] = {
        "layers": {},
        "tokens": {},
        "active": None,
        "hidden": None,
        "last": None,
        "calls": {},
        "validation": {},
        "handles": [],
        "restore": [],
        "enabled": True,
        "config": (
            config.num_hidden_layers,
            config.num_experts,
            config.hidden_size,
            config.moe_intermediate_size,
        ),
    }
    _, experts, hidden_size, intermediate = state["config"]
    mlps = {}
    for name, module in model.named_modules():
        match = _LAYER_RE.search(name)
        if match and "mtp" not in name and hasattr(module, "experts") and hasattr(module, "gate"):
            mlps[int(match.group(1))] = module
    if len(mlps) != config.num_hidden_layers:
        raise ValueError(
            f"Found {len(mlps)} routed MoE blocks, expected {config.num_hidden_layers}"
        )

    for layer, mlp in mlps.items():
        fused = mlp.experts
        router, weights_owner = fused.router, fused.routed_experts
        if weights_owner.w13_weight.shape[1:] != (2 * intermediate, hidden_size):
            raise ValueError("Unexpected w13 layout; teacher must use unpermuted BF16 weights")

        def pre(_m, args, kwargs, *, layer=layer):
            x = args[0] if args else kwargs["hidden_states"]
            if x.ndim != 2 or x.shape[1] != hidden_size:
                raise ValueError("Unexpected MoE input layout")
            state["active"], state["hidden"], state["last"] = layer, x, None
            if state["enabled"]:
                state["tokens"][layer] = state["tokens"].get(layer, 0) + x.shape[0]

        original = router.select_experts

        @torch.no_grad()
        def select(*args, _orig=original, layer=layer, weights_owner=weights_owner, **kwargs):
            weights, ids = _orig(*args, **kwargs)
            if not state["enabled"]:
                return weights, ids
            x = state["hidden"]
            if state["active"] != layer or x is None or x.shape[0] != ids.shape[0]:
                raise ValueError(f"layer {layer}: routing does not match observed MoE input")
            if layer not in state["layers"]:
                state["layers"][layer] = RoutedLayerMoments.create(
                    experts, hidden_size, intermediate, x.device
                )
            moments = state["layers"][layer]
            moments.update_inputs(x, ids, weights)
            down = routed_down_inputs(x, ids, weights_owner.w13_weight, intermediate)
            moments.update_down(down, ids, weights)
            state["last"] = (x, ids, weights, down)
            return weights, ids

        router.select_experts = select
        state["restore"].append(lambda r=router, o=original: setattr(r, "select_experts", o))
        state["handles"].append(mlp.register_forward_pre_hook(pre, with_kwargs=True))
        state["handles"].append(
            fused.register_forward_hook(
                lambda _m, _i, out, layer=layer, mlp=mlp: _expert_post(
                    state, layer, mlp, out, validate_layers
                )
            )
        )
    model._mxwave_routed_capture = state
    return {"status": "installed", "layers": len(mlps), "experts": experts}


def _expert_post(state: dict, layer: int, mlp: Any, out: Any, validate_layers: tuple[int, ...]):
    if state["enabled"] and state["last"] is not None:
        state["calls"][layer] = state["calls"].get(layer, 0) + 1
        if layer in validate_layers and layer not in state["validation"]:
            _validate(state, layer, mlp, out)


def finish_capture(model: Any, *, path: str, metadata: dict[str, str]) -> dict:
    """Write observed RMS targets plus a JSON report; unobserved targets are listed."""
    state = model._mxwave_routed_capture
    state["enabled"] = False
    layers_n, experts, _, _ = state["config"]
    if len(state["layers"]) != layers_n:
        raise ValueError("Calibration did not execute every decoder layer")
    stats: dict[str, torch.Tensor] = {}
    layers, unobserved = [], []
    for index, moments in sorted(state["layers"].items()):
        values, report = moments.finalize(index)
        old = f"model.layers.{index}."
        stats.update({k.replace(old, f"{PREFIX}.{index}.", 1): v for k, v in values.items()})
        report["retained_unweighted_targets"] = [
            k.replace(old, f"{PREFIX}.{index}.", 1) for k in report["retained_unweighted_targets"]
        ]
        unobserved += report["retained_unweighted_targets"]
        report["input_tokens"] = state["tokens"][index]
        report["moe_calls"] = state["calls"].get(index, 0)
        report["unobserved_experts"] = sorted(
            {
                int(k.split(".mlp.experts.")[1].split(".")[0])
                for k in report["retained_unweighted_targets"]
            }
        )
        layers.append(report)
    metadata = {
        **metadata,
        "policy": "qwen4-routed-experts",
        "statistics_teacher": "BF16 original",
        "routing_weighting": "actual vLLM router top-k IDs and squared router weights",
        "down_inputs": "silu(x@gate_E.T)*(x@up_E.T) from BF16 expert weights; "
        "validated against fused-kernel output",
        "gamma_normalization": "per-target maximum; objective-preserving scalar normalization",
        "out_of_scope": "mtp.layers.0 experts stay uncalibrated",
        "unobserved_targets": "retain the previous unweighted quantized payloads",
    }
    save_calibration_data(path, {"rms": stats}, metadata)
    expected = layers_n * experts * 3
    report = {
        "status": "passed",
        "calibrated_targets": len(stats),
        "expected_targets": expected,
        "unobserved_targets": unobserved,
        "layers": layers,
        "validation_relative_error": {str(k): v for k, v in state["validation"].items()},
        "file_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        "capture_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "metadata": metadata,
    }
    Path(path).with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    for handle in state["handles"]:
        handle.remove()
    for restore in state["restore"]:
        restore()
    del model._mxwave_routed_capture
    return {
        k: report[k] for k in ("status", "calibrated_targets", "expected_targets", "file_sha256")
    }


def prepare_corpus(model: str, out: str, sequences: int, seq_len: int) -> None:
    """Tokenize WikiText-2 train text into ``sequences`` chunks of ``seq_len`` tokens."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    parquet = hf_hub_download(
        "Salesforce/wikitext",
        "wikitext-2-raw-v1/train-00000-of-00001.parquet",
        repo_type="dataset",
    )
    text = "".join(pq.read_table(parquet).column("text").to_pylist())
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(ids) < sequences * seq_len:
        raise ValueError(f"Corpus has only {len(ids)} tokens")
    with open(out, "w") as handle:
        handle.writelines(
            json.dumps({"token_ids": ids[i * seq_len : (i + 1) * seq_len]}) + "\n"
            for i in range(sequences)
        )
    print(f"wrote {sequences} x {seq_len} tokens to {out} (source tokens: {len(ids)})")


def capture(args: argparse.Namespace) -> None:
    """Run the BF16 teacher over the corpus and write calibration statistics."""
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    from vllm import LLM, SamplingParams

    rows = [json.loads(line)["token_ids"] for line in Path(args.corpus).read_text().splitlines()]
    started = time.time()
    llm = LLM(
        model=args.model,
        trust_remote_code=True,
        enforce_eager=True,
        max_model_len=4096,
        gpu_memory_utilization=args.gpu_util,
        enable_prefix_caching=False,
        max_num_batched_tokens=4096,
        moe_backend=args.moe_backend,
        engram_config={"disk_offload": True},
        seed=0,
    )
    print(llm.apply_model(install_capture))
    llm.generate([{"prompt_token_ids": r} for r in rows], SamplingParams(max_tokens=1))
    metadata = {
        "teacher": "BF16 original (Qwen4MoeForConditionalGeneration)",
        "corpus": args.corpus_name,
        "num_sequences": str(len(rows)),
        "seq_len": str(len(rows[0])),
        "total_tokens": str(sum(map(len, rows))),
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    print(llm.apply_model(lambda m: finish_capture(m, path=args.output, metadata=metadata)))
    print(f"wall_seconds={time.time() - started:.0f}")


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    prep = sub.add_parser("prepare-corpus")
    prep.add_argument("--model", required=True)
    prep.add_argument("--out", required=True)
    prep.add_argument("--sequences", type=int, default=256)
    prep.add_argument("--seq-len", type=int, default=512)
    cap = sub.add_parser("capture")
    cap.add_argument("--model", required=True)
    cap.add_argument("--corpus", required=True)
    cap.add_argument("--corpus-name", default="WikiText-2 raw train (Salesforce/wikitext)")
    cap.add_argument("--output", required=True)
    cap.add_argument("--gpu-util", type=float, default=0.78)
    cap.add_argument("--moe-backend", default="triton")
    args = parser.parse_args()
    if args.cmd == "prepare-corpus":
        prepare_corpus(args.model, args.out, args.sequences, args.seq_len)
    else:
        capture(args)


if __name__ == "__main__":
    main()
