"""Convert audited KDA weights before graph capture and report actual loaded storage."""

from __future__ import annotations

import functools
import importlib.metadata
import json
import os
from pathlib import Path
from typing import Any


def snapshot(worker: Any) -> dict[str, Any]:
    """Return measured allocations and complete compression coverage for this worker."""
    import torch
    from vllm.distributed import get_tensor_model_parallel_rank

    from ._runtime import model_plugin, vocab_runtime

    head = worker.model_runner.model.language_model.lm_head
    return {
        "rank": get_tensor_model_parallel_rank(), "vllm": importlib.metadata.version("vllm"),
        "cuda_allocated_bytes": torch.cuda.memory_allocated(),
        "cuda_reserved_bytes": torch.cuda.memory_reserved(),
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "experts": model_plugin.report(), "vocabulary": vocab_runtime.report(),
        "kda": worker._mxwave_kda_report,
        "max_model_len": worker.vllm_config.model_config.max_model_len,
        "kv_cache_memory_bytes": worker.vllm_config.cache_config.kv_cache_memory_bytes,
        "vocab_mode": os.environ.get("MXWAVE_GLM53_VOCAB_MODE", "all"),
        "head_weight_dtype": str(head.weight.dtype) if getattr(head, "weight", None)
        is not None else None,
        "head_method": type(head.quant_method).__name__,
        "full_model_quality_qualified": False,
        "upstream_serving_performance_qualified": False,
    }


def online_report(model: Any, output: Path, require_quantized: bool = True) -> dict[str, Any]:
    """Record which upstream method owns each KDA matrix when online quantization is used."""
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    from ._runtime.kda_policy import load_policy

    targets = load_policy(Path(os.environ["MXWAVE_GLM53_MODEL"]))
    modules = dict(model.named_modules())
    methods = {name: type(modules[name].quant_method).__name__ for name in targets}
    unquantized = [n for n in targets
                   if type(modules[n].quant_method) is UnquantizedLinearMethod]
    failed = require_quantized and bool(unquantized)
    report = {"status": "failed" if failed else "complete",
              "mode": "online" if require_quantized else "bf16-reference",
              "methods": methods, "unquantized": unquantized,
              "full_model_KL_qualified": False}
    output.write_text(json.dumps(report, indent=2) + "\n")
    if failed:
        raise RuntimeError(f"Online KDA targets left {len(unquantized)} matrices in BF16")
    return report


def install_worker() -> None:
    """Attach startup preparation without altering files inside the vLLM installation."""
    import torch
    from vllm.distributed import get_tensor_model_parallel_rank
    from vllm.v1.worker.gpu_worker import Worker

    from ._runtime.kda_mxfp8_runtime import install

    if getattr(Worker.load_model, "_mxwave_glm53", False):
        return
    original_load = Worker.load_model

    @functools.wraps(original_load)
    def load(worker: Any, *args: Any, **kwargs: Any) -> Any:
        if (worker.vllm_config.parallel_config.tensor_parallel_size != 2
                or worker.vllm_config.model_config.dtype != torch.bfloat16
                or kwargs.get("load_dummy_weights", False)):
            raise ValueError("This GLM profile requires real BF16-activation TP2 loading")
        if torch.cuda.get_device_capability() != (12, 1):
            raise ValueError("This kernel bundle requires SM121")
        result = original_load(worker, *args, **kwargs)
        root = Path(os.environ["MXWAVE_GLM53_BUNDLE"])
        reports = Path(os.environ["MXWAVE_GLM53_REPORTS"])
        reports.mkdir(parents=True, exist_ok=True)
        report_path = reports / f"kda-rank{get_tensor_model_parallel_rank()}.json"
        mode = os.environ.get("MXWAVE_GLM53_KDA_MODE", "mxfp8")
        if mode in ("online", "off"):
            worker._mxwave_kda_report = online_report(
                worker.model_runner.model, report_path, require_quantized=mode == "online")
            return result
        before = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.bfloat16)
            report = install(worker.model_runner.model, root / "rounding-reference.json", report_path)
        finally:
            torch.set_default_dtype(before)
        worker.model_runner.model_memory_usage += (
            report["cuda_allocated_after"] - report["cuda_allocated_before"])
        worker._mxwave_kda_report = report
        return result

    load._mxwave_glm53 = True  # type: ignore[attr-defined]
    Worker.load_model = load
    original_warmup = Worker.compile_or_warm_up_model

    @functools.wraps(original_warmup)
    def warmup(worker: Any, *args: Any, **kwargs: Any) -> Any:
        result = original_warmup(worker, *args, **kwargs)
        report = snapshot(worker)
        experts, vocab = report["experts"], report["vocabulary"]
        scales = [s for layer in experts["layers"] for s in layer["scales"]]
        expected_vocab = 2 if report["vocab_mode"] == "all" else 1
        if (experts["layers_seen"] != 42 or len(scales) != 84
                or any(not s.get("gpu_bytes_exact") for s in scales)
                or vocab["resident_layers"] != expected_vocab
                or vocab["dense_parameter_references_alive"]
                or report["vocab_mode"] == "embedding"
                and report["head_weight_dtype"] != "torch.bfloat16"):
            raise RuntimeError("Incomplete compression coverage or retained dense vocabulary")
        target = Path(os.environ["MXWAVE_GLM53_REPORTS"]) / f"startup-rank{report['rank']}.json"
        target.write_text(json.dumps(report, indent=2) + "\n")
        print(f"MxWave GLM startup verified on rank {report['rank']}: {target}", flush=True)
        return result

    Worker.compile_or_warm_up_model = warmup


class WorkerExtension:
    """Read-only worker RPC for recording final memory with the actual selected drafter."""

    def mxwave_memory_report(self) -> dict[str, Any]:
        """Measure current allocation after model, drafter, KV and graph initialization."""
        return snapshot(self)
