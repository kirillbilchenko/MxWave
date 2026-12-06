"""CLI for deriving checkpoints from an existing compressed-tensors checkpoint."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from typing import Any

from .adapters import qwen4_moe
from .compose import (
    compose_donor_tensors,
    compose_fp8_linears,
    compose_mxfp4_experts,
    compose_replace_tensors,
)

FP8_PRESETS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "qwen4-attention": (qwen4_moe.FP8_LINEAR_WEIGHT_PATTERNS, qwen4_moe.FP8_LINEAR_MODULE_PATTERNS),
    "qwen4-lm-head": (qwen4_moe.FP8_LM_HEAD_WEIGHT_PATTERNS, qwen4_moe.FP8_LM_HEAD_MODULE_PATTERNS),
    "qwen4-mtp-attention": (qwen4_moe.FP8_MTP_WEIGHT_PATTERNS, qwen4_moe.FP8_MTP_MODULE_PATTERNS),
}
MXFP4_PRESETS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "qwen4-mtp-experts": (qwen4_moe.MTP_EXPERT_BANK_PATTERNS, qwen4_moe.MTP_EXPERT_TARGET_PATTERNS),
}
DONOR_PRESETS: dict[str, tuple[tuple[str, ...], dict[str, Any]]] = {
    "qwen4-fp8-ple": (qwen4_moe.PLE_TABLE_PATTERNS, qwen4_moe.PLE_FP8_TEXT_CONFIG),
}
REPLACE_PRESETS: dict[str, tuple[str, ...]] = {
    "qwen4-decoder-experts": qwen4_moe.DECODER_EXPERT_TENSOR_PATTERNS,
}


def _key_value(text: str) -> tuple[str, Any]:
    key, sep, value = text.partition("=")
    if not sep or not key:
        raise argparse.ArgumentTypeError("expected KEY=VALUE")
    try:
        return key, json.loads(value)
    except json.JSONDecodeError:
        return key, value


def build_parser() -> argparse.ArgumentParser:
    """Build the ``mxwave-compose`` command parser."""
    parser = argparse.ArgumentParser(
        prog="mxwave-compose",
        description="Derive a new checkpoint from an existing compressed-tensors checkpoint.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    fp8 = sub.add_parser(
        "fp8-linears",
        help="Convert selected passthrough linear weights to channel-wise FP8 (W8A8 dynamic)",
    )
    fp8.add_argument("--source-dir", required=True, help="Existing compressed-tensors checkpoint")
    fp8.add_argument("--output-dir", required=True, help="New, empty output directory")
    fp8.add_argument("--preset", choices=sorted(FP8_PRESETS), help="Built-in layer selection")
    fp8.add_argument("--weight-pattern", action="append", default=[],
                     help="Full-name regex selecting .weight tensors (repeatable)")
    fp8.add_argument("--module-pattern", action="append", default=[],
                     help="Module regex written to the config group (repeatable)")

    mx = sub.add_parser(
        "mxfp4-experts",
        help="Convert selected source-precision fused expert banks to per-expert MXFP4",
    )
    mx.add_argument("--source-dir", required=True, help="Existing compressed-tensors checkpoint")
    mx.add_argument("--output-dir", required=True, help="New, empty output directory")
    mx.add_argument("--preset", choices=sorted(MXFP4_PRESETS), help="Built-in bank selection")
    mx.add_argument("--bank-pattern", action="append", default=[],
                    help="Full-name regex selecting fused expert banks (repeatable)")
    mx.add_argument("--target-pattern", action="append", default=[],
                    help="Module regex written to the config group (repeatable)")
    mx.add_argument("--device", default="cpu", help="Device for the MSE scale search")
    mx.add_argument("--activation-stats", default=None, metavar="PATH",
                    help="Per-expert activation RMS statistics for gamma-weighted MSE; "
                         "experts without an entry fall back to unweighted MSE")

    donor = sub.add_parser(
        "donor-tensors",
        help="Replace selected tensors with byte-identical tensors from a donor checkpoint",
    )
    donor.add_argument("--source-dir", required=True, help="Existing compressed-tensors checkpoint")
    donor.add_argument("--donor-dir", required=True, help="Checkpoint that supplies the tensors")
    donor.add_argument("--output-dir", required=True, help="New, empty output directory")
    donor.add_argument("--preset", choices=sorted(DONOR_PRESETS), help="Built-in tensor selection")
    donor.add_argument("--tensor-pattern", action="append", default=[],
                       help="Full-name regex selecting tensors to swap (repeatable)")
    donor.add_argument("--text-config", action="append", default=[], type=_key_value,
                       metavar="KEY=VALUE", help="Override a text_config field (repeatable)")

    replace = sub.add_parser(
        "replace-tensors",
        help="Swap selected tensors in place for the donor's same-named, same-shape tensors",
    )
    replace.add_argument("--source-dir", required=True, help="Existing compressed-tensors checkpoint")
    replace.add_argument("--donor-dir", required=True, help="Checkpoint that supplies the tensors")
    replace.add_argument("--output-dir", required=True, help="New, empty output directory")
    replace.add_argument("--preset", choices=sorted(REPLACE_PRESETS), help="Built-in tensor selection")
    replace.add_argument("--tensor-pattern", action="append", default=[],
                         help="Full-name regex selecting tensors to replace (repeatable)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run ``mxwave-compose`` and print the JSON report summary."""
    args = build_parser().parse_args(argv)
    if args.command == "fp8-linears":
        weights, modules = FP8_PRESETS[args.preset] if args.preset else ((), ())
        weights = (*weights, *args.weight_pattern)
        modules = (*modules, *args.module_pattern)
        if not weights or not modules:
            print("fp8-linears needs --preset or both --weight-pattern and --module-pattern",
                  file=sys.stderr)
            return 2
        report = compose_fp8_linears(args.source_dir, args.output_dir, weights, modules)
        report.pop("per_tensor_sqnr_db")
    elif args.command == "mxfp4-experts":
        banks, targets = MXFP4_PRESETS[args.preset] if args.preset else ((), ())
        banks = (*banks, *args.bank_pattern)
        targets = (*targets, *args.target_pattern)
        if not banks or not targets:
            print("mxfp4-experts needs --preset or both --bank-pattern and --target-pattern",
                  file=sys.stderr)
            return 2
        report = compose_mxfp4_experts(
            args.source_dir, args.output_dir, banks, targets, device=args.device,
            activation_stats=args.activation_stats,
        )
        report.pop("per_matrix_sqnr_db")
    elif args.command == "replace-tensors":
        patterns = (*(REPLACE_PRESETS[args.preset] if args.preset else ()), *args.tensor_pattern)
        if not patterns:
            print("replace-tensors needs --preset or --tensor-pattern", file=sys.stderr)
            return 2
        report = compose_replace_tensors(
            args.source_dir, args.donor_dir, args.output_dir, patterns
        )
        report.pop("sha256")
    else:
        patterns, overrides = DONOR_PRESETS[args.preset] if args.preset else ((), {})
        patterns = (*patterns, *args.tensor_pattern)
        overrides = {**overrides, **dict(args.text_config)}
        if not patterns:
            print("donor-tensors needs --preset or --tensor-pattern", file=sys.stderr)
            return 2
        report = compose_donor_tensors(
            args.source_dir, args.donor_dir, args.output_dir, patterns,
            text_config_overrides=overrides,
        )
        report.pop("sha256")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
