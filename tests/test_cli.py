"""Public command-name regression tests."""

import tomllib
from pathlib import Path

from mxwave.calibration_cli import build_parser as build_calibration_parser
from mxwave.cli import build_parser as build_quantize_parser
from mxwave.expert_cli import build_parser as build_expert_parser
from mxwave.gguf_cli import PROGRAM_NAME as GGUF_PROGRAM_NAME
from mxwave.precision_budget_cli import build_parser as build_precision_budget_parser
from mxwave.qualification_cli import build_parser as build_qualification_parser


def test_public_command_names_are_mxwave() -> None:
    assert build_calibration_parser().prog == "mxwave-calibrate"
    assert build_quantize_parser().prog == "mxwave-quantize"
    assert build_expert_parser().prog == "mxwave-quantize-experts"
    assert GGUF_PROGRAM_NAME == "mxwave-export-gguf"
    assert build_precision_budget_parser().prog == "mxwave-precision-budget"
    assert build_qualification_parser().prog == "mxwave-qualify"


def test_norm_proxy_requires_explicit_cli_opt_in() -> None:
    parser = build_quantize_parser()
    required = ["--model-dir", "source", "--output-dir", "output", "--method", "mse"]
    assert parser.parse_args(required).gamma_proxy is False
    assert parser.parse_args([*required, "--gamma-proxy"]).gamma_proxy is True
    assert parser.parse_args([*required, "--no-gamma-proxy"]).gamma_proxy is False


def test_packaged_entry_points_are_mxwave_only() -> None:
    project = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())
    assert project["project"]["scripts"] == {
        "mxwave-calibrate": "mxwave.calibration_cli:main",
        "mxwave-compose": "mxwave.compose_cli:main",
        "mxwave-export-gguf": "mxwave.gguf_cli:main",
        "mxwave-glm53": "mxwave_glm53.cli:main",
        "mxwave-precision-budget": "mxwave.precision_budget_cli:main",
        "mxwave-qualify": "mxwave.qualification_cli:main",
        "mxwave-quantize": "mxwave.cli:main",
        "mxwave-quantize-experts": "mxwave.expert_cli:main",
    }
