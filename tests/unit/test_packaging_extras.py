# -----------------------------------------------------------------------------
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
# -----------------------------------------------------------------------------
"""Verify the CPU and CUDA extraction dependency closures."""

import subprocess
from pathlib import Path

import pytest
from packaging.requirements import Requirement

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("extra", "runtime", "other_runtime"),
    [("text-extraction", "onnxruntime", "onnxruntime-gpu"), ("text-extraction-cuda", "onnxruntime-gpu", "onnxruntime")],
)
def test_extraction_extra_selects_onnx_runtime(extra, runtime, other_runtime):
    """Both extras retain core dependencies and select their respective ONNX runtime."""
    result = subprocess.run(
        ["uv", "export", "--locked", "--offline", "--extra", extra, "--no-hashes", "--no-header", "--no-annotate"],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    packages = {
        Requirement(line).name for line in result.stdout.splitlines() if line and not line.startswith(("#", "-"))
    }
    assert {"langchain", "ragas", "docling-ibm-models", "rapidocr", runtime} <= packages
    assert other_runtime not in packages
