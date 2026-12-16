"""M4 calibration test configuration: GPU/model tests are opt-in via M5_RUN_GPU=1 (same rule as tests/causal)."""

from __future__ import annotations

import os

import pytest


def pytest_collection_modifyitems(config: pytest.Config, items: list) -> None:
    if os.environ.get("M5_RUN_GPU") == "1":
        return
    skip_gpu = pytest.mark.skip(reason="GPU/model test: set M5_RUN_GPU=1 on the workstation to run")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip_gpu)
