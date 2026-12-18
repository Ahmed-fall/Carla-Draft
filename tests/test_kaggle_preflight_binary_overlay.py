"""Prevent the stale Kaggle overlay that shadowed Torch in notebook Version 15."""
from pathlib import Path

import pytest

from scripts.kaggle_preflight import check_runtime_overlay


def test_current_runtime_overlay_preserves_kaggle_binaries():
    check_runtime_overlay(Path(__file__).resolve().parents[1] / "requirements-kaggle.txt")


@pytest.mark.parametrize("pin", ["torch>=2.5,<3", "torchvision>=0.26", "numpy>=2.2", "opencv_python_headless>=4.8"])
def test_stale_binary_pins_stop_before_pip(tmp_path, pin):
    requirements = tmp_path / "requirements-kaggle.txt"
    requirements.write_text("transformers==4.46.3\n" + pin + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="preserve its binary Torch/CUDA stack"):
        check_runtime_overlay(requirements)
