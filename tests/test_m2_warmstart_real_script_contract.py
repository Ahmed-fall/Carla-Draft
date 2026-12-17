import json
from pathlib import Path

import pytest


def test_warmstart_real_script_exists_and_mentions_m6_contract():
    p = Path(__file__).resolve().parents[1] / "scripts" / "train_m2_split_warmstart_real.py"
    text = p.read_text(encoding="utf-8")
    assert "build_offline_dataloader" in text
    assert "SimLingoOfflineDataset" in text
    assert "one epoch" in text.lower() or "--epochs" in text
    assert "REAL WARM-START BLOCKED" in text
    assert "synthetic" in text.lower()


def test_warmstart_real_script_cli_help_smoke():
    # Import-level smoke only (no torch/model/data execution).
    # The script itself requires torch at import; skip if unavailable.
    pytest.importorskip("torch")
    import importlib.util
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "scripts" / "train_m2_split_warmstart_real.py"
    spec = importlib.util.spec_from_file_location("train_m2_split_warmstart_real", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ap = mod.main.__globals__["argparse"].ArgumentParser  # noqa: F841
    # basic contract: script exposes main()
    assert callable(mod.main)
