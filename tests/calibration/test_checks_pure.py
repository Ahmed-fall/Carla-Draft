"""Setup-check pieces that run without a SimLingo checkout (command table, CLI argument handling)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from drivesplit.calibration import checks as C


@pytest.mark.parametrize(
    "args,expected",
    [
        ((1, 4, (23.4, -3)), "Command: go left at the next intersection in 23 meter then follow the road."),
        ((4, 4, (23.4, -3)), "Command: follow the road."),
        ((5, 5, (8, 0)), "Command: do a lane change to the left in 8 meter."),
    ],
)
def test_a3_brief_examples(args, expected):
    assert C.EXPECTED_COMMANDS[(args[0], args[1])](args[2]) == expected


def test_a3_table_covers_all_36():
    assert len(C.EXPECTED_COMMANDS) == 36


def test_cli_bad_hydra_path_exits_2(tmp_path, capsys):
    spec = importlib.util.spec_from_file_location("m4_checks", Path(C.__file__).parents[2] / "scripts" / "m4_checks.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--hydra-config", str(tmp_path / "nope.yaml")]) == 2
    assert "not a file" in capsys.readouterr().err


def test_cli_short_ckpt_path_exits_2(monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location("m4_checks", Path(C.__file__).parents[2] / "scripts" / "m4_checks.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setenv("SIMLINGO_CKPT_FILE", "ckpt.pt")
    assert mod.main([]) == 2
    assert "SIMLINGO_CKPT_FILE" in capsys.readouterr().err



def test_cli_missing_simlingo_exits_2_without_traceback(tmp_path, monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location("m4_checks", Path(C.__file__).parents[2] / "scripts" / "m4_checks.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = tmp_path / "config.yaml"
    cfg.write_text("data_module: {}\n", encoding="utf-8")

    def boom(*a, **k):
        raise FileNotFoundError("SimLingo not found at X")

    monkeypatch.setattr(mod, "run_checks", boom)
    assert mod.main(["--hydra-config", str(cfg)]) == 2
    err = capsys.readouterr().err
    assert "SimLingo not found" in err
    assert "Traceback" not in err
