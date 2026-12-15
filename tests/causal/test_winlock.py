"""Windows stand-in for fcntl.flock so M6's experiment logger runs on the laptop."""

from __future__ import annotations

import os
import sys

import pytest

from drivesplit.causal import winlock

win = pytest.mark.skipif(os.name != "nt", reason="Windows only")


@win
def test_flock_excludes_a_second_handle(tmp_path):
    p = tmp_path / "log.csv"
    p.write_text("", encoding="utf-8")
    with p.open("a+", encoding="utf-8") as a, p.open("a+", encoding="utf-8") as b:
        winlock.flock(a.fileno(), winlock.LOCK_EX)
        assert not winlock.try_lock(b.fileno())
        a.write("x\n")
        a.flush()
        winlock.flock(a.fileno(), winlock.LOCK_UN)
        assert winlock.try_lock(b.fileno())
        winlock.flock(b.fileno(), winlock.LOCK_UN)
    assert p.read_text(encoding="utf-8") == "x\n"


@win
def test_install_lets_m6_logger_write(tmp_path, monkeypatch):
    monkeypatch.delitem(sys.modules, "fcntl", raising=False)
    for name in [m for m in sys.modules if m.startswith("drivesplit.utils")]:
        monkeypatch.delitem(sys.modules, name)
    assert winlock.install() is True
    try:
        _write_two_rows(tmp_path)
    finally:
        sys.modules.pop("fcntl", None)


def _write_two_rows(tmp_path):
    from drivesplit.utils.experiment_logger import log_experiment_run

    log = tmp_path / "log.csv"
    for i in range(2):
        log_experiment_run(run_id=f"r{i}", member="M5", phase="t", method="m", seed=42, rho=1.0, csv_path=log,
                           git_commit="a", git_dirty=False)
    lines = log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3 and lines[0].startswith("run_id,")


def test_install_is_a_no_op_with_real_fcntl(monkeypatch):
    real = type(sys)("fcntl")
    monkeypatch.setitem(sys.modules, "fcntl", real)
    assert winlock.install() is False
    assert sys.modules["fcntl"] is real
