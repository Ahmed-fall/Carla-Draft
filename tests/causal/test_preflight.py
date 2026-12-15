"""Workstation pre-flight checks (drivesplit/causal/preflight.py)."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from drivesplit.causal import preflight as PF


def test_requirement_pins_parsed(tmp_path: Path):
    req = tmp_path / "req.txt"
    req.write_text("-r requirements.txt\ntransformers==4.46.3\npeft==0.13.2  # comment\npyarrow>=14,<18\n")
    assert PF.exact_pins(req) == {"transformers": "4.46.3", "peft": "0.13.2"}


def test_package_check(monkeypatch):
    versions = {"transformers": "4.46.3", "peft": "0.14.0"}

    def fake_version(name):
        if name not in versions:
            raise PF.PackageNotFoundError(name)
        return versions[name]

    monkeypatch.setattr(PF, "_version", fake_version)
    res = {r.name: r for r in PF.check_packages({"transformers": "4.46.3", "peft": "0.13.2", "hydra-core": "1.3.2"})}
    assert res["package transformers"].status == PF.OK
    assert res["package peft"].status == PF.FAIL and "0.14.0" in res["package peft"].detail
    assert res["package hydra-core"].status == PF.FAIL and "missing" in res["package hydra-core"].detail


def test_checkpoint_and_hydra(tmp_path: Path):
    ckpt = tmp_path / "a" / "b" / "c" / "pytorch_model.pt"
    assert PF.check_checkpoint(ckpt, None)[0].status == PF.FAIL
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"x")
    hydra = tmp_path / "a" / ".hydra" / "config.yaml"
    res = PF.check_checkpoint(ckpt, None)
    assert res[0].status == PF.OK and res[1].status == PF.FAIL and str(hydra) in res[1].detail
    hydra.parent.mkdir(parents=True)
    hydra.write_text("data_module:\n  use_global_img: true\nmodel:\n  vision_model:\n    variant: OpenGVLab/InternVL2-1B\n")
    assert PF.check_checkpoint(ckpt, None)[1].status == PF.FAIL  # global image unsupported
    hydra.write_text(hydra.read_text().replace("true", "false"))
    assert all(r.status == PF.OK for r in PF.check_checkpoint(ckpt, None))


def test_frames_check(tmp_path: Path):
    csv_path = tmp_path / "s.csv"
    with csv_path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["rgb_path"])
        w.writerow(["data/simlingo/x/S/R/rgb/0001.jpg"])
    r = PF.check_frames(csv_path, tmp_path / "missing_root")
    assert r.status == PF.FAIL
    assert PF.check_frames(tmp_path / "nope.csv", tmp_path).status == PF.FAIL


def test_simlingo_pin(tmp_path: Path):
    assert PF.check_simlingo(tmp_path / "none", "abc").status == PF.FAIL


def test_cuda_check_without_torch_cuda(monkeypatch):
    r = PF.check_cuda(min_gb=20, _info=lambda: None)
    assert r.status == PF.FAIL
    assert PF.check_cuda(min_gb=20, _info=lambda: ("RTX 4050", 6.0)).status == PF.WARN
    assert PF.check_cuda(min_gb=20, _info=lambda: ("RTX A5000", 24.0)).status == PF.OK


def test_results_dir(tmp_path: Path):
    assert PF.check_results_dir(tmp_path / "results").status in (PF.OK, PF.WARN)


def test_logger_check():
    r = PF.check_logger()
    assert r.status in (PF.OK, PF.WARN)


def test_report_exit_code():
    rs = [PF.Result("a", PF.OK, ""), PF.Result("b", PF.WARN, "w")]
    assert PF.exit_code(rs) == 0
    assert PF.exit_code(rs + [PF.Result("c", PF.FAIL, "f")]) == 1
    text = PF.format_results(rs)
    assert "WARN" in text and "b" in text
