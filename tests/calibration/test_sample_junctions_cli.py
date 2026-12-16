"""m4_sample_junctions CLI: seed comes from config, paths resolve against the repo root."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from drivesplit.config import load_config

REPO = Path(__file__).resolve().parents[2]


class _Frames:
    def __init__(self):
        self.path = None

    def __len__(self):
        return 3

    def to_csv(self, path, index=False):
        self.path = Path(path)


class _Counts:
    def to_string(self, index=False):
        return "counts"


@pytest.fixture
def cli(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("m4_sample_junctions", REPO / "scripts" / "m4_sample_junctions.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    seen = {}
    frames = _Frames()

    def fake_sample(index_csv, bins, n, seed):
        seen["seed"] = seed
        return frames, _Counts()

    monkeypatch.setattr(mod, "sample_junction_frames", fake_sample)
    monkeypatch.chdir(tmp_path)  # a CWD that is not the repo
    idx = tmp_path / "frame_index.csv"
    idx.write_text("x\n", encoding="utf-8")
    return mod, seen, frames, idx


def test_seed_defaults_to_config_and_paths_are_repo_relative(cli, monkeypatch):
    mod, seen, frames, idx = cli
    cfg = load_config(REPO / "config.yaml")
    monkeypatch.setattr(Path, "mkdir", lambda self, *a, **k: None)
    assert mod.main(["--index-csv", str(idx)]) == 0
    assert seen["seed"] == cfg["experiment"]["default_seed"]
    assert frames.path == REPO / cfg["calibration"]["audit"]["frames_csv"]


def test_relative_out_resolves_against_repo(cli, monkeypatch):
    mod, seen, frames, idx = cli
    monkeypatch.setattr(Path, "mkdir", lambda self, *a, **k: None)
    assert mod.main(["--index-csv", str(idx), "--out", "data/x/out.csv", "--seed", "7"]) == 0
    assert seen["seed"] == 7
    assert frames.path == REPO / "data" / "x" / "out.csv"
