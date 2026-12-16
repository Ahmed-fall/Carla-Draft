import json

import pandas as pd
import pytest

from drivesplit.calibration.closed_loop_gap import closed_loop_gap, load_junction_suite
from drivesplit.config import DEFAULT_CONFIG_PATH
from scripts.m4_report import read_cis
from scripts.m4_reproduce import reproduce


def test_report_rejects_cis_from_shorter_smoke_grid(tmp_path):
    audit = tmp_path / "offline"
    audit.mkdir()
    grid = tmp_path / "cis"
    grid.mkdir()
    (audit / "run_meta.json").write_text(json.dumps({"sample_sha256": "same", "frame_ids": ["a", "b"]}),
                                        encoding="utf-8")
    (grid / "grid_meta.json").write_text(json.dumps({"sample_sha256": "same", "num_frames": 1}),
                                        encoding="utf-8")
    with pytest.raises(ValueError, match="same pinned junction frames"):
        read_cis(grid, run=audit)


def test_gap_uses_attempts_and_drops_missing_inputs(tmp_path):
    trials = [{"junction_id": f"j{i}", "command": 1, "distance_m": d, "speed_mps": 10,
               "no_infractions": True, "followed_command": d >= 10} for i, d in enumerate((2.5, 7.5, 12.5, 17.5))]
    path = tmp_path / "attempts.json"
    path.write_text(json.dumps({"config": "apt@0.5", "seed": 42, "results": [
        *trials, {**trials[0], "speed_mps": None}, {**trials[-1], "distance_m": None},
    ]}), encoding="utf-8")
    data, stats = load_junction_suite(path)
    assert stats == {"dropped_missing_speed": 1, "dropped_missing_distance": 1}
    row = closed_loop_gap(data, (0, 5, 10, 15, 20), (0, 5, 10, float("inf")), 1.5, 6, 5).iloc[0]
    assert row["n_attempts"] == 4
    assert row["d50_m"] == 10
    assert row["gap_m"] == pytest.approx(-11.25)


def test_reproduction_pairs_common_frames_and_keeps_unmatched_gap(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    cells = [
        {"method": "vanilla", "rho_target": 1.0, "cell_id": "vanilla", "ade_p": 0.0, "n_frames": 3},
        {"method": "apt", "rho_target": 0.5, "cell_id": "apt", "ade_p": 0.2, "n_frames": 2, "csi": 0.5},
        {"method": "tome", "rho_target": 0.5, "cell_id": "tome", "ade_p": 0.2, "n_frames": 2, "csi": 0.1},
    ]
    (run / "summary.json").write_text(json.dumps({"git_commit": "test-commit", "cells": cells}),
                                      encoding="utf-8")
    for cell, ids in zip(cells, (["A", "B", "C"], ["B", "C"], ["B", "C"])):
        folder = run / cell["cell_id"]
        folder.mkdir()
        pd.DataFrame({"frame_id": ids, "ade_p": cell["ade_p"], "fde_p": cell["ade_p"],
                      "command": 1, "run_command": 1, "commentary_mode": "regen"}).to_parquet(
                          folder / "frames.parquet")
    suite = tmp_path / "attempts.csv"
    pd.DataFrame({"config": "closed-only", "seed": 42, "junction_id": ["A", "B"], "command": 1,
                  "start_distance_m": [15, 30], "speed_mps": 10, "success": [False, True]}).to_csv(
                      suite, index=False)
    out = tmp_path / "paper"
    reproduce(run, out, DEFAULT_CONFIG_PATH, junction_suite=suite)
    artifacts = {p.name: p.read_bytes() for p in out.glob("*.csv")}
    final = pd.read_csv(out / "master_table.csv")
    assert final.loc[final["method"].eq("apt"), "n_paired"].iloc[0] == 2
    assert final.loc[final["config"].eq("closed-only"), "gap_m"].iloc[0] == pytest.approx(1.25)
    assert set(final["method"].dropna()) == {"vanilla", "apt"}
    assert json.loads((out / "MANIFEST.json").read_text())["git_commit"] == "test-commit"
    reproduce(run, out, DEFAULT_CONFIG_PATH, junction_suite=suite)
    assert all((out / name).read_bytes() == data for name, data in artifacts.items())
