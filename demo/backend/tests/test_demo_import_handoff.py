"""import_handoff.py on a small hand-off folder with the same layout and columns as the 2026-12-22 one."""

from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import TypeAdapter
from test_demo_contract import ENDPOINTS

import import_handoff as ih

FRAMES = ("aaaa1111bbbb2222cccc3333", "dddd4444eeee5555ffff6666")
COMMANDS = {FRAMES[0]: 1, FRAMES[1]: 2}
SWAPS = {1: (2, 3), 2: (1, 3), 3: (1, 2)}
TOKENS = {1.0: 512, 0.7: 359, 0.5: 257, 0.35: 179}


def _path(shift: float, n: int) -> np.ndarray:
    return np.stack([np.linspace(0.5, 10.0, n), np.full(n, shift)], axis=1)


def write_handoff(root: Path, *, break_drift: bool = False) -> Path:
    m4 = root / "m4_smoke"
    cells = []
    for method, rho in ih.DEMO_CELLS:
        offset = 0.0 if method == "vanilla" else 0.01 * (1 + list(TOKENS).index(rho)) + 0.001 * len(method)
        rows = []
        for sid in FRAMES:
            cmd = COMMANDS[sid]
            own_p, own_w = _path(offset, 20), _path(offset, 10)
            van_p, van_w = _path(0.0, 20), _path(0.0, 10)
            ade = lambda a, b: float(np.linalg.norm(a - b, axis=1).mean())  # noqa: E731
            fde = lambda a, b: float(np.linalg.norm(a - b, axis=1)[-1])  # noqa: E731
            base = {"run_id": "m4_smoke", "git_commit": "81b3ff2", "method": method, "seed": 42,
                    "rho_target": rho, "frame_id": sid, "scenario": "SignalizedJunctionLeftTurn", "command": cmd,
                    "speed": 5.0, "skip_reason": None, "ms": 2500.0 + 10 * len(method),
                    "n_tokens_llm": TOKENS[rho], "rho_llm_realized": TOKENS[rho] / 512}
            stored_ade = ade(own_p, van_p) + (0.5 if break_drift and method == "apt" else 0.0)
            rows.append({**base, "run_command": cmd, "commentary_mode": "regen", "q_p": json.dumps(own_p.tolist()),
                         "q_w": json.dumps(own_w.tolist()), "ade_p": stored_ade, "fde_p": fde(own_p, van_p),
                         "ade_w": ade(own_w, van_w), "fde_w": fde(own_w, van_w)})
            for new in SWAPS[cmd]:
                for mode in ("held", "regen"):
                    rows.append({**base, "run_command": new, "commentary_mode": mode, "q_p": None, "q_w": None,
                                 "ade_p": 3.0 + new, "fde_p": 9.0 + new, "ade_w": 2.0, "fde_w": 6.0})
        d = m4 / f"{method}_rho{'1' if rho == 1.0 else f'{rho:g}'}_s42"
        d.mkdir(parents=True)
        pd.DataFrame(rows).to_parquet(d / "frames.parquet")
        own = [r for r in rows if r["run_command"] == r["command"]]
        cells.append({"method": method, "rho_target": rho, "seed": 42, "n_frames": len(FRAMES),
                      "ade_p": float(np.mean([r["ade_p"] for r in own])),
                      "fde_p": float(np.mean([r["fde_p"] for r in own])), "budget_error": 0.0,
                      "csi_ci": {"flagged": method == "tome"}})
    cells.append({**cells[1], "seed": 43, "ade_p": cells[1]["ade_p"] + 0.02})  # a second random_split seed
    (m4 / "summary.json").write_text(json.dumps({"run_id": "m4_smoke", "git_commit": "81b3ff2", "phase": "smoke",
                                                 "cells": cells}))
    m5 = root / "m5_phase1_vanilla_bf16_s42_20261222_155900"
    m5.mkdir()
    stat = lambda v, lo, hi: {"value": v, "flagged": False, "ci": {"low": lo, "high": hi}}  # noqa: E731
    (m5 / "summary.json").write_text(json.dumps({
        "run_id": m5.name, "git_commit": "81b3ff2", "seed": 42, "dtype": "bf16", "model": "vanilla", "n_frames": 100,
        "route_as": "command", "donor_rule": "same_shard_other_route",
        "sr__ade_p__regen": stat(0.07, 0.04, 0.10), "cis__ade_p__regen": stat(0.11, 0.05, 0.16),
        "rho_NEGATE__ade_p__den_CAM_BLANK_regen": stat(0.002, 0.001, 0.003)}))
    with (root / "experiment_log.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run_id", "t_vit_ms", "t_prefill_ms", "t_decode_ms", "action_llm_latency_ms", "ms_per_frame",
                    "number_of_frames", "gpu_name", "precision", "simlingo_commit", "timestamp_utc"])
        w.writerow(["other", 1, 1, 1, 1, 4, 1, "x", "fp16", "", ""])
        w.writerow([ih.M6_PROFILE_RUN, 179.9, 92.3, 1875.3, 87.3, 2302.1, 10000, "Tesla T4", "fp16", "743b243",
                    "2026-12-20T10:00:00Z"])
    with (root / "index.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "route_id", "frame_id", "command", "next_command", "ego_speed", "scenario",
                    "hazard_type"])
        for i, sid in enumerate(FRAMES):
            w.writerow([sid, f"data/simlingo/routes_training/X/Town04_route{i}", 10 + i, COMMANDS[sid], 4,
                        4.5 + i, "SignalizedJunctionLeftTurn", "light_hazard" if i else "none"])
    return root


@pytest.fixture(scope="module")
def imported(tmp_path_factory):
    root = write_handoff(tmp_path_factory.mktemp("handoff"))
    out = root / "demo.db"
    counts = ih.build(root, out, index_csv=root / "index.csv", commit="abc1234")
    return root, out, counts


def test_counts(imported):
    _, _, counts = imported
    assert counts == {"frames": 2, "predictions": 2 * 13, "interventions": 2 * 13 * 4, "metrics": 13}


def test_rerun_gives_the_same_rows(imported, tmp_path):
    root, out, _ = imported
    again = tmp_path / "again.db"
    ih.build(root, again, index_csv=root / "index.csv", commit="abc1234")
    a, b = sqlite3.connect(out), sqlite3.connect(again)
    for table in ("runs", "frames", "predictions", "interventions", "metrics", "profile", "methods"):
        q = f"SELECT * FROM {table} ORDER BY 1"
        rows_a, rows_b = a.execute(q).fetchall(), b.execute(q).fetchall()
        if table == "runs":  # created_at differs
            rows_a, rows_b = [r[:2] + r[3:] for r in rows_a], [r[:2] + r[3:] for r in rows_b]
        assert rows_a == rows_b, table


def test_every_row_traces_to_a_run(imported):
    _, out, _ = imported
    db = sqlite3.connect(out)
    runs = {r for (r,) in db.execute("SELECT run_id FROM runs")}
    assert runs == {ih.IMPORT_RUN, "m4_smoke", "m5_phase1_vanilla_bf16_s42_20261222_155900", ih.M6_PROFILE_RUN}
    for table, col in (("frames", "run_id"), ("predictions", "run_id"), ("interventions", "run_id"),
                       ("metrics", "source_run"), ("profile", "source_run")):
        used = {r for (r,) in db.execute(f"SELECT DISTINCT {col} FROM {table}") if r is not None}
        assert used <= runs, table
    assert db.execute("SELECT git_commit FROM runs WHERE run_id=?", (ih.IMPORT_RUN,)).fetchone()[0] == "abc1234"


def test_rows_carry_the_handoff_numbers(imported):
    _, out, _ = imported
    db = sqlite3.connect(out)
    sid = FRAMES[1]
    pred = db.execute("SELECT path, n_tokens_llm, n_tokens_vit, rho_realized, ade_p, merged_mask, commentary "
                      "FROM predictions WHERE frame_id=? AND method='apt' AND rho=0.5", (sid,)).fetchone()
    path, n_llm, n_vit, rho_r, ade_p, mask, text = pred
    assert len(json.loads(path)) == 20 and n_llm == 257 and n_vit == 2050 and rho_r == pytest.approx(257 / 512)
    assert ade_p == pytest.approx(0.01 * 3 + 0.003, abs=1e-6) and mask is None and text == ""
    van_mask = db.execute("SELECT merged_mask FROM predictions WHERE method='vanilla'").fetchone()[0]
    assert json.loads(van_mask) == [False] * 128
    ops = db.execute("SELECT op, mode, input_change, ade_p, path FROM interventions "
                     "WHERE frame_id=? AND method='vanilla' ORDER BY op, mode", (sid,)).fetchall()
    assert [(o, m) for o, m, *_ in ops] == [("CMD_SWAP_1", "held"), ("CMD_SWAP_1", "regen"),
                                            ("CMD_SWAP_3", "held"), ("CMD_SWAP_3", "regen")]
    assert ops[0][2] == "navigation command right (2) -> left (1)" and ops[0][3] == 4.0 and ops[0][4] is None
    frame = db.execute("SELECT route, frame, command, speed, label, target_points FROM frames WHERE id=?",
                       (sid,)).fetchone()
    assert frame == ("Town04_route1", 11, 2, 5.5, "light_hazard", "[]")


def test_metrics(imported):
    _, out, _ = imported
    db = sqlite3.connect(out)
    rows = {(m, r): rest for m, r, *rest in db.execute(
        "SELECT method, rho, ade_p, sr_speed, cis, rho_negate, n_frames, flagged, status, source_run, ci95 "
        "FROM metrics")}
    van = rows[("vanilla", 1.0)]
    assert van[:5] == [0.0, 0.07, 0.11, 0.002, 100] and van[7].startswith("m5_phase1_")
    assert json.loads(van[8]) == {"ade_p": [0.0, 0.0], "sr_speed": [0.04, 0.10], "cis": [0.05, 0.16],
                                  "rho_negate": [0.001, 0.003]}
    rs = rows[("random_split", 0.7)]
    assert rs[0] == pytest.approx(0.032 + 0.01, abs=1e-6)  # mean of seeds 42 (0.032) and 43 (0.052)
    assert rows[("tome", 0.35)][5] == 1 and all(r[6] == "done" for r in rows.values())
    methods = dict(db.execute("SELECT id, available FROM methods"))
    assert methods.pop("drivesplit") == 0 and set(methods.values()) == {1}


def test_api_serves_the_import_within_contract(imported, make_client):
    _, out, _ = imported
    with make_client(db=out) as c:
        fid = c.get("/api/frames").json()[0]["id"]
        for name, (path, model) in ENDPOINTS.items():
            if name == "error":
                continue
            r = c.get(path.format(fid=fid))
            assert r.status_code == 200, (name, r.text)
            TypeAdapter(model).validate_python(r.json())
        assert c.get(f"/api/frames/{fid}").json()["target_points"] == []


def test_drift_that_disagrees_with_m4_is_refused(tmp_path):
    root = write_handoff(tmp_path / "h", break_drift=True)
    with pytest.raises(ValueError, match="apt"):
        ih.build(root, tmp_path / "x.db", index_csv=root / "index.csv", commit="abc1234")


def test_missing_cell_is_refused(tmp_path):
    root = write_handoff(tmp_path / "h")
    (root / "m4_smoke" / "lofi_rho0.5_s42" / "frames.parquet").unlink()
    with pytest.raises(FileNotFoundError, match="lofi_rho0.5"):
        ih.build(root, tmp_path / "x.db", index_csv=root / "index.csv", commit="abc1234")
