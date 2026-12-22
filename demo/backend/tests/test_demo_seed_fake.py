"""seed_fake: deterministic, contract-shaped, traceable, and on the real D5c budget lattice."""

from __future__ import annotations

import json
import math
import sqlite3

import pytest

import seed_fake

TRACED = {"frames": "run_id", "predictions": "run_id", "interventions": "run_id", "profile": "source_run",
          "overlays": "source_run"}


def _rows(db, table):
    with sqlite3.connect(db) as c:
        return c.execute(f"SELECT * FROM {table} ORDER BY 1").fetchall()


def test_same_seed_same_rows(fake_db, tmp_path):
    again = seed_fake.build(tmp_path / "again.db")
    for table in ("frames", "methods", "predictions", "interventions", "metrics", "profile", "overlays"):
        assert _rows(fake_db, table) == _rows(again, table), table


def test_every_number_traces_to_a_runs_row_with_a_commit(fake_db):
    with sqlite3.connect(fake_db) as c:
        runs = dict(c.execute("SELECT run_id, git_commit FROM runs").fetchall())
        assert runs and all(runs.values())
        for table, col in TRACED.items():
            orphans = c.execute(f"SELECT COUNT(*) FROM {table} WHERE {col} IS NULL OR {col} NOT IN "
                                "(SELECT run_id FROM runs)").fetchone()[0]
            assert orphans == 0, table
        bad = c.execute("SELECT COUNT(*) FROM metrics WHERE status = 'done' AND (source_run IS NULL OR source_run "
                        "NOT IN (SELECT run_id FROM runs))").fetchone()[0]
        assert bad == 0
        assert c.execute("SELECT COUNT(*) FROM metrics WHERE status NOT IN ('done', 'pending')").fetchone()[0] == 0


def test_lattice_matches_drivesplit_budget():
    budget = pytest.importorskip("drivesplit.budget")
    for rho, n_llm in seed_fake.LLM_TOKENS.items():
        assert budget.n_llm_tokens(rho) == n_llm
        assert (512 - n_llm) // 3 == budget.merge_count(512, 128, rho)


def test_frames_cover_the_demo_requirements(fake_db):
    with sqlite3.connect(fake_db) as c:
        cmds = {r[0] for r in c.execute("SELECT command FROM frames")}
        stopped = c.execute("SELECT COUNT(*) FROM frames WHERE speed = 0").fetchone()[0]
        n = c.execute("SELECT COUNT(DISTINCT id) FROM frames").fetchone()[0]
        settings = c.execute("SELECT COUNT(DISTINCT method || rho) FROM predictions").fetchone()[0]
    assert cmds == {1, 2, 3, 4, 5, 6} and stopped >= 3 and n == 40 and settings == 13


def test_plans_do_what_the_frame_says(fake_db):
    """Slow frames brake, accelerating ones speed up, and nobody passes an accident or a pedestrian at full speed."""
    with sqlite3.connect(fake_db) as c:
        rows = c.execute("SELECT f.scenario, f.label, f.speed, p.speed_wps FROM predictions p JOIN frames f "
                         "ON f.id = p.frame_id WHERE p.method = 'vanilla'").fetchall()
    assert len(rows) == 40
    for scenario, label, speed, wps in rows:
        pts = [[0.0, 0.0], *json.loads(wps)]
        v = [math.dist(a, b) / 0.25 for a, b in zip(pts, pts[1:], strict=False)]
        assert abs(v[0] - speed) < 0.5  # the plan starts at the speed the car has
        assert all(abs(b - a) / 0.25 < 4.0 for a, b in zip(v, v[1:], strict=False))  # comfortable, m/s2
        if scenario in ("Accident", "PedestrianCrossing"):
            assert label in ("slow", "stop")
        if label == "slow":
            assert v[-1] < 0.7 * speed and v == sorted(v, reverse=True)
        elif label == "accel":
            assert v[-1] > 1.2 * speed


def test_placeholder_images(tmp_path):
    pytest.importorskip("PIL")
    db = seed_fake.build(tmp_path / "img.db", n_frames=2, static_dir=tmp_path / "static")
    from PIL import Image

    files = sorted((tmp_path / "static" / "frames").rglob("*.*"))
    assert len(files) == 8 and db.exists()
    assert Image.open([f for f in files if f.name == "tile0.png"][0]).size == (448, 448)
