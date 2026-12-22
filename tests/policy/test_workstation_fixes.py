"""Fixes from the first workstation run (2026-12-22): light-head boxes, run timing, the overlay sheet."""

from __future__ import annotations

import csv
import gzip
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

torch = pytest.importorskip("torch")
cv2 = pytest.importorskip("cv2")

from drivesplit.policy import geometry as G  # noqa: E402
from drivesplit.policy.hazards import HazardConfig, frame_hazards, hazard_corners  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
LIGHT = {"class": "traffic_light_vqa", "position": [18.0, 3.0, 0.0], "extent": [0.4, 0.4, 1.2], "yaw": 0.0,
         "distance": 18.2}


# ----------------------------------------------------------------------------- light heads (D.8)
def test_box_corners_z_range():
    c = G.box_corners((10.0, 0.0, 0.5), (0.3, 0.3, 1.0), 0.0, z_range=(2.0, 3.2))
    assert np.allclose(sorted(set(np.round(c[:, 2], 6))), [2.5, 3.7])
    with pytest.raises(ValueError):
        G.box_corners((10.0, 0.0, 0.0), (0.3, 0.3, 1.0), 0.0, z_range=(3.0, 2.0))


def test_light_box_sits_on_the_head_band_above_simlingo_box():
    cfg = HazardConfig()
    assert cfg.light_head_ez == (2.0, 3.2)
    head = hazard_corners("traffic_light_vqa", LIGHT["position"], LIGHT["extent"], 0.0, cfg)
    assert np.allclose(sorted(set(np.round(head[:, 2], 6))), [2.4, 3.84])  # [2.0, 3.2] * extent_z
    (new,) = frame_hazards([LIGHT], cfg=cfg)
    raw = G.project_box(G.box_corners(LIGHT["position"], LIGHT["extent"], 0.0))
    # image v grows downwards: the head box sits on top of SimLingo's pole box (they share the
    # z = 2 * extent_z face, so they overlap by the box depth only) and is shorter
    assert new.box[1] < raw[1] < new.box[3] < 0.5 * (raw[1] + raw[3])
    assert (new.box[3] - new.box[1]) < (raw[3] - raw[1])
    assert new.box[0] == pytest.approx(raw[0]) and new.box[2] == pytest.approx(raw[2])  # same columns
    (old,) = frame_hazards([LIGHT], cfg=HazardConfig.from_cfg({"light_head_ez": None}))
    assert old.box == pytest.approx(raw)


def test_head_band_from_config_and_other_classes_unchanged():
    assert HazardConfig.from_cfg({"light_head_ez": [1.5, 3]}).light_head_ez == (1.5, 3.0)
    walker = hazard_corners("walker", [10.0, 0.0, 0.9], [0.3, 0.3, 0.9], 0.0)
    assert np.allclose(sorted(set(np.round(walker[:, 2], 6))), [0.0, 1.8])  # centre-anchored
    sign = hazard_corners("stop_sign_vqa", [10.0, 0.0, 0.0], [0.3, 0.3, 1.0], 0.0)
    assert np.allclose(sorted(set(np.round(sign[:, 2], 6))), [0.0, 2.0])  # SimLingo's convention


# ----------------------------------------------------------------------------- timing
def test_update_stats_time_the_rollout_too():
    from drivesplit.policy.budget_policy import BudgetPolicy
    from drivesplit.policy.ppo_lagrangian import PPOLagrangianConfig
    from drivesplit.policy.rewards import SyntheticHazardTask
    from drivesplit.policy.trainer import PPOLagrangianTrainer

    task = SyntheticHazardTask(8, seed=3)
    policy = BudgetPolicy(in_dim=task.feature_dim, base_num_tokens=512, head_dim=16, num_heads=2, num_layers=1,
                          n_freq=2)
    cfg = PPOLagrangianConfig(rollout_frames=4, minibatch_size=4, ppo_epochs=1, total_updates=1)
    tr = PPOLagrangianTrainer(policy, task, cfg)
    st = tr.update(tr.collect())
    assert st.rollout_seconds > 0 and st.update_seconds > 0
    assert st.seconds == pytest.approx(st.rollout_seconds + st.update_seconds)
    assert {"rollout_seconds", "update_seconds"} <= set(tr.history[-1])


# ----------------------------------------------------------------------------- overlay sheet
def _load_script():
    spec = importlib.util.spec_from_file_location("m3_visualize_prior", REPO / "scripts" / "m3_visualize_prior.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_pick_hazard_frames_prefers_pedestrians_one_per_route_all_scenarios():
    mod = _load_script()
    ped, light, big = NS(category="pedestrian", small=True), NS(category="traffic_light", small=True), \
        NS(category="traffic_light", small=False)
    entries = [(NS(scenario="A", route="a1"), [big]), (NS(scenario="A", route="a1"), [light]),
               (NS(scenario="A", route="a2"), []), (NS(scenario="B", route="b1"), [ped]),
               (NS(scenario="B", route="b1"), [ped, light]), (NS(scenario="C", route="c1"), [light])]
    got = mod.pick_hazard_frames(entries, 3)
    assert [r.route for r, _ in got] == ["b1", "a1", "c1"]  # pedestrian first, then small lights
    assert got[1][1] == [light]  # the small-light frame of route a1, not the big-light one
    assert len({r.route for r, _ in mod.pick_hazard_frames(entries, 10)}) == 4  # one per route


SCEN, ROUTE = "SignalizedJunctionLeftTurn", "Town12_Rep0_1234_route0_01_11_00_00_00"
BASE = f"simlingo/lb1_split/routes_training/{SCEN}/{ROUTE}"


def _gz(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(json.dumps(obj).encode()))


def test_overlay_script_end_to_end_on_extracted_frames(tmp_path):
    root = tmp_path / "extracted"
    rgb = f"data/{BASE}/rgb/0007.jpg"
    img = np.random.default_rng(0).integers(0, 255, size=(512, 1024, 3), dtype=np.uint8)
    (root / rgb).parent.mkdir(parents=True)
    cv2.imwrite(str(root / rgb), img)
    _gz(root / f"data/{BASE}/measurements/0007.json.gz",
        {"speed": 6.0, "target_point": [12.0, -3.0], "target_point_next": [30.0, -9.0], "command": 1,
         "next_command": 4, "route": [[1.0, 0.0]] * 40})
    _gz(root / f"commentary/{BASE}/commentary/0007.json.gz",
        {"commentary": "Turn left at the intersection.", "commentary_template": "Turn left at the intersection.",
         "placeholder": {}, "scenario_name": SCEN, "image": "rgb/0007.jpg"})
    _gz(root / f"data/{BASE}/boxes/0007.json.gz",
        [LIGHT, {"class": "walker", "position": [10.0, -2.0, 0.9], "extent": [0.3, 0.3, 0.9], "yaw": 0.0,
                 "num_points": 40, "distance": 10.2}])
    csv_path = tmp_path / "sample.csv"
    with csv_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["scenario", "route", "frame", "rgb_path", "decision_lon", "decision_lat"])
        w.writeheader()
        w.writerow({"scenario": SCEN, "route": ROUTE, "frame": "7", "rgb_path": rgb})
    out = tmp_path / "sheet.png"
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "m3_visualize_prior.py"), "--csv", str(csv_path),
                        "--data-root", str(root), "--n", "1", "--out", str(out)], cwd=REPO, capture_output=True,
                       text=True, timeout=300, env={**os.environ, "PYTHONPATH": str(REPO)})
    assert r.returncode == 0, r.stderr[-2000:]
    sheet = cv2.imread(str(out))
    assert sheet.shape == (448, 2 * 896, 3)
