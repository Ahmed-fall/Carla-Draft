"""M3 CLIs end to end on synthetic scenes (tiny) and on M5's tiny SimLingo."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from drivesplit.policy import run_eval, run_train  # noqa: E402
from drivesplit.policy.checkpoint import load_checkpoint  # noqa: E402

FAST = ["policy.rollout_frames=16", "policy.minibatch_size=8", "policy.ppo_epochs=1", "policy.head_dim=32",
        "policy.eval.bootstrap_resamples=50"]


def test_split_by_route_is_route_level_and_deterministic():
    ids = [f"S/R{r}/{f:04d}" for r in range(20) for f in range(5)]
    tr, ev = run_train.split_by_route(ids, 0.25, 1)
    assert set(tr) | set(ev) == set(range(100)) and not set(tr) & set(ev)
    assert {run_train.route_key(ids[i]) for i in tr}.isdisjoint({run_train.route_key(ids[i]) for i in ev})
    assert (tr, ev) == run_train.split_by_route(ids, 0.25, 1)
    with pytest.raises(ValueError):
        run_train.split_by_route(ids, 1.0, 1)


def test_train_resume_and_eval_on_synthetic(tmp_path: Path, capsys):
    args = ["--task", "synthetic", "--run-id", "t", "--results-dir", str(tmp_path), "--synthetic-frames", "24",
            "--updates", "2", "--no-log", "--ckpt-every", "1", *FAST]
    assert run_train.main(args) == 0
    run = tmp_path / "t"
    for f in ("policy.pt", "policy_u0001.pt", "trainer_state.pt", "history.jsonl", "split.json", "meta.json"):
        assert (run / f).exists()
    assert run_train.main([*args[:-len(FAST) - 7], "--updates", "3", "--results-dir", str(tmp_path), "--no-log",
                           "--synthetic-frames", "24", *FAST]) == 0
    assert "resumed t at update 2" in capsys.readouterr().out
    assert len((run / "history.jsonl").read_text().splitlines()) == 3
    _, payload = load_checkpoint(run / "policy.pt")
    assert payload["extra"]["updates"] == 3 and payload["arch"]["encoder"] == "pixel_stats"
    log = tmp_path / "log.csv"
    assert run_eval.main(["--task", "synthetic", "--run-id", "t", "--results-dir", str(tmp_path),
                          "--synthetic-frames", "24", "--log-csv", str(log), *FAST]) == 0
    res = json.loads((run / "eval.json").read_text())
    assert set(res["per_rho"]) == {"0.70", "0.50", "0.35"}
    assert "budget_target" in res and "recall_target" in res
    half = res["per_rho"]["0.50"]  # D3b ablation rows, at rho 0.5 only
    assert {"policy_exact_no_distance", "prior_no_distance"} <= set(half["methods"])
    assert "policy_exact_no_distance" in half["paired_vs_policy_exact"]
    assert "policy_exact_no_distance" not in res["per_rho"]["0.70"]["methods"]
    assert "Synthetic scenes" in (run / "eval_summary.md").read_text()
    rows = log.read_text().splitlines()
    assert len(rows) == 4 and "M3" in rows[1]  # header + one row per rho


def test_train_on_tiny_simlingo(tmp_path: Path):
    pytest.importorskip("hydra")
    pytest.importorskip("pytorch_lightning")
    import cv2
    import numpy as np

    from drivesplit.causal.adapters.simlingo_adapter import SimLingoAdapter
    from drivesplit.causal.data import FrameRecord
    from tests.causal import simlingo_fakes as F

    model, tok = F.build_tiny_simlingo(seed=0)

    def adapter_factory(cfg):
        return SimLingoAdapter(model, tok, F.get_conv_template, device="cpu", dtype=torch.float32,
                               num_image_tokens=F.NUM_IMAGE_TOKENS, max_new_tokens=4, route_as="command")

    def records_factory(cfg):
        recs = []
        for i in range(4):
            p = tmp_path / f"{i:04d}.png"
            cv2.imwrite(str(p), np.random.default_rng(i).integers(0, 256, size=(512, 1024, 3), dtype=np.uint8))
            recs.append(FrameRecord(frame_id=f"S/R{i}/{i:04d}", scenario="S", route=f"R{i}", frame=i, rgb_path=p,
                                    speed=3.0 + i, target_point=(12.0, 0.5), target_point_next=(25.0, 1.0),
                                    command=1 + i % 4, commentary="c", commentary_template="t", decision_lon="",
                                    decision_lat="", next_command=4))
        return recs

    args = ["--task", "simlingo", "--run-id", "s", "--results-dir", str(tmp_path), "--device", "cpu", "--updates", "1",
            "--no-log", *FAST, "policy.rollout_frames=4", "policy.region_px=448", "policy.data.eval_fraction=0.0",
            "vision.base_num_tokens=8"]
    assert run_train.main(args, adapter_factory=adapter_factory, records_factory=records_factory) == 0
    hist = (tmp_path / "s" / "history.jsonl").read_text().splitlines()
    assert len(hist) == 1 and json.loads(hist[0])["task_reward"] <= 0.0
