"""precompute.py end to end on M5's tiny SimLingo (CPU): the real adapters, M4's builder, M5's Phase-1 runner.

Skipped where the model stack (torch, OpenCV, hydra, Lightning) is not installed, e.g. in the slim
demo CI job; it runs in the repository's full test environment.
"""

from __future__ import annotations

import csv
import sqlite3
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
cv2 = pytest.importorskip("cv2")
pytest.importorskip("hydra")
pytest.importorskip("pytorch_lightning")

from tests.causal import simlingo_fakes as F  # noqa: E402

import precompute as PC  # noqa: E402
from drivesplit.budget import merge_count  # noqa: E402
from drivesplit.causal.adapters import simlingo_adapter  # noqa: E402
from drivesplit.causal.adapters.simlingo_adapter import SimLingoAdapter  # noqa: E402
from drivesplit.causal.data import FrameRecord  # noqa: E402

ROUTES = ("R0", "R1", "R2", "R3")
SPEEDS = (2.0, 6.0, 10.0, 14.0)


def tiny_tiles(rgb: np.ndarray) -> torch.Tensor:
    """Stand-in for SimLingo's tiling at the tiny model's 8 px tiles; depends on the image (corruptions show)."""
    small = cv2.resize(rgb, (2 * F.TILE_HW, F.TILE_HW), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    t = (torch.from_numpy(small).permute(2, 0, 1) - 0.45) / 0.25
    return torch.stack([t[:, :, : F.TILE_HW], t[:, :, F.TILE_HW:]])


def make_records(tmp_path: Path):
    recs = []
    for i, (route, v) in enumerate(zip(ROUTES, SPEEDS, strict=True)):
        img = np.random.default_rng(i).integers(0, 256, size=(512, 1024, 3), dtype=np.uint8)
        p = tmp_path / f"{i:04d}.png"
        cv2.imwrite(str(p), img)
        recs.append(FrameRecord(frame_id=f"Accident/{route}/{i:04d}", scenario="Accident", route=route, frame=i,
                                rgb_path=p, speed=v, target_point=(10.0, 0.5), target_point_next=(20.0, -1.0),
                                command=1 + i % 3, next_command=4, commentary="Slow down because of the accident.",
                                commentary_template="t", decision_lon="slow", decision_lat="straight"))
    return recs


@pytest.fixture()
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(simlingo_adapter, "tile_image", tiny_tiles)
    model, tok = F.build_tiny_simlingo(seed=0)
    recs = make_records(tmp_path)

    def base_factory(p):
        assert p["route_as"] == "command" and p["dtype"] == "bf16" and p["seed"] == 42
        return SimLingoAdapter(model, tok, F.get_conv_template, device="cpu", dtype=torch.float32,
                               num_image_tokens=F.NUM_IMAGE_TOKENS, max_new_tokens=4, route_as="command")

    def donor_factory(p, lexicon):
        from drivesplit.causal.donors import DonorPool

        return DonorPool(recs, lexicon)

    db = tmp_path / "demo.db"
    frames_csv = tmp_path / "frames.csv"
    frames_csv.write_text("unused\n")

    def run(*extra):
        return PC.main(["--frames", str(frames_csv), "--out", str(db), "--rhos", "0.5", "--run-id", "t1",
                        "--device", "cpu", *extra],
                       base_factory=base_factory, records_factory=lambda *_: recs, donor_pool_factory=donor_factory)

    return run, db, recs


def q(db, sql):
    with sqlite3.connect(db) as c:
        return c.execute(sql).fetchall()


def test_precompute_end_to_end_resume_and_verify(setup, capsys):
    run, db, recs = setup
    assert run("--limit", "3") == 0
    n_pred = q(db, "SELECT COUNT(*) FROM predictions")[0][0]
    assert n_pred == 3 * 5  # vanilla + random_split / apt / lofi / tome at 0.5
    # traceability: one runs row with the commit; every row points to it
    (run_id, commit, source), = q(db, "SELECT run_id, git_commit, source FROM runs")
    assert run_id == "t1" and source == "precompute" and commit
    for table in ("frames", "predictions", "interventions"):
        assert q(db, f"SELECT COUNT(*) FROM {table} WHERE run_id != 't1'")[0][0] == 0

    rows = {(m, f): (json_mask, n_llm, ade) for m, f, json_mask, n_llm, ade in
            q(db, "SELECT method, frame_id, merged_mask, n_tokens_llm, ade_p FROM predictions")}
    fid = PC.demo_frame_id(recs[0])
    assert fid == "Accident--R0--0000"
    import json

    vanilla = rows[("vanilla", fid)]
    assert json.loads(vanilla[0]) == [False, False] and vanilla[1] == 8 and vanilla[2] == 0.0
    m = merge_count(8, 2, 0.5)
    for method in ("random_split", "apt"):
        assert sum(json.loads(rows[(method, fid)][0])) == m and rows[(method, fid)][1] == 8 - 3 * m
    for method in ("lofi", "tome"):
        assert rows[(method, fid)][0] is None
    # methods table: availability and rhos come from the data; drivesplit stays "coming soon"
    avail = dict(q(db, "SELECT id, available FROM methods"))
    assert avail == {"vanilla": 1, "random_split": 1, "apt": 1, "lofi": 1, "tome": 1, "drivesplit": 0}

    # interventions: the 8 demo ops for vanilla, actions recorded, drift is M5's (vs a_self)
    iv = q(db, "SELECT op, mode, input_change, path, ade_p, skipped FROM interventions WHERE frame_id = "
               f"'{fid}' ORDER BY id")
    assert {r[0] for r in iv} == set(PC.DEMO_OPS)
    for _op, _mode, change, path, ade, skipped in iv:
        assert change
        if skipped is None:
            assert len(json.loads(path)) == 20 and ade is not None
    swap = [r for r in iv if r[0] == "ES_SWAP_SPEED" and r[5] is None]
    assert swap and "speed in the prompt 2.0 ->" in swap[0][2]
    cmd = [r for r in iv if r[0] == "CMD_SWAP" and r[5] is None]
    assert cmd and cmd[0][2].startswith("navigation command left (1) ->")
    assert any(r[0] == "DARK" and r[2].startswith("image corruption DARK") for r in iv)

    # resume: nothing is recomputed, the 4th frame is added
    capsys.readouterr()
    assert run() == 0
    out = capsys.readouterr().out
    assert "'skipped_existing': 15" in out and q(db, "SELECT COUNT(*) FROM predictions")[0][0] == 4 * 5
    # acceptance check of #19: vanilla rerun matches the stored path (ADE < 0.03 m)
    assert run("--verify", "3", "--run-id", "v1") == 0
    assert "OK" in capsys.readouterr().out


def test_resume_refuses_a_different_commit(setup, monkeypatch):
    run, db, _ = setup
    assert run("--limit", "1", "--methods", "vanilla", "--interventions-for", "none") == 0
    monkeypatch.setattr(PC, "git_commit_and_dirty", lambda: ("0" * 40, False))
    with pytest.raises(RuntimeError, match="resume from that commit"):
        run("--limit", "1", "--methods", "vanilla", "--interventions-for", "none")


def test_outcome_mapping_rejects_mismatch():
    from types import SimpleNamespace as NS

    a = NS(action=NS(q_p=np.zeros((20, 2)), q_w=np.zeros((10, 2))))
    b = NS(action=NS(q_p=np.ones((20, 2)), q_w=np.zeros((10, 2))))
    zero = {"ade_p": 0.0, "fde_p": 0.0, "ade_w": 0.0, "fde_w": 0.0}
    outcomes = [NS(intervention="SELF", skipped=None, drift=zero, commentary_mode="held"),
                NS(intervention="DARK", skipped=None, drift=zero, commentary_mode="regen"),
                NS(intervention="NEGATE", skipped="n/a", drift=None, commentary_mode="held")]
    fp = NS(frame_id="f", self_tf=a, outcomes=outcomes)
    assert PC.outcome_rollouts(fp, [a, a, a]) == [a, a, None]
    with pytest.raises(RuntimeError, match="does not match"):
        PC.outcome_rollouts(fp, [a, a, b])
    with pytest.raises(RuntimeError, match="left over"):
        PC.outcome_rollouts(fp, [a, a, a, a])
    with pytest.raises(RuntimeError, match="fewer"):
        PC.outcome_rollouts(fp, [a, a])


def test_mixed_schema_frames_csv(tmp_path):
    """frames.csv may mix phase-0 rows and M6 junction rows; empty cells must not confuse M5's reader."""
    path = tmp_path / "frames.csv"
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["scenario", "route", "frame", "rgb_path", "sample_id", "image_path"])
        w.writeheader()
        w.writerow({"scenario": "S", "route": "R", "frame": "3", "rgb_path": "x/rgb/0003.jpg"})
    src = PC.load_frame_records(path, tmp_path)
    assert src.rows == [{"scenario": "S", "route": "R", "frame": "3", "rgb_path": "x/rgb/0003.jpg"}]
    assert "sample_id" not in src.rows[0]


def test_drivesplit_rows_appear_once_fu3_is_configured(setup, tmp_path):
    """After FU-3 only config changes: the same command adds drivesplit rows and flips it to available."""
    run, db, _ = setup
    ckpt = tmp_path / "policy.pt"
    ckpt.write_bytes(b"synthetic")  # the M4 test backend checks this marker
    assert run("--limit", "2", "--methods", "vanilla,drivesplit", "--interventions-for", "drivesplit",
               "--ops", "CMD_SWAP,DARK", f"vision.checkpoint_path={ckpt}",
               "calibration.final.split_backend_factory=tests.calibration.test_drivesplit_adapter:fake_factory") == 0
    import json

    masks = [json.loads(m) for (m,) in q(db, "SELECT merged_mask FROM predictions WHERE method = 'drivesplit'")]
    assert len(masks) == 2 and all(sum(m) == merge_count(8, 2, 0.5) for m in masks)
    assert dict(q(db, "SELECT id, available FROM methods"))["drivesplit"] == 1
    assert {op for (op,) in q(db, "SELECT op FROM interventions WHERE method = 'drivesplit'")} == {"CMD_SWAP", "DARK"}
