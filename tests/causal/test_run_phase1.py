"""End-to-end CPU test of the Phase-1 CLI with the tiny SimLingo and synthetic frames."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pd = pytest.importorskip("pandas")
pytest.importorskip("hydra")
pytest.importorskip("pytorch_lightning")

from drivesplit.causal import labels as L  # noqa: E402
from drivesplit.causal import phase1 as P  # noqa: E402
from drivesplit.causal import run_phase1  # noqa: E402
from drivesplit.causal import text as T  # noqa: E402
from drivesplit.causal.adapters.simlingo_adapter import SimLingoAdapter  # noqa: E402

from . import simlingo_fakes as F  # noqa: E402
from .test_run_audit import _records, fake_fcntl  # noqa: E402,F401


class TinyTileAdapter(SimLingoAdapter):
    def prepare(self, sample, *, image_fn=None):
        prep = super().prepare(sample, image_fn=image_fn)
        prep.pixel_values = torch.nn.functional.adaptive_avg_pool2d(
            prep.pixel_values[0, 0], (F.TILE_HW, F.TILE_HW)
        ).unsqueeze(0).unsqueeze(0)
        return prep


SUB = {"accelerate": ["Accelerate", "Speed up"], "decelerate": ["Decelerate"]}


def _main(tmp_path, recs, model, tok, *extra):
    return run_phase1.main(
        ["causal.phase1.run_id=p1", "causal.phase0.device=cpu", "causal.phase1.num_frames=2",
         "causal.phase0.max_new_tokens=6", f"causal.phase0.results_dir={tmp_path.as_posix()}",
         f"causal.phase0.log_csv={(tmp_path / 'log.csv').as_posix()}", *extra],
        adapter_factory=lambda p: TinyTileAdapter(model, tok, F.get_conv_template, device="cpu",
                                                  dtype=torch.float32, num_image_tokens=F.NUM_IMAGE_TOKENS,
                                                  max_new_tokens=int(p["max_new_tokens"]),
                                                  route_as=p.get("route_as") or "target_point"),
        source_factory=lambda p: recs[: int(p["num_frames"])],
        pool_factory=lambda p: recs,
        lexicon_factory=lambda: L.Lexicon.from_subsentences(SUB),
        bank_factory=lambda: T.TemplateBank({}),
    )


def test_cli_end_to_end(tmp_path: Path, fake_fcntl) -> None:
    model, tok = F.build_tiny_simlingo(seed=0)
    recs = _records(tmp_path, 3)
    assert _main(tmp_path, recs, model, tok) == 0
    df = pd.read_parquet(tmp_path / "p1" / "frames.parquet")
    assert df["frame_id"].nunique() == 2
    # decided defaults: all ops incl. donor ops (same_shard_other_route) and CMD_SWAP -> 18 rows per frame
    assert len(df) == 2 * 18
    # decided default: command navigation (metrics.md C.11) -> CMD_SWAP runs; records have command 4
    cmd = df[df["intervention"] == "CMD_SWAP"]
    assert cmd["skipped"].isna().all() and set(cmd["command_to"]) <= {1, 2, 3} and (cmd["command"] == 4).all()
    assert set(df["intervention"]) == set(P.ALL_OPS)
    # all synthetic frames share route "R": no donor under same_shard_other_route -> skipped, not dropped
    assert df[df["intervention"] == "ES_SWAP_SPEED"]["skipped"].str.contains("no ES_SWAP_SPEED donor").all()
    # command mode: the target-point swap is not defined (docs/DECISIONS.md D6a)
    assert df[df["intervention"] == "ES_SWAP_TP"]["skipped"].str.contains("route_as=command").all()
    # follow-through on by default (simlingo_end + floor); tiny model text has no decision -> None
    assert df["follow_through"].isna().all()
    # the tiny model's text has no decision sentence: PARAPHRASE / NEGATE are skipped, DELETE is not
    assert df[df["intervention"] == "NEGATE"]["skipped"].notna().all()
    assert df[df["intervention"] == "DELETE"]["ade_p"].notna().all()
    # SELF is the string-level injection residual: CPU fp32 tiny model -> tiny
    assert (df[df["intervention"] == "SELF"]["ade_p"] < 1e-3).all()
    # corruptions change the input
    assert (df[df["intervention"] == "DARK"]["ade_p"] > 0).all()
    s = json.loads((tmp_path / "p1" / "summary.json").read_text())
    assert s["n_frames"] == 2 and s["ops"][0] == "SELF"
    assert s["donor_rule"] == "same_shard_other_route"
    assert s["follow_through_rule"] == {"speed_method": "simlingo_end", "stopped_rule": "floor"}
    assert "ms__ade_p" in s and "CAM_BLANK/regen" in s["medians"]
    import csv as _csv

    with (tmp_path / "log.csv").open(newline="", encoding="utf-8") as fh:
        logged = list(_csv.DictReader(fh))
    assert len(logged) == 1 and logged[0]["phase"] == "phase1" and "den=CAM_BLANK_regen" in logged[0]["notes"]


def test_cli_ops_subset_and_blocked(tmp_path: Path, fake_fcntl) -> None:
    model, tok = F.build_tiny_simlingo(seed=0)
    recs = _records(tmp_path, 1)
    assert _main(tmp_path, recs, model, tok, "causal.phase1.ops=SELF,DELETE") == 0
    df = pd.read_parquet(tmp_path / "p1" / "frames.parquet")
    assert set(df["intervention"]) == {"SELF", "DELETE"}
    with pytest.raises(ValueError, match="blocked"):
        _main(tmp_path, recs, model, tok, "causal.phase1.run_id=p2", "causal.phase1.ops=SWAP",
              "causal.phase1.donor_rule=null")


def test_cli_with_donor_rule(tmp_path: Path, fake_fcntl) -> None:
    import dataclasses

    model, tok = F.build_tiny_simlingo(seed=0)
    recs = [dataclasses.replace(r, route=f"R{i}", speed=[0.0, 1.0, 6.0, 9.0][i], commentary="Follow the route. Decelerate." if i % 2 else
                                "Follow the route. Accelerate.")
            for i, r in enumerate(_records(tmp_path, 4))]
    code = run_phase1.main(
        ["causal.phase1.run_id=p3", "causal.phase0.device=cpu", "causal.phase1.num_frames=2",
         "causal.phase0.max_new_tokens=6", f"causal.phase0.results_dir={tmp_path.as_posix()}",
         "causal.phase1.donor_rule=same_shard_other_route", "causal.phase1.bootstrap_resamples=50",
         f"causal.phase0.log_csv={(tmp_path / 'log.csv').as_posix()}",
         "causal.phase1.ops=SELF,ES_SWAP_SPEED,ES_SWAP_TP,CAM_BLANK"],
        adapter_factory=lambda p: TinyTileAdapter(model, tok, F.get_conv_template, device="cpu",
                                                  dtype=torch.float32, num_image_tokens=F.NUM_IMAGE_TOKENS,
                                                  max_new_tokens=int(p["max_new_tokens"]),
                                                  route_as=p.get("route_as") or "target_point"),
        source_factory=lambda p: recs[: int(p["num_frames"])],
        pool_factory=lambda p: recs,
        lexicon_factory=lambda: L.Lexicon.from_subsentences(SUB),
        bank_factory=lambda: T.TemplateBank({}),
    )
    assert code == 0
    df = pd.read_parquet(tmp_path / "p3" / "frames.parquet")
    es = df[df["intervention"] == "ES_SWAP_SPEED"]
    assert len(es) == 4 and es["skipped"].isna().all()  # 2 frames x (held, regen)
    assert (abs(es["donor_speed"] - es["frame_id"].map({"S/R/0000": 0.0, "S/R/0001": 1.0})) >= 3).all()
    s = json.loads((tmp_path / "p3" / "summary.json").read_text())
    assert s["donor_rule"] == "same_shard_other_route" and "sr__ade_p__held" in s


def test_cli_follow_through_options(tmp_path: Path, fake_fcntl) -> None:
    model, tok = F.build_tiny_simlingo(seed=0)
    recs = _records(tmp_path, 1)
    base = ["causal.phase1.ops=SELF"]
    with pytest.raises(ValueError, match="stopped_rule"):
        _main(tmp_path, recs, model, tok, *base, "causal.phase1.follow_through.stopped_rule=null")
    assert _main(tmp_path, recs, model, tok, *base, "causal.phase1.run_id=p4",
                 "causal.phase1.follow_through.speed_method=simlingo_end",
                 "causal.phase1.follow_through.stopped_rule=floor") == 0
    s = json.loads((tmp_path / "p4" / "summary.json").read_text())
    assert s["follow_through_rule"] == {"speed_method": "simlingo_end", "stopped_rule": "floor"}


def test_cli_resume_after_crash_matches_straight_run(tmp_path: Path, fake_fcntl) -> None:
    model, tok = F.build_tiny_simlingo(seed=0)
    recs = _records(tmp_path, 3)

    def crashing(p):
        for i, r in enumerate(recs):
            if i == 2:
                raise RuntimeError("simulated crash")
            yield r

    common = ["causal.phase1.ops=SELF,DELETE,CAM_BLANK,DARK", "causal.phase1.flush_every=1",
              "causal.phase1.num_frames=3", "causal.phase1.bootstrap_resamples=0"]
    args = dict(
        adapter_factory=lambda p: TinyTileAdapter(model, tok, F.get_conv_template, device="cpu",
                                                  dtype=torch.float32, num_image_tokens=F.NUM_IMAGE_TOKENS,
                                                  max_new_tokens=int(p["max_new_tokens"]),
                                                  route_as=p.get("route_as") or "target_point"),
        pool_factory=lambda p: recs, lexicon_factory=lambda: L.Lexicon.from_subsentences(SUB),
        bank_factory=lambda: T.TemplateBank({}),
    )
    base = ["causal.phase0.device=cpu", "causal.phase0.max_new_tokens=6",
            f"causal.phase0.results_dir={tmp_path.as_posix()}", f"causal.phase0.log_csv={(tmp_path / 'log.csv').as_posix()}"]
    with pytest.raises(RuntimeError, match="simulated"):
        run_phase1.main([*base, *common, "causal.phase1.run_id=res"], source_factory=crashing, **args)
    assert not (tmp_path / "res" / "frames.parquet").exists()
    assert len(list((tmp_path / "res" / "parts").glob("part_*.parquet"))) == 2

    seen = []

    def full(p):
        for r in recs:
            seen.append(r.frame_id)
            yield r

    assert run_phase1.main([*base, *common, "causal.phase1.run_id=res"], source_factory=full, **args) == 0
    assert run_phase1.main([*base, *common, "causal.phase1.run_id=straight"], source_factory=lambda p: recs,
                           **args) == 0
    a = pd.read_parquet(tmp_path / "res" / "frames.parquet")
    b = pd.read_parquet(tmp_path / "straight" / "frames.parquet")
    cols = ["frame_id", "intervention", "commentary_mode", "ade_p", "fde_p", "ade_w", "fde_w", "skipped"]
    pd.testing.assert_frame_equal(a[cols].sort_values(cols[:3]).reset_index(drop=True),
                                  b[cols].sort_values(cols[:3]).reset_index(drop=True))
    assert (tmp_path / "res" / "run_meta.json").exists() and not (tmp_path / "res" / "parts").exists()
    # resumed run: settings must match
    with pytest.raises(FileExistsError):
        run_phase1.main([*base, *common, "causal.phase1.run_id=res"], source_factory=full, **args)



def test_cli_failure_after_finalize_is_recoverable(tmp_path: Path, fake_fcntl, monkeypatch) -> None:
    """frames.parquet written, then the summary/log step fails: a rerun with the same run_id finishes the run."""
    from drivesplit.utils.experiment_logger import read_experiment_log

    model, tok = F.build_tiny_simlingo(seed=0)
    recs = _records(tmp_path, 3)
    extra = ["causal.phase1.ops=SELF,DELETE", "causal.phase1.bootstrap_resamples=0"]
    real = run_phase1.summary_row_phase1

    def broken_log(*a, **k):
        raise RuntimeError("experiment_log header mismatch")

    monkeypatch.setattr(run_phase1, "summary_row_phase1", broken_log)
    with pytest.raises(RuntimeError, match="header mismatch"):
        _main(tmp_path, recs, model, tok, *extra)
    assert (tmp_path / "p1" / "frames.parquet").is_file()
    frames_before = (tmp_path / "p1" / "frames.parquet").read_bytes()

    monkeypatch.setattr(run_phase1, "summary_row_phase1", real)
    monkeypatch.setattr("drivesplit.utils.git_info.get_git_commit", lambda: "another_commit")

    def no_model(p):
        raise AssertionError("a finished run must not reload the model")

    assert run_phase1.main(
        ["causal.phase1.run_id=p1", "causal.phase0.device=cpu", "causal.phase1.num_frames=2",
         "causal.phase0.max_new_tokens=6", f"causal.phase0.results_dir={tmp_path.as_posix()}",
         f"causal.phase0.log_csv={(tmp_path / 'log.csv').as_posix()}", *extra],
        adapter_factory=no_model, source_factory=lambda p: recs[:2], pool_factory=lambda p: recs,
        lexicon_factory=lambda: L.Lexicon.from_subsentences(SUB), bank_factory=lambda: T.TemplateBank({}),
    ) == 0
    assert (tmp_path / "p1" / "frames.parquet").read_bytes() == frames_before
    summary = json.loads((tmp_path / "p1" / "summary.json").read_text(encoding="utf-8"))
    frames_commit = pd.read_parquet(tmp_path / "p1" / "frames.parquet")["git_commit"].iloc[0]
    assert summary["git_commit"] == frames_commit != "another_commit"
    assert [r["run_id"] for r in read_experiment_log(tmp_path / "log.csv")] == ["p1"]
    with pytest.raises(FileExistsError):  # now complete: a third run is refused as before
        _main(tmp_path, recs, model, tok, *extra)


def test_cli_target_point_navigation_skips_cmd_swap(tmp_path: Path, fake_fcntl) -> None:
    model, tok = F.build_tiny_simlingo(seed=0)
    recs = _records(tmp_path, 2)
    assert _main(tmp_path, recs, model, tok, "causal.phase0.route_as=target_point",
                 "causal.phase1.ops=SELF,CMD_SWAP", "causal.phase1.num_frames=1") == 0
    df = pd.read_parquet(tmp_path / "p1" / "frames.parquet")
    assert df[df["intervention"] == "CMD_SWAP"]["skipped"].str.contains("not in the prompt").all()
    s = json.loads((tmp_path / "p1" / "summary.json").read_text())
    assert s["route_as"] == "target_point"
