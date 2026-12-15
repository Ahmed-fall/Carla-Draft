"""Tests for drivesplit.causal.io: per-frame parquet (handoff 5.3) and the summary CSV row."""

from __future__ import annotations

import csv
import sys
import types
from pathlib import Path

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

from drivesplit.causal.io import FRAME_FIELDS, frame_row, summary_row_injection, write_frames  # noqa: E402

SPEC_FIELDS = (
    "run_id, git_commit, seed, model, rho_target, rho_vit_realized, rho_llm_realized, n_tokens_vit, "
    "n_tokens_llm, intervention, condition, mask_mode, commentary_mode, ade_p, fde_p, ade_w, fde_w, "
    "decision_label, follow_through, frame_id, scenario_name, ms_per_frame"
).split(", ")


def _row(**kw):
    base = dict(
        run_id="r1", git_commit="abc", seed=42, model="vanilla", rho_target=None, rho_vit_realized=1.0,
        rho_llm_realized=1.0, n_tokens_vit=2048, n_tokens_llm=512, intervention="SELF", condition="clean",
        mask_mode="none", commentary_mode="held", ade_p=0.0, fde_p=0.0, ade_w=0.0, fde_w=0.0,
        decision_label="accel", follow_through=None, frame_id="S/R/0001", scenario_name="S", ms_per_frame=12.5,
    )
    base.update(kw)
    return frame_row(**base)


def test_frame_fields_follow_handoff_5_3_order() -> None:
    assert list(FRAME_FIELDS) == SPEC_FIELDS


def test_frame_row_requires_every_spec_field() -> None:
    with pytest.raises(TypeError):
        frame_row(run_id="r1")


def test_frame_row_keeps_extra_columns() -> None:
    r = _row(extra={"reinjection": "id", "max_abs_m": 0.0})
    assert r["reinjection"] == "id" and r["max_abs_m"] == 0.0


def test_frame_row_rejects_extra_overwriting_spec_field() -> None:
    with pytest.raises(ValueError):
        _row(extra={"ade_p": 1.0})


def test_write_frames_parquet_roundtrip(tmp_path: Path) -> None:
    rows = [_row(frame_id=f"S/R/{i:04d}", ade_p=float(i), extra={"reinjection": "id"}) for i in range(3)]
    path = write_frames(rows, tmp_path, "run_x")
    assert path == tmp_path / "run_x" / "frames.parquet"
    df = pd.read_parquet(path)
    assert list(df.columns[: len(SPEC_FIELDS)]) == SPEC_FIELDS
    assert df["ade_p"].tolist() == [0.0, 1.0, 2.0]
    assert (df["reinjection"] == "id").all()


def test_write_frames_refuses_to_overwrite(tmp_path: Path) -> None:
    write_frames([_row()], tmp_path, "run_x")
    with pytest.raises(FileExistsError):
        write_frames([_row()], tmp_path, "run_x")


def test_write_frames_empty_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        write_frames([], tmp_path, "run_x")


@pytest.fixture()
def fake_fcntl(monkeypatch):
    """experiment_logger imports the Unix-only fcntl; provide a no-op on Windows for tests."""
    if "fcntl" not in sys.modules:
        try:
            import fcntl  # noqa: F401
        except ImportError:
            mod = types.ModuleType("fcntl")
            mod.LOCK_EX, mod.LOCK_UN = 2, 8
            mod.flock = lambda *a, **k: None
            monkeypatch.setitem(sys.modules, "fcntl", mod)
    monkeypatch.delitem(sys.modules, "drivesplit.utils.experiment_logger", raising=False)


def test_summary_row_written_to_shared_csv(tmp_path: Path, fake_fcntl) -> None:
    csv_path = tmp_path / "experiment_log.csv"
    rates_id = {"q_p": 1.0, "q_w": 1.0, "both": 1.0, "n": 1000}
    rates_str = {"q_p": 0.998, "q_w": 0.996, "both": 0.995, "n": 1000}
    row = summary_row_injection(
        run_id="m5_phase0_injection_fp32_s42", seed=42, dtype="fp32", rates_id=rates_id, rates_string=rates_str,
        median_ade=0.0, max_abs_m=0.0, ms_per_frame=1234.5, n_truncated=3, n_roundtrip_mismatch=40,
        csv_path=csv_path, git_commit="abc1234", git_dirty=False,
    )
    with csv_path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    got = rows[0]
    assert got["member"] == "M5" and got["phase"] == "phase0" and got["method"] == "vanilla"
    assert got["seed"] == "42" and got["rho"] == "1" and got["eval_mode"] == "offline"
    assert got["injection_ade"] == "0"
    assert "id q_p=1.000 q_w=1.000 both=1.000" in got["notes"]
    assert "string q_p=0.998 q_w=0.996 both=0.995" in got["notes"]
    assert "dtype=fp32" in got["notes"] and "gate=PASS" in got["notes"]
    assert row["run_id"] == "m5_phase0_injection_fp32_s42"


def test_summary_gate_uses_string_level_and_fails_below_99_percent(tmp_path: Path, fake_fcntl) -> None:
    rates_id = {"q_p": 1.0, "q_w": 1.0, "both": 1.0, "n": 200}
    rates_str = {"q_p": 0.985, "q_w": 1.0, "both": 0.985, "n": 200}
    row = summary_row_injection(
        run_id="r", seed=42, dtype="bf16", rates_id=rates_id, rates_string=rates_str, median_ade=0.0,
        max_abs_m=0.2, ms_per_frame=1.0, n_truncated=0, n_roundtrip_mismatch=0,
        csv_path=tmp_path / "log.csv", git_commit="x", git_dirty=True,
    )
    assert "gate=FAIL" in row["notes"]


def test_summary_row_phase1(tmp_path, fake_fcntl):
    import csv as _csv

    from drivesplit.causal.io import summary_row_phase1

    ratio = lambda v, flagged=False: {"value": v, "log2": None, "n": 10, "flagged": flagged,
                                      "ci": {"low": v - 0.1, "high": v + 0.1}}
    summary = {
        "n_frames": 10, "dtype": "fp32", "model": "vanilla", "donor_rule": "same_shard_other_route",
        "follow_through_rule": {"speed_method": "simlingo_end", "stopped_rule": "floor"},
        "medians": {"SELF/held": {"ade_p": 1e-5, "ade_w": 2e-5, "fde_p": 0, "fde_w": 0}},
        "follow_through": {"SELF/held": {"rate": 0.8, "n": 5}},
        "bootstrap": {"method": "M5 frame bootstrap (flagged)", "n_resamples": 10000},
        "headline": {"denominator": "CAM_BLANK_regen",
                     "rho_NEGATE__ade_p": ratio(0.3), "rho_NEGATE__ade_w": ratio(0.4),
                     "sr__ade_p": ratio(2.0), "sr__ade_w": ratio(0.5, flagged=True),
                     "ms__ade_p": ratio(0.6), "ms__ade_w": ratio(0.7)},
    }
    log = tmp_path / "log.csv"
    row = summary_row_phase1(summary, run_id="r1", seed=42, ms_per_frame=1234.5, csv_path=log,
                             git_commit="abc", git_dirty=False)
    with log.open(newline="", encoding="utf-8") as fh:
        rows = list(_csv.DictReader(fh))
    assert len(rows) == 1
    r = rows[0]
    assert r["member"] == "M5" and r["phase"] == "phase1" and r["method"] == "vanilla"
    assert float(r["shortcut_ratio"]) == 2.0
    assert float(r["injection_ade"]) == pytest.approx(2e-5)
    assert "den=CAM_BLANK_regen" in r["notes"] and "rho_NEGATE p=0.3 [0.2,0.4]" in r["notes"]
    assert "SR p=2 (log2 1)" in r["notes"] and "flagged=sr__ade_w" in r["notes"]
    assert "follow_through SELF=0.8 (n=5)" in r["notes"] and "CI: M5 frame bootstrap (flagged)" in r["notes"]
    assert row["run_id"] == "r1"
