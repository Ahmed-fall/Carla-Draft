"""Resumable runs (drivesplit/causal/checkpoint.py): rows saved in parts, resumed by run_id."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

from drivesplit.causal.checkpoint import RunParts  # noqa: E402
from drivesplit.causal.io import FRAME_FIELDS, frame_row  # noqa: E402

META = {"ops": ["SELF", "NEGATE"], "seed": 42, "dtype": "fp32"}


def _rows(frame_id, skipped=None, ft=None):
    nan = float("nan")
    return [frame_row(run_id="r", git_commit="g", seed=42, model="m", rho_target=None, rho_vit_realized=1.0,
                      rho_llm_realized=1.0, n_tokens_vit=512, n_tokens_llm=512, intervention=op, condition="clean",
                      mask_mode="none", commentary_mode="held", ade_p=nan if skipped else 0.1, fde_p=0.2,
                      ade_w=0.3, fde_w=0.4, decision_label="accel", follow_through=ft, frame_id=frame_id,
                      scenario_name="S", ms_per_frame=1.0,
                      extra={"skipped": skipped if op == "NEGATE" else None, "donor_tps": [[1.0, 2.0], [3.0, 4.0]]})
            for op in ("SELF", "NEGATE")]


def test_parts_flush_and_resume(tmp_path: Path):
    rp = RunParts(tmp_path, "run", META, flush_every=2)
    for f in ("a", "b", "c"):
        rp.add(f, _rows(f))
    # two frames flushed automatically, "c" still buffered and lost on a crash
    assert len(list((tmp_path / "run" / "parts").glob("part_*.parquet"))) == 1
    rp2 = RunParts(tmp_path, "run", META, flush_every=2)
    assert rp2.done_ids() == {"a", "b"}
    rp2.add("c", _rows("c", skipped="no decision", ft=True))
    out = rp2.finalize()
    df = pd.read_parquet(out)
    assert list(df.columns[: len(FRAME_FIELDS)]) == list(FRAME_FIELDS)
    assert sorted(df.frame_id.unique()) == ["a", "b", "c"] and len(df) == 6
    assert not (tmp_path / "run" / "parts").exists()


def test_loaded_rows_have_none_not_nan(tmp_path: Path):
    rp = RunParts(tmp_path, "run", META, flush_every=1)
    rp.add("a", _rows("a"))
    rp.add("b", _rows("b", skipped="no decision", ft=False))
    rows = RunParts(tmp_path, "run", META).load_rows()
    a_neg = [r for r in rows if r["frame_id"] == "a" and r["intervention"] == "NEGATE"][0]
    assert a_neg["skipped"] is None and a_neg["follow_through"] is None
    b_neg = [r for r in rows if r["frame_id"] == "b" and r["intervention"] == "NEGATE"][0]
    assert b_neg["skipped"] == "no decision" and math.isnan(b_neg["ade_p"]) and b_neg["follow_through"] is False


def test_resume_refuses_changed_settings(tmp_path: Path):
    rp = RunParts(tmp_path, "run", META, flush_every=1)
    rp.add("a", _rows("a"))
    with pytest.raises(ValueError, match="seed"):
        RunParts(tmp_path, "run", {**META, "seed": 43})


def test_finished_run_is_not_reopened(tmp_path: Path):
    rp = RunParts(tmp_path, "run", META, flush_every=1)
    rp.add("a", _rows("a"))
    rp.finalize()
    with pytest.raises(FileExistsError):
        RunParts(tmp_path, "run", META)


def test_duplicate_frame_rejected(tmp_path: Path):
    rp = RunParts(tmp_path, "run", META, flush_every=1)
    rp.add("a", _rows("a"))
    with pytest.raises(ValueError, match="already"):
        rp.add("a", _rows("a"))
