"""Phase-1 report (drivesplit/causal/report.py): tables and figures from a run directory."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("matplotlib")
pytest.importorskip("pyarrow")

from drivesplit.causal import phase1 as P  # noqa: E402
from drivesplit.causal import report as R  # noqa: E402
from drivesplit.causal.io import write_frames  # noqa: E402

from .test_phase1 import GEN_TEXT, FakeAdapter, _rec  # noqa: E402
from drivesplit.causal import labels as L  # noqa: E402
from drivesplit.causal import text as T  # noqa: E402
from .test_phase1 import AUG, SUB  # noqa: E402


@pytest.fixture()
def run_dir(tmp_path: Path) -> Path:
    lex, bank = L.Lexicon.from_subsentences(SUB), T.TemplateBank(AUG)
    rows = []
    for i in range(4):
        text = GEN_TEXT if i < 3 else "Follow the route. Decelerate due to the car."
        fp = P.run_phase1_frame(FakeAdapter(gen_text=text), _rec(i), ops=P.PHASE1_OPS, seed=42,
                                lexicon=lex, bank=bank)
        rows += P.phase1_rows(fp, run_id="r", git_commit="g", seed=42, model="fake", scenario_name="S",
                              gt_commentary=GEN_TEXT, lexicon=lex)
    path = write_frames(rows, tmp_path, "r")
    (path.parent / "summary.json").write_text(json.dumps({"run_id": "r", **P.summarize(rows, n_resamples=100)}, default=str))
    return path.parent


def test_op_table(run_dir):
    df, _ = R.load_run(run_dir)
    t = R.op_table(df)
    row = t[(t.intervention == "NEGATE") & (t.commentary_mode == "held")].iloc[0]
    assert row["n"] == 4 and row["skipped"] == 0
    assert row["ade_w_median"] > 0 and row["ade_w_q25"] <= row["ade_w_median"] <= row["ade_w_q75"]
    # fixed order: SELF first, corruptions last
    assert list(t.intervention)[0] == "SELF" and list(t.intervention)[-1] == "DARK"


def test_label_table(run_dir):
    df, _ = R.load_run(run_dir)
    t = R.label_table(df, "ade_w")
    assert list(t.columns) == ["slow", "accel"]
    assert "NEGATE/held" in t.index


def test_ratio_table_from_summary(run_dir):
    _, s = R.load_run(run_dir)
    t = R.ratio_table(s)
    assert {"metric", "op", "distance", "denominator", "value", "n", "flagged"} <= set(t.columns)
    assert set(t.metric) == {"rho", "MS"}
    assert set(t[t.metric == "rho"].denominator) == {"CAM_BLANK_regen", "CAM_BLANK_held"}
    assert {"ci_low", "ci_high"} <= set(t.columns)


def test_write_report(run_dir):
    out = R.write_report(run_dir)
    for name in ("report.md", "op_table.csv", "ratio_table.csv", "fig_d_by_op.png", "fig_label_heatmap.png"):
        assert (out / name).exists() and (out / name).stat().st_size > 0, name
    md = (out / "report.md").read_text(encoding="utf-8")
    assert "| NEGATE | held |" in md and "fig_d_by_op.png" in md
    assert "flagged" in md and "ci_low" in md and "not M6" in md


def test_markdown_table_formats_nan_and_floats():
    t = pd.DataFrame({"a": ["x"], "b": [0.123456], "c": [float("nan")], "d": [True]})
    md = R.markdown_table(t)
    assert md.splitlines()[0] == "| a | b | c | d |"
    assert "| x | 0.1235 | – | True |" in md


def test_label_ratio_table(run_dir):
    _, s = R.load_run(run_dir)
    t = R.label_ratio_table(s)
    assert {"label", "n_frames", "metric", "op", "distance", "denominator", "value"} <= set(t.columns)
    assert set(t.label) == {"accel", "slow"}
    md = (R.write_report(run_dir) / "report.md").read_text(encoding="utf-8")
    assert "## Ratios by decision label" in md


def test_report_mentions_follow_through(run_dir):
    md = (R.write_report(run_dir) / "report.md").read_text(encoding="utf-8")
    assert "## Follow-through" in md and "not computed" in md


def test_flagged_ratio_not_shown_in_markdown():
    t = R.ratio_table({"sr__ade_p__regen": {"value": 7.0, "log2": 2.8, "n": 3, "flagged": True}})
    assert math.isnan(t.loc[0, "value"]) and t.loc[0, "value_raw"] == 7.0


def test_cis_rows_and_command_group_table(tmp_path):
    summary = {"run_id": "r", "cis__ade_p__regen": {"value": 0.2, "n": 5, "flagged": False, "ci": {"low": 0.1, "high": 0.3}},
               "by_command": {"junction": {"n_frames": 2, "cis__ade_p__regen": {"value": 0.4, "n": 2, "flagged": False}},
                              "follow_road": {"n_frames": 3, "cis__ade_p__regen": {"value": 0.1, "n": 3, "flagged": False}}}}
    t = R.ratio_table(summary)
    r = t[t.metric == "CIS"].iloc[0]
    assert (r.op, r.distance, r.denominator, r.value, r.ci_low) == (
        "CMD_SWAP", "ade_p", "CMD+CAM_BLANK+ES_SWAP_SPEED regen", 0.2, 0.1)
    g = R.command_ratio_table(summary)
    assert list(g.group) == ["junction", "follow_road"] and list(g.value) == [0.4, 0.1]
