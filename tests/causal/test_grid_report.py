"""Grid report (handoff Phase 1 item 6): aggregation over seeds and the three figures."""

from __future__ import annotations

import math

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("matplotlib")

from drivesplit.causal import grid_report as R  # noqa: E402
from drivesplit.causal.grid import GRID_FIELDS  # noqa: E402


def _row(model, rho, seed, cond, mm, metric, dist, value, lo=None, hi=None, flagged=False, log2=None):
    r = dict.fromkeys(GRID_FIELDS)
    r.update(grid_id="g", cell_id=f"{model}_rho{rho:g}_s{seed}", model=model, rho_target=rho,
             rho_llm_realized=rho, seed=seed, condition=cond, mask_mode=mm, n_frames=10, metric=metric, dist=dist,
             value=None if flagged else value, log2=None if flagged else (math.log2(value) if log2 is None else log2),
             ci_low=None if flagged else lo, ci_high=None if flagged else hi, flagged=flagged, value_raw=value, n=10)
    return r


def _grid():
    rows = []
    for seed, v in ((42, 2.0), (43, 4.0), (44, 8.0)):
        rows.append(_row("vanilla", 1.0, seed, "clean", "none", "sr", "ade_p", v, v / 2, v * 2))
        rows.append(_row("random_split", 0.5, seed, "clean", "mask_held", "sr", "ade_p", v * 2, v, v * 4,
                         flagged=(seed == 44)))
        rows.append(_row("random_split", 0.5, seed, "clean", "mask_held", "rho_NEGATE", "ade_p", 0.5, 0.25, 1.0))
        rows.append(_row("random_split", 0.5, seed, "clean", "mask_held", "follow_through", "SELF/held",
                         0.6 + 0.1 * (seed - 42), log2=float("nan")))
        for rho, mm in ((1.0, "none"), (0.5, "mask_held")):
            rows.append(_row("vanilla" if rho == 1.0 else "random_split", rho, seed, "clean", mm, "cis", "ade_p",
                             0.3 if rho == 1.0 else 0.2, 0.25, 0.35, log2=float("nan")))
        for lab, v in (("stop", 0.1), ("accel", 0.9)):
            rows.append(_row("vanilla", 1.0, seed, "clean", "none", "rho_NEGATE_by_label", f"ade_p:{lab}", v,
                             log2=float("nan")))
    return pd.DataFrame(rows)


def test_aggregate_over_seeds():
    a = R.aggregate(_grid())
    van = a[(a.model == "vanilla") & (a.metric == "sr")].iloc[0]
    assert van.value == 4.0 and van.log2 == 2.0  # median of 2, 4, 8
    assert (van.ci_low, van.ci_high) == (1.0, 16.0)  # envelope of the per-seed CIs
    assert (van.n_seeds, van.n_flagged) == (3, 0)
    rs = a[(a.model == "random_split") & (a.metric == "sr")].iloc[0]
    assert rs.n_seeds == 2 and rs.n_flagged == 1  # the flagged seed is left out, and counted
    assert rs.value == pytest.approx(6.0)
    ft = a[a.metric == "follow_through"].iloc[0]
    assert ft.value == pytest.approx(0.7) and ft.lo == pytest.approx(0.6) and ft.hi == pytest.approx(0.8)


def test_all_flagged_gives_no_value():
    df = _grid()
    df.loc[df.metric == "sr", ["value", "log2", "ci_low", "ci_high"]] = None
    df.loc[df.metric == "sr", "flagged"] = True
    a = R.aggregate(df)
    sr = a[a.metric == "sr"]
    assert sr["value"].isna().all() and (sr["n_seeds"] == 0).all()


def test_write_grid_report(tmp_path):
    gdir = tmp_path / "g"
    gdir.mkdir()
    _grid().to_csv(gdir / "grid_summary.csv", index=False)
    md = R.write_grid_report(gdir)
    for f in ("grid_table.csv", "fig_sr_vs_rho.png", "fig_cis_vs_rho.png", "fig_rho_op.png",
              "fig_follow_through_vs_rho.png"):
        assert (gdir / "report" / f).exists(), f
    text = md.read_text(encoding="utf-8")
    assert "log2 SR" in text and "flagged" in text
    assert "rho_NEGATE by source label" in text
    assert "| CIS |" in text and "0.3 [0.25, 0.35]" in text
    assert "| model | rho | mask | stop | accel |" in text  # labels are columns, in decision order
