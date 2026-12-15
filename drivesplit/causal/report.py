"""Phase-1 report: tables and figures from results/<run_id>/{frames.parquet, summary.json}.

    python scripts/m5_phase1_report.py results/<run_id>

Writes into results/<run_id>/report/: report.md, op_table.csv, ratio_table.csv,
fig_d_by_op.png (median and IQR of d per intervention, q_p and q_w ADE) and
fig_label_heatmap.png (median q_p ADE per intervention and decision label).
CIs come from summary.json (M5's flagged frame bootstrap, metrics.md C.10).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

from drivesplit.causal.phase1 import ALL_OPS, DISTANCES

# reference palette (dataviz skill): sequential blue ramp, inks, gridline
BLUE = "#257de0"
INK, INK_2, GRID = "#191919", "#666666", "#e7e7e7"
SEQ_BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
_MODE_ORDER = {"held": 0, "regen": 1}


def load_run(run_dir: Union[str, Path]) -> Tuple[Any, Dict[str, Any]]:
    import pandas as pd

    run_dir = Path(run_dir)
    df = pd.read_parquet(run_dir / "frames.parquet")
    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    return df, summary


def _order_key(intervention: str, mode: str) -> Tuple[int, int]:
    i = ALL_OPS.index(intervention) if intervention in ALL_OPS else len(ALL_OPS)
    return i, _MODE_ORDER.get(mode, 2)


def op_table(df: Any) -> Any:
    """One row per intervention x commentary mode: n, skipped, median and IQR of each distance."""
    import pandas as pd

    out = []
    for (op, mode), g in df.groupby(["intervention", "commentary_mode"]):
        skipped = g["skipped"].notna() if "skipped" in g else pd.Series(False, index=g.index)
        ok = g[~skipped]
        row: Dict[str, Any] = {"intervention": op, "commentary_mode": mode, "n": int(len(ok)),
                               "skipped": int(skipped.sum())}
        for d in DISTANCES:
            v = ok[d].dropna()
            row[f"{d}_median"] = float(v.median()) if len(v) else float("nan")
            row[f"{d}_q25"] = float(v.quantile(0.25)) if len(v) else float("nan")
            row[f"{d}_q75"] = float(v.quantile(0.75)) if len(v) else float("nan")
        out.append(row)
    out.sort(key=lambda r: _order_key(r["intervention"], r["commentary_mode"]))
    return pd.DataFrame(out).reset_index(drop=True)


def label_table(df: Any, dist: str = "ade_p") -> Any:
    """Median ``dist`` per intervention/mode (rows) and model decision label (columns)."""
    ok = df[df["skipped"].isna()] if "skipped" in df else df
    t = ok.assign(op=ok["intervention"] + "/" + ok["commentary_mode"]).pivot_table(
        index="op", columns="decision_label", values=dist, aggfunc="median")
    order = sorted(t.index, key=lambda s: _order_key(*s.split("/", 1)))
    known = ["stop", "slow", "keep", "accel"]
    cols = [c for c in known if c in t.columns] + sorted(c for c in t.columns if c not in known)
    t = t.loc[order, cols]
    t.columns.name = None
    return t


def ratio_table(summary: Dict[str, Any]) -> Any:
    """rho_<op>__<dist>__den_<denominator> and ms__<dist> entries of summary.json as rows."""
    import pandas as pd

    rows = []
    for key, val in summary.items():
        if not isinstance(val, dict) or "value" not in val:
            continue
        ci = val.get("ci") or {}
        val = {("denominator_m" if k == "denominator" else k): v for k, v in val.items() if k != "ci"}
        val["ci_low"], val["ci_high"] = ci.get("low", float("nan")), ci.get("high", float("nan"))
        if key.startswith("rho_"):
            op, dist, den = key[4:].split("__")
            rows.append({"metric": "rho", "op": op, "distance": dist, "denominator": den[4:], **val})
        elif key.startswith("sr__"):
            dist, mode = key[4:].split("__")
            rows.append({"metric": "SR", "op": "ES_SWAP_SPEED", "distance": dist,
                         "denominator": f"CAM_BLANK_{mode}", **val})
        elif key.startswith("cis__"):  # metrics.md C.11
            dist, mode = key[5:].split("__")
            rows.append({"metric": "CIS", "op": "CMD_SWAP", "distance": dist,
                         "denominator": f"CMD+CAM_BLANK+ES_SWAP_SPEED {mode}", **val})
        elif key.startswith("ms__"):
            rows.append({"metric": "MS", "op": "CAM_BLANK", "distance": key[4:],
                         "denominator": "CAM_BLANK_regen", **val})
    cols = ["metric", "op", "distance", "denominator", "value", "ci_low", "ci_high", "numerator", "denominator_m",
            "n", "flagged"]
    t = pd.DataFrame(rows)
    if t.empty:
        return pd.DataFrame(columns=cols)
    # Section 8: no ratio is reported from a d_CAMBLANK denominator < 0.05 m; raw value kept aside
    t["value_raw"] = t["value"]
    flag = t["flagged"].fillna(False).astype(bool)
    for c in ("value", "log2", "ci_low", "ci_high"):
        if c in t:
            t.loc[flag, c] = float("nan")
    return t.sort_values(["metric", "op", "distance", "denominator"]).reset_index(drop=True)


def follow_through_table(summary: Dict[str, Any]) -> Any:
    import pandas as pd

    rows = [{"intervention/mode": k, "rate": v["rate"], "n": v["n"]}
            for k, v in (summary.get("follow_through") or {}).items()]
    rows.sort(key=lambda r: _order_key(*r["intervention/mode"].split("/", 1)))
    return pd.DataFrame(rows, columns=["intervention/mode", "rate", "n"])


def label_ratio_table(summary: Dict[str, Any]) -> Any:
    """summary["by_label"] as rows: one per label x ratio (point values, no CIs)."""
    import pandas as pd

    frames = []
    for lab, sub in (summary.get("by_label") or {}).items():
        t = ratio_table(sub)
        if len(t):
            t.insert(0, "n_frames", sub.get("n_frames"))
            t.insert(0, "label", lab)
            frames.append(t)
    if not frames:
        return pd.DataFrame(columns=["label", "n_frames", "metric", "op", "distance", "denominator", "value"])
    return pd.concat(frames, ignore_index=True)


def command_ratio_table(summary: Dict[str, Any]) -> Any:
    """summary["by_command"] as rows (frame's own command group x ratio; point values, no CIs)."""
    import pandas as pd

    frames = []
    for group, sub in (summary.get("by_command") or {}).items():
        t = ratio_table(sub)
        if len(t):
            t.insert(0, "n_frames", sub.get("n_frames"))
            t.insert(0, "group", group)
            frames.append(t)
    if not frames:
        return pd.DataFrame(columns=["group", "n_frames", "metric", "op", "distance", "denominator", "value"])
    return pd.concat(frames, ignore_index=True)


def _fmt(v: Any) -> str:
    if v is None:
        return "–"
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, float):
        return "–" if math.isnan(v) else f"{v:.4g}"
    return str(v)


def markdown_table(t: Any) -> str:
    lines = ["| " + " | ".join(map(str, t.columns)) + " |", "|" + "---|" * len(t.columns)]
    for _, r in t.iterrows():
        lines.append("| " + " | ".join(_fmt(v) for v in r.tolist()) + " |")
    return "\n".join(lines)


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def fig_d_by_op(ops: Any, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [f"{r.intervention} ({r.commentary_mode}, n={r.n})" for r in ops.itertuples()]
    y = list(range(len(labels)))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.38 * len(labels) + 1.6), sharey=True)
    for ax, dist, title in zip(axes, ("ade_p", "ade_w"), ("Path q_p: ADE vs a_self (m)", "Speed q_w: ADE vs a_self (m)")):
        _style(ax)
        med, lo, hi = ops[f"{dist}_median"], ops[f"{dist}_q25"], ops[f"{dist}_q75"]
        pos = [(yy, m, l, h) for yy, m, l, h in zip(y, med, lo, hi) if m == m and m > 0]
        for yy, m, l, h in pos:
            ax.plot([max(l, m * 1e-3), h], [yy, yy], color=BLUE, linewidth=2, solid_capstyle="round")
            ax.plot([m], [yy], "o", color=BLUE, markersize=7, markeredgecolor="white", markeredgewidth=1.5)
        if pos:
            ax.set_xscale("log")
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        ax.axvline(0.05, color=INK_2, linewidth=0.8, linestyle=(0, (3, 3)))
        ax.text(0.05, y[0] + 0.6, " 0.05 m", color=INK_2, fontsize=8, va="bottom")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, color=INK, fontsize=9)
    fig.suptitle("Effect of each intervention: median (dot) and interquartile range (line)",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def fig_label_heatmap(t: Any, path: Path, dist: str = "ade_p") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("blues", SEQ_BLUES)
    vals = t.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(1.3 * max(len(t.columns), 2) + 3.2, 0.42 * len(t.index) + 1.4))
    finite = vals[np.isfinite(vals)]
    vmax = float(finite.max()) if finite.size else 1.0
    ax.imshow(np.ma.masked_invalid(vals), cmap=cmap, vmin=0, vmax=vmax or 1.0, aspect="auto")
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            dark = np.isfinite(v) and vmax > 0 and v / vmax > 0.55
            ax.text(j, i, "–" if not np.isfinite(v) else f"{v:.3g}", ha="center", va="center",
                    fontsize=8, color="white" if dark else INK)
    ax.set_xticks(range(len(t.columns)))
    ax.set_xticklabels(t.columns, color=INK, fontsize=9)
    ax.set_yticks(range(len(t.index)))
    ax.set_yticklabels(t.index, color=INK, fontsize=9)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"Median {dist} (m) by the model's decision label", color=INK, fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def write_report(run_dir: Union[str, Path], out_dir: Optional[Union[str, Path]] = None) -> Path:
    run_dir = Path(run_dir)
    out = Path(out_dir) if out_dir else run_dir / "report"
    out.mkdir(parents=True, exist_ok=True)
    df, summary = load_run(run_dir)
    ops = op_table(df)
    ratios = ratio_table(summary)
    labels = label_table(df, "ade_p")
    lr = label_ratio_table(summary)
    ft = follow_through_table(summary)
    cg = command_ratio_table(summary)
    lr.to_csv(out / "label_ratio_table.csv", index=False)
    ops.to_csv(out / "op_table.csv", index=False)
    ratios.to_csv(out / "ratio_table.csv", index=False)
    fig_d_by_op(ops, out / "fig_d_by_op.png")
    fig_label_heatmap(labels, out / "fig_label_heatmap.png")

    brief = ops[["intervention", "commentary_mode", "n", "skipped",
                 "ade_p_median", "ade_w_median", "fde_p_median", "fde_w_median"]]
    lab = labels.reset_index().rename(columns={"op": "intervention/mode"})
    rcols = [c for c in ("metric", "op", "distance", "denominator", "value", "ci_low", "ci_high", "log2", "n",
                                  "flagged") if c in ratios]
    md = [
        f"# Phase-1 report: {summary.get('run_id', run_dir.name)}",
        "",
        f"model `{summary.get('model', '?')}`, dtype `{summary.get('dtype', '?')}`, seed {summary.get('seed', '?')}, "
        f"{df['frame_id'].nunique()} frames, commit `{summary.get('git_commit', '?')}`.",
        "",
        "d = D(a_op, a_self) in metres; the SELF row is D(a_self, a_orig) (injection residual).",
        "",
        "## Distance per intervention (medians)",
        "",
        markdown_table(brief),
        "",
        "![d by intervention](fig_d_by_op.png)",
        "",
        "## Ratios",
        "",
        "Headline: rows with denominator CAM_BLANK_regen (metrics.md C.4); the held rows are diagnostics. "
        "`flagged` = median CAM_BLANK denominator < 0.05 m. "
        + (f"CIs: {summary['bootstrap']['method']}, {summary['bootstrap']['n_resamples']} resamples, "
           f"{summary['bootstrap']['confidence']:.0%}." if summary.get("bootstrap") else "No confidence intervals in this run."),
        "",
        markdown_table(ratios[rcols]) if len(ratios) else "_no ratios (missing PARAPHRASE or CAM_BLANK rows)_",
        "",
        "## Follow-through",
        "",
        (f"Rule: {summary.get('follow_through_rule')}. Rate over rows whose commentary has a committed decision."
         + "\n\n" + markdown_table(ft)) if len(ft) else "_not computed (causal.phase1.follow_through not set)_",
        "",
        "## Ratios by command group",
        "",
        "Group of the frame's own navigation command: junction = turn or straight at an intersection; "
        "CIS = med d_CMD / (med d_CMD + med d_CAMBLANK + med d_ESSWAP) (metrics.md C.11). Point values only.",
        "",
        markdown_table(cg[cg.distance.isin(["ade_p", "ade_w"])][["group", "n_frames", "metric", "op", "distance",
                                                                 "denominator", "value", "flagged"]])
        if len(cg) else "_no command groups (target-point navigation or no CMD_SWAP)_",
        "",
        "## Ratios by decision label",
        "",
        "Point values only, ADE on q_p and q_w; the label is that of the model's own commentary.",
        "",
        markdown_table(lr[lr.distance.isin(["ade_p", "ade_w"])][["label", "n_frames", "metric", "op", "distance",
                                                                 "denominator", "value", "flagged"]])
        if len(lr) else "_no ratios_",
        "",
        "## Median path ADE by decision label",
        "",
        markdown_table(lab),
        "",
        "![by label](fig_label_heatmap.png)",
        "",
    ]
    (out / "report.md").write_text("\n".join(md), encoding="utf-8")
    return out
