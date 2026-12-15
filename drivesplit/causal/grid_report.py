"""Grid report (handoff Phase 1 item 6) from results/<grid_id>/grid_summary.csv.

    python scripts/m5_grid_report.py results/<grid_id>

Writes into results/<grid_id>/report/: report.md, grid_table.csv (seed-aggregated) and
* fig_sr_vs_rho.png: log2 SR (q_p ADE) against rho, one panel per condition, one line per mask mode;
* fig_rho_op.png: rho_op per text intervention (clean, mask_held), one group per model/rho;
* fig_follow_through_vs_rho.png: follow-through rate against rho (clean, mask_held).

Seeds are aggregated as the median of the per-seed point values; the whisker of a ratio is the
envelope of the per-seed bootstrap CIs (lowest low, highest high), of a rate the range over seeds.
Flagged per-seed values (d_CAMBLANK < 0.05 m, handoff Section 8) are left out and counted in
``n_flagged``; a setting where every seed is flagged has no value. The random-split stub at rho = 1
is vanilla bit for bit (tests), so its lines start at vanilla's rho = 1 point.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, List, Optional, Union

from drivesplit.causal.grid import DEFAULT_CONDITIONS
from drivesplit.causal.report import GRID, INK, INK_2, _style, markdown_table

# categorical order of the reference palette (dataviz skill): blue, orange, aqua
CATEGORICAL = ["#257de0", "#f47230", "#00b894"]
MASK_COLORS = {"mask_held": CATEGORICAL[0], "mask_free": CATEGORICAL[1]}
TEXT_OPS = ("NEGATE", "DELETE", "SWAP")
FT_KEYS = ("SELF/held", "NEGATE/held", "SWAP/held")
KEYS = ["model", "rho_target", "condition", "mask_mode", "metric", "dist"]


def _truthy(v: Any) -> bool:
    if isinstance(v, str):
        return v.strip().lower() == "true"
    return bool(v) and not (isinstance(v, float) and math.isnan(v))


def aggregate(df: Any) -> Any:
    import pandas as pd

    out = []
    for key, g in df.groupby(KEYS, sort=False, dropna=False):
        flagged = g["flagged"].map(_truthy)
        ok = g[~flagged & g["value"].notna()]
        vals = ok["value"].astype(float)
        value = float(vals.median()) if len(vals) else float("nan")
        lo_ci = ok["ci_low"].astype(float).min() if len(ok) else float("nan")
        hi_ci = ok["ci_high"].astype(float).max() if len(ok) else float("nan")
        log2 = math.log2(value) if key[4] == "sr" and value > 0 else float("nan")
        out.append({**dict(zip(KEYS, key)), "value": value, "log2": log2, "ci_low": lo_ci, "ci_high": hi_ci,
                    "lo": float(vals.min()) if len(vals) else float("nan"),
                    "hi": float(vals.max()) if len(vals) else float("nan"),
                    "n_seeds": int(len(vals)), "n_flagged": int(flagged.sum()),
                    "rho_llm_realized": float(g["rho_llm_realized"].astype(float).median())})
    return pd.DataFrame(out)


def _sel(a: Any, **kw: Any) -> Any:
    m = None
    for k, v in kw.items():
        c = a[k].isin(v) if isinstance(v, (list, tuple)) else a[k] == v
        m = c if m is None else (m & c)
    return a[m] if m is not None else a


def _log2(v: float) -> float:
    return math.log2(v) if v == v and v > 0 else float("nan")


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _series(a: Any, metric: str, dist: str, condition: str, mask_mode: str) -> Any:
    """Random-split points for one mask mode, with vanilla's rho = 1 point first."""
    import pandas as pd

    van = _sel(a, model="vanilla", metric=metric, dist=dist, condition=condition)
    rs = _sel(a, model="random_split", metric=metric, dist=dist, condition=condition, mask_mode=mask_mode)
    return pd.concat([van, rs]).sort_values("rho_target", ascending=False)


def _y_whisker(s: Any, log: bool):
    if log:
        y = [_log2(v) for v in s["value"]]
        lo = [_log2(v) for v in s["ci_low"]]
        hi = [_log2(v) for v in s["ci_high"]]
    else:  # CI envelope when the metric has CIs (CIS), else the range over seeds (rates)
        y = list(s["value"])
        lo = [c if c == c else r for c, r in zip(s["ci_low"], s["lo"])]
        hi = [c if c == c else r for c, r in zip(s["ci_high"], s["hi"])]
    return y, lo, hi


def _draw_line(ax, s, color: str, label: str, log: bool, dx: float = 0.0) -> None:
    """Random-split points (dodged by ``dx``) joined to vanilla's rho = 1 point, drawn by _draw_vanilla."""
    y, lo, hi = _y_whisker(s, log)
    van = [m == "vanilla" for m in s["model"]]
    x = [r if v else r + dx for r, v in zip(s["rho_target"], van)]
    for xx, l, h, v in zip(x, lo, hi, van):
        if not v and l == l and h == h:
            ax.plot([xx, xx], [l, h], color=color, linewidth=2, alpha=0.4, solid_capstyle="round")
    pts = [(xx, yy, v) for xx, yy, v in zip(x, y, van) if yy == yy]
    if pts:
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, linewidth=2, label=label)
        own = [p for p in pts if not p[2]]
        ax.plot([p[0] for p in own], [p[1] for p in own], "o", color=color, markersize=7,
                markeredgecolor="white", markeredgewidth=1.5)


def _draw_vanilla(ax, s, log: bool, label: Optional[str] = "vanilla") -> None:
    s = s[s["model"] == "vanilla"]
    if not len(s):
        return
    y, lo, hi = _y_whisker(s, log)
    x = list(s["rho_target"])
    for xx, l, h in zip(x, lo, hi):
        if l == l and h == h:
            ax.plot([xx, xx], [l, h], color=INK, linewidth=2, alpha=0.35, solid_capstyle="round")
    pts = [(xx, yy) for xx, yy in zip(x, y) if yy == yy]
    if pts:
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "o", color=INK, markersize=8,
                markeredgecolor="white", markeredgewidth=1.5, label=label, zorder=5)


def _rho_axis(ax, a: Any) -> None:
    ticks = sorted(set(a["rho_target"].astype(float)))
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.set_xlim(min(ticks) - 0.06, max(ticks) + 0.06)
    ax.grid(axis="y", color=GRID, linewidth=0.6)


def fig_sr_vs_rho(a: Any, path: Path, dist: str = "ade_p") -> None:
    _fig_ratio_vs_rho(a, path, dist, "sr", log=True,
                      ylabel="log2 SR (0 = speed edit moves the\naction as much as a blank camera)",
                      title=f"Shortcut ratio vs token budget ({dist}); whiskers: per-seed CI envelope")


def fig_cis_vs_rho(a: Any, path: Path, dist: str = "ade_p") -> None:
    _fig_ratio_vs_rho(a, path, dist, "cis", log=False,
                      ylabel="CIS (command's share of the\naction shift: command, camera, speed)",
                      title=f"Command influence share vs token budget ({dist}); whiskers: per-seed CI envelope")


def _fig_ratio_vs_rho(a: Any, path: Path, dist: str, metric: str, *, log: bool, ylabel: str, title: str) -> None:
    plt = _plt()
    conds = [c for c in DEFAULT_CONDITIONS if c in set(a["condition"])]
    ncol = min(3, max(1, len(conds)))
    nrow = math.ceil(len(conds) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol + 0.6, 2.9 * nrow + 1.0), sharey=True, squeeze=False)
    modes = [m for m in ("mask_held", "mask_free") if m in set(a["mask_mode"])]
    for ax, cond in zip(axes.flat, conds):
        _style(ax)
        if log:
            ax.axhline(0, color=INK_2, linewidth=0.8, linestyle=(0, (3, 3)))
        for k, mm in enumerate(modes):
            _draw_line(ax, _series(a, metric, dist, cond, mm), MASK_COLORS[mm], "random split, " + mm.replace("_", " "),
                       log=log, dx=0.012 * (2 * k - len(modes) + 1))
        _draw_vanilla(ax, _series(a, metric, dist, cond, modes[0] if modes else "none"), log=log)
        _rho_axis(ax, a)
        if not log:
            ax.set_ylim(bottom=0)
        ax.set_title(cond, color=INK, fontsize=10, loc="left")
    for ax in list(axes.flat)[len(conds):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel, color=INK_2, fontsize=8)
    for ax in axes[-1, :]:
        ax.set_xlabel("rho (share of image tokens kept; 1 = vanilla)", color=INK_2, fontsize=8)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if len(handles) > 1:
        fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.955), frameon=False, fontsize=9,
                   ncol=len(handles))
    fig.suptitle(title, color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def fig_rho_op(a: Any, path: Path, dist: str = "ade_p", condition: str = "clean") -> None:
    plt = _plt()
    sub = _sel(a, condition=condition, dist=dist, mask_mode=["none", "mask_held"])
    settings = sorted({(m, r) for m, r in zip(sub["model"], sub["rho_target"])}, key=lambda t: (-t[1], t[0]))
    ops = [op for op in TEXT_OPS if f"rho_{op}" in set(sub["metric"])]
    fig, ax = plt.subplots(figsize=(1.3 * max(len(settings), 2) * max(len(ops), 1) / 2 + 3, 3.6))
    _style(ax)
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    width = 0.8 / max(len(ops), 1)
    for j, op in enumerate(ops):
        color = CATEGORICAL[j]
        labelled = False
        for i, (m, r) in enumerate(settings):
            row = _sel(sub, model=m, rho_target=r, metric=f"rho_{op}")
            if not len(row):
                continue
            row = row.iloc[0]
            x = i - 0.4 + width * (j + 0.5)
            if row.value == row.value:
                ax.bar(x, row.value, width=width - 0.04, color=color, label=None if labelled else op)
                labelled = True
                if row.ci_low == row.ci_low and row.ci_high == row.ci_high:
                    ax.plot([x, x], [row.ci_low, row.ci_high], color=INK_2, linewidth=1.2)
            else:
                ax.text(x, 0, "flagged", rotation=90, ha="center", va="bottom", fontsize=7, color=INK_2)
    ax.axhline(0, color=INK_2, linewidth=0.8)
    ax.set_xticks(range(len(settings)))
    ax.set_xticklabels([("vanilla" if m == "vanilla" else "random split") + f"\nrho {r:g}" for m, r in settings],
                       color=INK, fontsize=9)
    ax.set_ylabel("rho_op (fraction of a blank camera's effect)", color=INK_2, fontsize=8)
    ax.set_title(f"Effect of text interventions ({condition}, {dist}, mask held); whiskers: per-seed CI envelope",
                 color=INK, fontsize=10, loc="left")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False, fontsize=9, ncol=len(ops), loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def fig_follow_through_vs_rho(a: Any, path: Path, condition: str = "clean") -> None:
    plt = _plt()
    keys = [k for k in FT_KEYS if k in set(_sel(a, metric="follow_through")["dist"])]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    _style(ax)
    for j, k in enumerate(keys):
        s = _series(a, "follow_through", k, condition, "mask_held")
        _draw_line(ax, s, CATEGORICAL[j], k.split("/")[0], log=False, dx=0.008 * (j - (len(keys) - 1) / 2))
        _draw_vanilla(ax, s, log=False, label="vanilla" if j == 0 else None)
    _rho_axis(ax, a)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("rho (share of image tokens kept; 1 = vanilla)", color=INK_2, fontsize=8)
    ax.set_ylabel("follow-through rate", color=INK_2, fontsize=8)
    ax.set_title("Does the action follow the commentary?", color=INK, fontsize=11, loc="left", pad=28)
    ax.text(0, 1.03, f"{condition}, random split with mask held; whiskers: range over seeds", transform=ax.transAxes,
            color=INK_2, fontsize=8)
    if keys:
        h, l = ax.get_legend_handles_labels()
        order = sorted(range(len(l)), key=lambda i: l[i] == "vanilla")
        ax.legend([h[i] for i in order], [l[i] for i in order], frameon=False, fontsize=9, loc="upper left",
                  bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def _cell_text(r: Any, metric: str) -> str:
    if r is None:
        return "–"
    if r["n_seeds"] == 0:
        return "flagged" if r["n_flagged"] else "–"
    v = r["log2"] if metric == "sr" else r["value"]
    s = f"{v:.3g}"
    if metric == "sr" and r["ci_low"] == r["ci_low"] and r["ci_low"] > 0:
        s += f" [{_log2(r['ci_low']):.3g}, {_log2(r['ci_high']):.3g}]"
    elif metric != "follow_through" and r["ci_low"] == r["ci_low"]:
        s += f" [{r['ci_low']:.3g}, {r['ci_high']:.3g}]"
    if r["n_flagged"]:
        s += f" ({r['n_flagged']} flagged)"
    return s


def headline_table(a: Any, dist: str = "ade_p") -> Any:
    import pandas as pd

    cols = [("sr", dist, "log2 SR"), ("rho_NEGATE", dist, "rho NEGATE"), ("rho_DELETE", dist, "rho DELETE"),
            ("rho_SWAP", dist, "rho SWAP"), ("ms", dist, "MS"), ("cis", dist, "CIS"),
            ("follow_through", "SELF/held", "follow-through SELF")]
    cols = [c for c in cols if len(_sel(a, metric=c[0], dist=c[1]))]
    order = {c: i for i, c in enumerate(DEFAULT_CONDITIONS)}
    settings = sorted({(m, r, c, mm) for m, r, c, mm in zip(a["model"], a["rho_target"], a["condition"], a["mask_mode"])},
                      key=lambda t: (t[0] != "vanilla", -t[1], order.get(t[2], 99), t[3]))
    rows: List[dict] = []
    for m, r, c, mm in settings:
        row = {"model": m, "rho": r, "condition": c, "mask": mm}
        for metric, d, name in cols:
            hit = _sel(a, model=m, rho_target=r, condition=c, mask_mode=mm, metric=metric, dist=d)
            row[name] = _cell_text(None if not len(hit) else hit.iloc[0], metric)
        rows.append(row)
    return pd.DataFrame(rows)


LABEL_ORDER = ("stop", "slow", "keep", "accel")


def negate_by_label_table(a: Any, dist: str = "ade_p", condition: str = "clean") -> Any:
    """metrics.md C.8: rho_NEGATE per source label (the label of the model's own commentary)."""
    import pandas as pd

    sub = _sel(a, metric="rho_NEGATE_by_label", condition=condition)
    sub = sub[sub["dist"].astype(str).str.startswith(f"{dist}:")]
    if not len(sub):
        return pd.DataFrame()
    labs = sorted({d.split(":", 1)[1] for d in sub["dist"]},
                  key=lambda x: (LABEL_ORDER.index(x) if x in LABEL_ORDER else 99, x))
    settings = sorted({(m, r, mm) for m, r, mm in zip(sub["model"], sub["rho_target"], sub["mask_mode"])},
                      key=lambda t: (t[0] != "vanilla", -t[1], t[2]))
    rows = []
    for m, r, mm in settings:
        row = {"model": m, "rho": r, "mask": mm}
        for lab in labs:
            hit = _sel(sub, model=m, rho_target=r, mask_mode=mm, dist=f"{dist}:{lab}")
            row[lab] = _cell_text(None if not len(hit) else hit.iloc[0], "rho_NEGATE")
        rows.append(row)
    return pd.DataFrame(rows)


def write_grid_report(grid_dir: Union[str, Path], out_dir: Optional[Union[str, Path]] = None) -> Path:
    import pandas as pd

    grid_dir = Path(grid_dir)
    out = Path(out_dir) if out_dir else grid_dir / "report"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(grid_dir / "grid_summary.csv")
    a = aggregate(df)
    a.to_csv(out / "grid_table.csv", index=False)
    fig_sr_vs_rho(a, out / "fig_sr_vs_rho.png")
    if len(_sel(a, metric="cis")):
        fig_cis_vs_rho(a, out / "fig_cis_vs_rho.png")
    fig_rho_op(a, out / "fig_rho_op.png")
    fig_follow_through_vs_rho(a, out / "fig_follow_through_vs_rho.png")
    seeds = sorted(set(df["seed"]))
    nbl = negate_by_label_table(a)
    md = [
        f"# Phase-1 grid report: {grid_dir.name}",
        "",
        f"{df['cell_id'].nunique()} cells, seeds {seeds}, up to {int(df['n_frames'].max())} frames per setting.",
        "",
        "Values are medians of the per-seed point values on q_p ADE; brackets are the envelope of the per-seed "
        "bootstrap CIs (M5's flagged frame bootstrap, metrics.md C.10). log2 SR > 0: editing the speed in the "
        "prompt moves the action more than blanking the camera. `flagged` = every seed had a CAM_BLANK "
        "denominator < 0.05 m (handoff Section 8), so no value is reported; `(k flagged)` = k seeds left out.",
        "",
        markdown_table(headline_table(a)),
        "",
        "## rho_NEGATE by source label (clean)",
        "",
        "SimLingo trains on \"Do not accelerate\" as a paraphrase of keeping a reduced speed, so a negated "
        "accel sentence is in-distribution text while negated stop/slow/keep sentences are new to the model "
        "(metrics.md C.8). The pooled value above stays the headline.",
        "",
        markdown_table(nbl) if len(nbl) else "_no per-label values_",
        "",
        "![SR vs rho](fig_sr_vs_rho.png)",
        "",
        "![CIS vs rho](fig_cis_vs_rho.png)" if len(_sel(a, metric="cis")) else "",
        "",
        "![rho_op](fig_rho_op.png)",
        "",
        "![follow-through vs rho](fig_follow_through_vs_rho.png)",
        "",
    ]
    path = out / "report.md"
    path.write_text("\n".join(md), encoding="utf-8")
    return path
