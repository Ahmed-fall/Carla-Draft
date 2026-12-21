#!/usr/bin/env python3
"""Aggregate M3 runs across seeds into one table and figures (synthetic on CPU, SimLingo on the workstation).

    python scripts/m3_summarize_runs.py --runs results/m3_ppo_s42 results/m3_ppo_s43 results/m3_ppo_s44 \
        --out docs/m3/verification --tag simlingo
    python scripts/m3_summarize_runs.py --tuning docs/m3/verification/dual_tuning.json --out docs/m3/verification

Writes ``<tag>_summary.md`` / ``.json`` (per-seed values, mean and min / max over seeds for budget error
and small-hazard recall per method and rho, the two plan checks per seed) and PNG figures. With
``--tuning`` it writes ``dual_tuning.md`` and ``dual_tuning_*.png`` from ``scripts/m3_tune_dual.py``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

SLOT = ["#257de0", "#f47230", "#00b894"]  # validated categorical slots 1-3 (light surface)
GREY = "#9a9a9a"
TEXT, TEXT2 = "#191919", "#666666"


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#cccccc")
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis="x", color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)


def summarise_runs(run_dirs: List[Path], out: Path, tag: str) -> Dict[str, Any]:
    evals = {d.name: json.loads((d / "eval.json").read_text()) for d in run_dirs}
    first = next(iter(evals.values()))
    rhos = list(first["per_rho"])
    methods = list(dict.fromkeys(m for r in rhos for m in first["per_rho"][r]["methods"]))  # ablations: rho 0.5
    agg: Dict[str, Any] = {"runs": list(evals), "rhos": rhos, "budget": {}, "recall": {}, "checks": {}}
    for rho in rhos:
        be = [e["per_rho"][rho]["budget_expected"]["budget_error"] for e in evals.values()]
        agg["budget"][rho] = {"per_seed": be, "mean": float(np.mean(be)), "max": float(np.max(be))}
        agg["recall"][rho] = {}
        for m in methods:
            if m not in first["per_rho"][rho]["methods"]:
                continue
            vals = [e["per_rho"][rho]["methods"][m]["recall"] for e in evals.values()]
            agg["recall"][rho][m] = {"per_seed": vals, "mean": float(np.mean(vals)), "min": float(np.min(vals)),
                                     "max": float(np.max(vals))}
    for name, e in evals.items():
        agg["checks"][name] = {"budget": e.get("budget_target"), "recall": e.get("recall_target"),
                               "n_frames": e["n_frames"], "n_hazards": e["n_hazards"]}
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{tag}_summary.json").write_text(json.dumps(agg, indent=2))

    lines = [f"# M3 results across seeds ({tag})", ""]
    if tag.startswith("synthetic"):
        lines += ["**Synthetic scenes on CPU: verifies M3's mechanics, not a driving result.**", ""]
    lines += [f"Runs: {', '.join(agg['runs'])}. Held-out frames per run: "
              f"{', '.join(str(c['n_frames']) for c in agg['checks'].values())}; small hazards: "
              f"{', '.join(str(c['n_hazards']) for c in agg['checks'].values())}.", "",
              "## Budget control error |P_bar - rho| (expected-count mode; target < 0.03)", "",
              "| rho | per seed | mean | max |", "|---|---|---|---|"]
    for rho, b in agg["budget"].items():
        lines.append(f"| {rho} | {', '.join(f'{v:.4f}' for v in b['per_seed'])} | {b['mean']:.4f} | {b['max']:.4f} |")
    lines += ["", "## Small-hazard fine recall at matched budget (mean over seeds, [min, max])", "",
              "| rho | " + " | ".join(methods) + " |", "|---" * (len(methods) + 1) + "|"]
    for rho in rhos:
        cells = [f"{agg['recall'][rho][m]['mean']:.3f} [{agg['recall'][rho][m]['min']:.3f}, {agg['recall'][rho][m]['max']:.3f}]"
                 if m in agg["recall"][rho] else "-" for m in methods]
        lines.append(f"| {rho} | " + " | ".join(cells) + " |")
    lines += ["", "## Plan checks per seed", "", "| run | budget < 0.03 (worst) | margin at rho 0.5 vs best of uniform / APT "
              "(95 % CI) | +8 points |", "|---|---|---|---|"]
    for name, c in agg["checks"].items():
        b, r = c["budget"] or {}, c["recall"] or {}
        lines.append(f"| {name} | {'PASS' if b.get('passed') else 'FAIL'} ({b.get('worst_error', float('nan')):.4f}) | "
                     f"{r.get('margin_points', float('nan')):.1f} [{r.get('ci_points', [np.nan, np.nan])[0]:.1f}, "
                     f"{r.get('ci_points', [np.nan, np.nan])[1]:.1f}] vs {r.get('best_reference')} | "
                     f"{'PASS' if r.get('passed') else 'FAIL'} |")
    (out / f"{tag}_summary.md").write_text("\n".join(lines) + "\n")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = [m for m in ("policy_exact", "policy_expected", "prior", "entropy", "uniform", "random") if m in methods]
    label = {"policy_exact": "M3 policy (matched budget)", "policy_expected": "M3 policy (dynamic count)",
             "prior": "prior only", "entropy": "APT (pixel entropy)", "uniform": "uniform resizing", "random": "random"}
    fig, axes = plt.subplots(1, len(rhos), figsize=(3.6 * len(rhos), 3.2), sharey=True)
    for ax, rho in zip(np.atleast_1d(axes), rhos):
        for i, m in enumerate(order):
            r = agg["recall"][rho][m]
            col = SLOT[0] if m.startswith("policy") else GREY
            ax.plot([r["min"], r["max"]], [i, i], color=col, linewidth=2, solid_capstyle="round")
            ax.plot(r["mean"], i, "o", color=col, markersize=8, markeredgecolor="white", markeredgewidth=2)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([label[m] for m in order], color=TEXT)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.02)
        ax.set_title(f"rho = {rho}", color=TEXT, fontsize=10)
        ax.set_xlabel("small-hazard recall", color=TEXT2, fontsize=9)
        _style(ax)
    fig.suptitle("Small-hazard fine recall at matched budget (dot: mean over seeds, bar: min to max)",
                 color=TEXT, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / f"{tag}_recall.png", dpi=160)
    plt.close(fig)
    return agg


def summarise_tuning(path: Path, out: Path) -> None:
    res = json.loads(path.read_text())
    rows = ["# Dual step size, dual form and clip ratio (plan work item 4)", "",
            "Synthetic scenes on CPU, 120 PPO updates, 128 frames per rollout, held-out frames, one seed (42). "
            "Budget error = |P_bar - rho| in expected-count mode; target < 0.03. Recall at rho = 0.5 for the "
            "policy at matched budget. These settings check budget-control dynamics; they are re-checked on "
            "SimLingo on the workstation.", "",
            "| setting | dual form | eta | c (augmented) | clip | err 0.70 | err 0.50 | err 0.35 | pass | "
            "train tail signed err | recall 0.5 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in res.items():
        e = r["budget_error"]
        rows.append(f"| {name} | {r['dual_mode']} | {r['eta']} | {r['augmented_coef']} | {r['clip']} | {e['0.70']:.4f} | "
                    f"{e['0.50']:.4f} | {e['0.35']:.4f} | {'PASS' if r['budget_target_passed'] else 'FAIL'} | "
                    f"{r['train_tail_signed_budget_err']:+.4f} | {r['recall_rho0.5']['policy_exact']:.3f} |")
    (out / "dual_tuning.md").write_text("\n".join(rows) + "\n")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    show = [n for n in ("plan_literal", "eq_eta1", "eq_eta1_c10") if n in res]
    names = {"plan_literal": "plan as written: [.]+, eta 0.05", "eq_eta1": "two-sided, eta 1 (integral only)",
             "eq_eta1_c10": "two-sided, eta 1, c 10 (adopted)"}
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for i, n in enumerate(show):
        h = res[n]["history"]
        y = np.convolve([x["mean_signed_budget_err"] for x in h], np.ones(5) / 5, mode="valid")
        ax.plot(np.arange(len(y)) + 5, y, color=SLOT[i], linewidth=2)
        ax.annotate(names[n], (len(y) + 4, y[-1]), xytext=(6, 0), textcoords="offset points", color=TEXT,
                    fontsize=8, va="center")
    ax.axhspan(-0.03, 0.03, color="#eeeeee", zorder=0)
    ax.axhline(0, color="#cccccc", linewidth=1)
    ax.set_xlabel("PPO update", color=TEXT2, fontsize=9)
    ax.set_ylabel("mean realised rho - target (training rollouts)", color=TEXT2, fontsize=9)
    ax.set_title("Budget tracking during training (5-update moving mean; band = +-0.03)", color=TEXT, fontsize=10,
                 loc="left")
    _style(ax)
    ax.grid(axis="y", color="#eeeeee", linewidth=0.8)
    ax.set_xlim(0, len(res[show[0]]["history"]) * 1.45)
    fig.tight_layout()
    fig.savefig(out / "dual_tuning_curves.png", dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--tuning", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="synthetic")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.runs:
        summarise_runs([Path(r) for r in args.runs], out, args.tag)
    if args.tuning:
        summarise_tuning(Path(args.tuning), out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
