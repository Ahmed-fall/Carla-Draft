#!/usr/bin/env python3
"""Generate the M4 offline table and figures from saved audit and M5 CIS results."""

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

COLUMNS = ("method", "rho_target", "rho_llm_realized", "ade_p", "fde_p", "ade_w", "fde_w", "csi",
           "csi_lo", "csi_hi", "adherence_0_15", "d50_m", "cis", "attn_cmd", "attn_img", "llm_tflops",
           "kv_cache_mb", "ms_per_frame", "n_frames")


def _median(values):
    defined = [float(v) for v in values if v not in (None, "") and math.isfinite(float(v))]
    return statistics.median(defined) if defined else None


def read_cis(grid, *, run=None):
    if grid is None:
        return {}
    grid_meta = grid / "grid_meta.json"
    run_meta = run / "run_meta.json" if run is not None else None
    if run_meta is not None and run_meta.is_file() and grid_meta.is_file():
        audit = json.loads(run_meta.read_text(encoding="utf-8"))
        cis = json.loads(grid_meta.read_text(encoding="utf-8"))
        audit_hash, cis_hash = audit.get("sample_sha256"), cis.get("sample_sha256")
        if audit_hash and cis_hash:
            limit = cis["num_frames"]
            sample_size = cis.get("sample_size")
            if audit_hash != cis_hash or limit < len(audit["frame_ids"]) or (
                sample_size is not None and min(limit, sample_size) != len(audit["frame_ids"])
            ):
                raise ValueError("The M4 offline run and CIS grid must use the same pinned junction frames")
    with (grid / "grid_summary.csv").open(newline="", encoding="utf-8") as f:
        return {(r["model"], float(r["rho_target"]), int(r["seed"])): r for r in csv.DictReader(f)
                if r["metric"] == "cis" and r["dist"] == "ade_p" and r["condition"] == "clean"
                and r["mask_mode"] == "none"}


def table_rows(cells, cis):
    groups = defaultdict(list)
    for cell in cells:
        groups[cell["method"], float(cell["rho_target"])].append(cell)
    rows = []
    for (method, rho), group in sorted(groups.items(), key=lambda item: (item[0][0], -item[0][1])):
        row = {k: _median(c.get(k) for c in group) for k in COLUMNS if k != "method"}
        intervals = [c.get("csi_ci") or {} for c in group]
        row.update(method=method, rho_target=rho, n_frames=int(row["n_frames"] or 0),
                   csi_lo=min((i["low"] for i in intervals if i.get("low") is not None), default=None),
                   csi_hi=max((i["high"] for i in intervals if i.get("high") is not None), default=None),
                   cis=_median(cis.get((method, rho, c.get("seed", 42)), {}).get("value") for c in group))
        rows.append(row)
    return rows


def write_table(rows, fields, out, caption):
    with out.with_suffix(".csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    def fmt(value):
        if value is None:
            return ""
        return f"{value:.4g}" if isinstance(value, float) else str(value).replace("|", "\\|")

    with out.with_suffix(".md").open("w", encoding="utf-8") as f:
        f.write(caption + "\n\n")
        f.write("| " + " | ".join(fields) + " |\n")
        f.write("| " + " | ".join("---" for _ in fields) + " |\n")
        for row in rows:
            f.write("| " + " | ".join(fmt(row.get(k)) for k in fields) + " |\n")


def _save(fig, ax, out):
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _tradeoff(rows, x, y, xlabel, ylabel, path):
    fig, ax = plt.subplots()
    for method in sorted({r["method"] for r in rows}):
        points = sorted((r[x], r[y]) for r in rows if r["method"] == method
                        and r[x] is not None and r[y] is not None)
        if points:
            ax.plot(*zip(*points), marker="o", label=method)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    _save(fig, ax, path)


def generate_report(run, *, cis_grid=None, out=None):
    out = out or run / "report"
    out.mkdir(parents=True, exist_ok=True)
    cells = json.loads((run / "summary.json").read_text(encoding="utf-8"))["cells"]
    rows = table_rows(cells, read_cis(cis_grid, run=run))
    write_table(rows, COLUMNS, out / "offline_table",
                "Values are medians across seeds where applicable. CSI bounds span the seed-specific "
                "frame-bootstrap intervals. ViT work is constant across post-ViT methods. "
                "ADE and FDE measure drift from unpruned SimLingo. Time is synchronized wall-clock.")
    for x, y, xlabel, ylabel, name in (
        ("rho_llm_realized", "ade_p", "Realized LLM image-token fraction", "Path ADE (m)", "pareto_ade_vs_rho"),
        ("rho_llm_realized", "csi", "Realized LLM image-token fraction", "CSI", "pareto_csi_vs_rho"),
        ("llm_tflops", "csi", "LLM prompt prefill (TFLOPs)", "CSI", "csi_vs_tflops"),
    ):
        _tradeoff(rows, x, y, xlabel, ylabel, out / f"{name}.png")

    at_half = [c for c in cells if float(c["rho_target"]) == 0.5]
    fig, ax = plt.subplots()
    for method in sorted({c["method"] for c in at_half}):
        group = [c for c in at_half if c["method"] == method]
        rates = defaultdict(list)
        for cell in group:
            for b in cell.get("adherence", []):
                rates[b["bin_centre"]].append(b["rate"])
        points = [(d, _median(rates[d])) for d in sorted(rates)]
        points = [(d, rate) for d, rate in points if rate is not None]
        if points:
            line, = ax.plot(*zip(*points), marker="o", label=method)
            crossing = _median(c.get("d50_m") for c in group)
            if crossing is not None:
                ax.scatter(crossing, 0.5, marker="x", color=line.get_color())
    ax.set(xlabel="Distance to junction (m)", ylabel="Command adherence", ylim=(0, 1))
    _save(fig, ax, out / "adherence_vs_distance.png")

    by_name = {r["method"]: r["csi"] for r in rows if r["rho_target"] == 0.5 and r["csi"] is not None}
    pairs = sorted(m for m in by_name if m + "+logbias" in by_name)
    fig, ax = plt.subplots()
    if pairs:
        ax.bar([i - 0.18 for i in range(len(pairs))], [by_name[m] for m in pairs], width=0.36, label="Plain")
        ax.bar([i + 0.18 for i in range(len(pairs))], [by_name[m + "+logbias"] for m in pairs],
               width=0.36, label="Log-Bias")
    ax.set_xticks(range(len(pairs)), pairs)
    ax.set(ylabel="CSI at target ρ = 0.5")
    _save(fig, ax, out / "logbias_ablation.png")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--cis-grid", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    generate_report(args.run, cis_grid=args.cis_grid, out=args.out)


if __name__ == "__main__":
    main()
