"""Publication figure helpers. Missing measurements are omitted."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

plt.rcParams.update({"font.size": 9, "axes.spines.right": False, "axes.spines.top": False,
                     "pdf.fonttype": 42, "svg.fonttype": "none", "figure.constrained_layout.use": True})


def save_figure(fig, target):
    path = Path(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(path.with_suffix("." + ext), dpi=300)
    plt.close(fig)


def _complete(table, fields):
    return table.dropna(subset=fields) if set(fields).issubset(table.columns) else table.iloc[:0]


def pareto(table, *, cost, accuracy, target, higher_is_better=False):
    data = _complete(table, [accuracy, cost]).sort_values(cost)
    if data.empty:
        return False
    best = data.groupby(cost, as_index=False)[accuracy].agg("max" if higher_is_better else "min")
    vector = best[accuracy].to_numpy()
    score = -vector if higher_is_better else vector
    floor = np.minimum.accumulate(score)
    frontier = np.r_[True, floor[1:] < floor[:-1]]
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.scatter(data[cost], data[accuracy], s=22)
    ax.plot(best[cost][frontier], best[accuracy][frontier], marker="o")
    ax.set(xlabel=cost, ylabel=accuracy)
    save_figure(fig, target)
    return True


def confidence_intervals(results, *, metric, target):
    selected = [item for item in results if item["metric"] == metric and item.get("absolute_difference_ci95")]
    if not selected:
        return False
    fig, ax = plt.subplots(figsize=(5, max(2, 0.45 * len(selected) + 1.2)))
    for row, item in enumerate(selected):
        lower, upper = item["absolute_difference_ci95"]
        ax.hlines(row, lower, upper)
        ax.plot(item["absolute_difference"], row, "o", color="C0")
    ax.axvline(0, color="0.5", linestyle=":")
    ax.set_yticks(range(len(selected)), [item.get("label", f"Seed {item['seed']}") for item in selected])
    ax.set_xlabel(f"{metric} difference with 95% CI")
    save_figure(fig, target)
    return True


def overlay(image, decisions, target):
    """Draw actual splitter decisions in xy pixel coordinates on their exact input image."""
    width, height = image.size
    if not decisions:
        raise ValueError("Actual splitter decisions are required")
    colors = {14: "#35efdc", 28: "#ffce56", 56: "#ff7c7c"}
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.imshow(image)
    for patch in decisions:
        if not patch["selected"]:
            continue
        x, y, size = patch["x"], patch["y"], patch["size"]
        if size not in colors or min(x, y) < 0 or x + size > width or y + size > height:
            plt.close(fig)
            raise ValueError(f"Patch lies outside the input or has an unsupported resolution: {patch}")
        ax.add_patch(Rectangle((x - 0.5, y - 0.5), size, size, fill=False, lw=0.75, edgecolor=colors[size]))
    ax.axis("off")
    save_figure(fig, target)
