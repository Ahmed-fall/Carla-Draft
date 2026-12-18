#!/usr/bin/env python3
"""Export SVG patch-selection overlays from recorded M2 selection metadata.

The SVGs are intentionally generated only from coordinates emitted by the real
M2 runtime.  If an older result predates ``selection_records``, this tool stops
instead of inventing a selection mask.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape


COLORS = {14: "#2f80ed", 28: "#27ae60", 56: "#eb5757"}


def _svg(record: dict, *, title: str, grid: int = 32) -> str:
    ps = record.get("patch_size", [])
    rows = record.get("row", [])
    cols = record.get("col", [])
    heights = record.get("height", [])
    widths = record.get("width", [])
    if not (len(ps) == len(rows) == len(cols) == len(heights) == len(widths)):
        raise ValueError("selection_records fields have different lengths")
    scale = 20
    body = []
    for i, (patch, row, col, height, width) in enumerate(zip(ps, rows, cols, heights, widths)):
        patch = int(patch)
        if patch not in COLORS:
            raise ValueError(f"unsupported patch size {patch}")
        x, y = int(col) * scale, int(row) * scale
        w, h = int(width) * scale, int(height) * scale
        body.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{COLORS[patch]}" '
            f'fill-opacity="0.28" stroke="{COLORS[patch]}" stroke-width="1"><title>'
            f"token {i}: patch{patch} row={row} col={col}</title></rect>"
        )
    legend = (
        '<text x="8" y="650" font-family="sans-serif" font-size="14">'
        "Blue=14, green=28, red=56; coordinates are the actual M2 selection output"
        "</text>"
    )
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="660" height="680" '
        'viewBox="0 0 660 680">'
        f'<title>{escape(title)}</title><rect width="100%" height="100%" fill="white"/>'
        '<text x="8" y="18" font-family="sans-serif" font-size="14">'
        f"{escape(title)}</text>"
        '<rect x="0" y="0" width="640" height="640" fill="#f8f9fa" stroke="#333"/>'
        + "".join(body)
        + legend
        + "</svg>\n"
    )


def export(comparison: dict, output_dir: Path, *, samples_per_budget: int = 1) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for name, rows in comparison.get("records", {}).items():
        if not name.startswith("adaptive:"):
            continue
        for row in rows[:samples_per_budget]:
            records = row.get("vision_stats", {}).get("selection_records")
            if not records:
                continue
            for tile_index, record in enumerate(records):
                if not record.get("patch_size"):
                    continue
                safe_name = name.replace(":", "-")
                path = output_dir / f"{safe_name}-{row['sample_id']}-tile{tile_index}.svg"
                path.write_text(
                    _svg(record, title=f"{name} sample={row['sample_id']} tile={tile_index}"),
                    encoding="utf-8",
                )
                written += 1
    if written == 0:
        raise RuntimeError("No selection_records found; rerun M2 with selection metadata enabled")
    return written


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--samples-per-budget", type=int, default=1)
    args = parser.parse_args()
    comparison = json.loads(args.comparison.read_text(encoding="utf-8"))
    count = export(comparison, args.output_dir, samples_per_budget=args.samples_per_budget)
    print(f"wrote {count} overlays to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
