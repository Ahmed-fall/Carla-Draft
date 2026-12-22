#!/usr/bin/env python3
"""Export SVG patch-selection overlays from recorded M2 selection metadata.

The SVGs are intentionally generated only from coordinates emitted by the real
M2 runtime.  If an older result predates ``selection_records``, this tool stops
instead of inventing a selection mask.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from xml.sax.saxutils import escape


COLORS = {14: "#2f80ed", 28: "#27ae60", 56: "#eb5757"}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _git_commit() -> str:
    try:
        root = Path(__file__).resolve().parents[1]
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(root), stderr=subprocess.DEVNULL, text=True)
        return out.strip()
    except Exception:
        return ""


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


def export(
    comparison: dict,
    output_dir: Path,
    *,
    samples_per_budget: int = 1,
    rhos: list[float] | None = None,
    tile_index: int | None = None,
    all_tiles: bool = True,
    source_path: str | None = None,
) -> int | dict:
    """Export overlays from a comparison JSON.

    Backward-compatible return: int count when called with legacy args.
    Returns dict with count+manifest when manifest metadata is requested via
    export_with_manifest().
    """
    result = export_with_manifest(
        comparison,
        output_dir,
        samples_per_budget=samples_per_budget,
        rhos=rhos,
        tile_index=tile_index,
        all_tiles=all_tiles,
        source_path=source_path,
    )
    return result["count"]


def export_with_manifest(
    comparison: dict,
    output_dir: Path,
    *,
    samples_per_budget: int = 1,
    rhos: list[float] | None = None,
    tile_index: int | None = None,
    all_tiles: bool = True,
    source_path: str | None = None,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    items = []
    rho_filter = None if rhos is None else {float(r) for r in rhos}
    for name, rows in comparison.get("records", {}).items():
        if not name.startswith("adaptive:"):
            continue
        # name format adaptive:<rho> or similar
        rho = None
        parts = name.split(":", 1)
        if len(parts) == 2:
            try:
                rho = float(parts[1])
            except Exception:
                rho = None
        if rho_filter is not None and (rho is None or float(rho) not in rho_filter):
            continue
        for row in rows[:samples_per_budget]:
            records = row.get("vision_stats", {}).get("selection_records")
            if not records:
                continue
            for idx, record in enumerate(records):
                if tile_index is not None and idx != tile_index:
                    continue
                if not all_tiles and tile_index is None and idx != 0:
                    continue
                if not record.get("patch_size"):
                    continue
                safe_name = name.replace(":", "-").replace("/", "_")
                sample_id = row.get("sample_id", "unknown")
                safe_sample_id = str(sample_id).replace("/", "__").replace("\\", "__")
                path = output_dir / f"{safe_name}-{safe_sample_id}-tile{idx}.svg"
                title = f"{name} sample={sample_id} tile={idx}"
                path.write_text(_svg(record, title=title), encoding="utf-8")
                items.append({
                    "overlay_id": path.stem,
                    "frame_or_sample_id": sample_id,
                    "rho": rho,
                    "tile_index": idx,
                    "svg_path": str(path),
                    "source_record_path": source_path,
                    "selection_summary": {
                        "num_tokens": len(record.get("patch_size", [])),
                        "patch_sizes_present": sorted({int(x) for x in record.get("patch_size", [])}),
                    },
                    "generated_at_utc": _utc_now_iso(),
                    "source_git_commit": _git_commit(),
                })
                written += 1
    if written == 0:
        raise RuntimeError("No selection_records found; rerun M2 with selection metadata enabled")
    manifest = {
        "schema_version": 1,
        "issue": "21",
        "generated_at_utc": _utc_now_iso(),
        "source_git_commit": _git_commit(),
        "source_comparison": source_path,
        "count": written,
        "overlays": items,
    }
    return {"count": written, "manifest": manifest}


def main() -> int:
    parser = argparse.ArgumentParser()
    # Existing interface (preserved)
    parser.add_argument("--comparison", type=Path, required=False, help="Comparison JSON with records (existing interface)")
    parser.add_argument("--output-dir", type=Path, required=False, help="Output directory for SVG overlays")
    parser.add_argument("--samples-per-budget", type=int, default=1)
    # Additive Issue #21 args
    parser.add_argument("--comparison-json", type=Path, default=None, help="Alias for --comparison")
    parser.add_argument("--selection-records", type=Path, default=None, help="Selection records JSON/dir (if separate from comparison)")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional selected_frames manifest for metadata joining")
    parser.add_argument("--out-dir", type=Path, default=None, help="Alias for --output-dir")
    parser.add_argument("--rhos", type=str, default=None, help="Comma-separated rho filter, e.g. 0.35,0.5,0.65,0.8,1.0")
    parser.add_argument("--tile-index", type=int, default=None)
    parser.add_argument("--all-tiles", action="store_true", default=True)
    parser.add_argument("--overlay-manifest", type=Path, default=None, help="Optional path to write overlay manifest JSON")
    args = parser.parse_args()

    comparison_path = args.comparison or args.comparison_json or args.selection_records
    output_dir = args.output_dir or args.out_dir
    if comparison_path is None or output_dir is None:
        parser.error("--comparison (or --comparison-json/--selection-records) and --output-dir (or --out-dir) are required")

    comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    rhos = None
    if args.rhos:
        rhos = [float(x.strip()) for x in args.rhos.split(",") if x.strip()]

    result = export_with_manifest(
        comparison,
        output_dir,
        samples_per_budget=args.samples_per_budget,
        rhos=rhos,
        tile_index=args.tile_index,
        all_tiles=args.all_tiles,
        source_path=str(comparison_path),
    )
    if args.overlay_manifest:
        args.overlay_manifest.parent.mkdir(parents=True, exist_ok=True)
        args.overlay_manifest.write_text(json.dumps(result["manifest"], indent=2) + "\n", encoding="utf-8")
    print(f"wrote {result['count']} overlays to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
