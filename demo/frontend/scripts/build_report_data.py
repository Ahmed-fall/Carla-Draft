#!/usr/bin/env python3
"""Build lib/data/measured.json and lib/data/selections.json from committed results. No hand-typed M4 numbers.

* measured.json   M4 baselines (mean over seeds), M6 stage profile and M5 headline ratio, from
                  results/experiment_log.csv; each block names its runs.
* selections.json M2's recorded patch selections (real runtime records) for one frame at five budgets, parsed from
                  the overlay SVGs in dist/DriveSPLIT-M2-optimized-v3-results.zip.

    python demo/frontend/scripts/build_report_data.py
"""

from __future__ import annotations

import csv
import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "demo" / "frontend" / "lib" / "data"
ZIP = ROOT / "dist" / "DriveSPLIT-M2-optimized-v3-results.zip"
M6_RUN = "aefd3794eff84fd691876be91e36a90e"
TOKENS = {1.0: 512, 0.7: 359, 0.5: 257, 0.35: 179}
RECT = re.compile(r'<rect x="(\d+)" y="(\d+)" width="(\d+)" height="\d+"[^>]*><title>token')
PX = 20  # one 14 px patch in the exporter's SVG


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def measured(rows: list[dict[str, str]]) -> dict:
    cells: dict[tuple[str, float], list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        if r["member"] == "M4" and r["run_id"].startswith("m4_smoke/"):
            cells[(r["method"], float(r["rho"]))].append(r)
    baselines = []
    for (method, rho), rs in cells.items():
        csi = [json.loads(r["notes"])["csi"] for r in rs]
        baselines.append({
            "method": method, "rho": rho, "tokens": TOKENS[rho], "seeds": len(rs),
            "path_drift_m": round(mean([float(r["ade"]) for r in rs]), 4),
            "path_drift_range": [round(f([float(r["ade"]) for r in rs]), 4) for f in (min, max)],
            "s_per_frame": round(mean([float(r["ms_per_frame"]) for r in rs]) / 1000, 3),
            "csi": round(mean(csi), 3),
        })
    m6 = next(r for r in rows if r["run_id"] == M6_RUN)
    m5 = next(r for r in rows if r["run_id"].startswith("m5_phase1_vanilla"))
    stages = {k: round(float(m6[f"t_{k}_ms"]), 1) for k in ("vit", "prefill", "decode")}
    return {
        "baselines": {"source": "m4_smoke/* in results/experiment_log.csv", "n_frames": 20,
                      "hardware": "24 GB workstation, bf16, wall clock", "rows": baselines},
        "profile": {"source": M6_RUN, "n_frames": 10000, "hardware": "Tesla T4, FP16, GPU time", **stages},
        "audit": {"source": m5["run_id"], "n_frames": 100, "shortcut_ratio_path": round(float(m5["shortcut_ratio"]), 3)},
    }


def selections() -> dict:
    """Each tile is a 16x16 grid of 28 px cells: 1 = four 14 px patches, 2 = one 28 px patch, 4 = part of a 56 px patch."""
    out: dict[str, dict] = {}
    with zipfile.ZipFile(ZIP) as z:
        names = sorted(n for n in z.namelist() if n.endswith(".svg"))
        for name in names:
            m = re.search(r"adaptive-([\d.]+)-(\w+)-tile(\d)\.svg", name)
            assert m, name
            rho, tile = f"{float(m[1]):.2f}", int(m[3])
            rects = [tuple(map(int, r)) for r in RECT.findall(z.read(name).decode())]
            grid = [["?"] * 16 for _ in range(16)]
            for x, y, w in rects:
                size = w // PX
                for r in range(y // PX, y // PX + size):
                    for c in range(x // PX, x // PX + size):
                        grid[r // 2][c // 2] = str(size)
            flat = "".join("".join(r) for r in grid)
            assert "?" not in flat, f"gap in {name}"
            entry = out.setdefault(rho, {"tokens": [0, 0], "tiles": ["", ""]})
            entry["tokens"][tile], entry["tiles"][tile] = len(rects), flat
    return {"source": f"{ZIP.name}: results/m2_comparison/selection_overlays", "sample": m[2], "budgets": out}


def main() -> None:
    with open(ROOT / "results" / "experiment_log.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    OUT.mkdir(parents=True, exist_ok=True)
    for name, data in (("measured", measured(rows)), ("selections", selections())):
        (OUT / f"{name}.json").write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
