#!/usr/bin/env python3
"""Import real Issue #21 assets into the demo backend schema (replay-first).

Builds a backend-compatible demo.db and static layout from the existing generated
40-frame assets/manifests. No model inference, no fake seed data.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from sqlmodel import Session, SQLModel  # noqa: E402

from app.db import init_db, make_engine, refresh_availability  # noqa: E402
from app.models import Frame, Metric, Overlay, Profile, Run, frame_slug, norm_rho, static_urls  # noqa: E402


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _parse_profile_md(path: Path) -> dict | None:
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8", errors="ignore")
    # Parse known M6 Phase 0 table row (vanilla-simlingo aefd3794):
    # | run | gpu | frames | vision | gpu_total | vision_share | p50 | p95 | wall_fps |
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("| vanilla-simlingo") and "aefd3794" in line:
            parts = [p.strip() for p in line.strip("|").split("|")]
            # [run, gpu, frames, vision, gpu_total, vision_share, p50, p95, wall_fps]
            if len(parts) >= 5:
                try:
                    vit = float(parts[3])
                    total = float(parts[4])
                    # decode/prefill/action breakdown not in this table; keep unknown (None).
                    return {
                        "vit_ms": vit,
                        "prefill_ms": None,
                        "decode_ms": None,
                        "action_ms": None,
                        "total_ms": total,
                        "source_note": (
                            "M6 phase0_10000_profiling.md table "
                            "(prefill/decode/action not split in source doc)"
                        ),
                    }
                except Exception:
                    return None
    return None


def _metrics_from_experiment_log(path: Path, source_git: str) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for i, row in enumerate(csv.DictReader(f)):
            run_id = (row.get("run_id") or f"row_{i}").strip()
            rows.append({"run_id": run_id, "row": row})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame-manifest", type=Path, default=REPO / "demo/data/selected_frames.json")
    ap.add_argument("--image-manifest", type=Path, default=REPO / "demo/data/generated/image_manifest.json")
    ap.add_argument("--overlay-manifest", type=Path, default=REPO / "demo/data/generated/m2_overlay_manifest_40.json")
    ap.add_argument("--metrics", type=Path, default=REPO / "results/experiment_log.csv")
    ap.add_argument("--m6-profiling", type=Path, default=REPO / "docs/m6/phase0_10000_profiling.md")
    ap.add_argument("--db", type=Path, default=REPO / "demo/data/demo.db")
    ap.add_argument("--static-dir", type=Path, default=REPO / "demo/data/static")
    ap.add_argument("--source-static-root", type=Path, default=REPO / "demo/data/generated/static")
    ap.add_argument("--source-overlay-dir", type=Path, default=REPO / "demo/data/generated/m2_overlays_40_rho_0.7")
    args = ap.parse_args()

    sel = _read_json(args.frame_manifest)
    img = _read_json(args.image_manifest)
    ovl = _read_json(args.overlay_manifest)
    img_by = {r["frame_id"]: r for r in img.get("images", [])}
    ovl_by = {}
    for o in ovl.get("overlays", []):
        ovl_by.setdefault(o["frame_or_sample_id"], []).append(o)

    if args.db.exists():
        args.db.unlink()
    for suf in ("-wal", "-shm"):
        p = Path(str(args.db) + suf)
        if p.exists():
            p.unlink()

    engine = make_engine(args.db)
    SQLModel.metadata.create_all(engine)
    init_db(engine)

    frames = sel.get("frames", [])
    source_commit = sel.get("source_git_commit") or (ovl.get("source_git_commit") or "")
    run_id = "issue21_assets"
    with Session(engine) as s:
        s.add(
            Run(
                run_id=run_id,
                git_commit=source_commit,
                source="import_issue21_assets",
                params={
                    "frame_manifest": str(args.frame_manifest),
                    "image_manifest": str(args.image_manifest),
                    "overlay_manifest": str(args.overlay_manifest),
                    "metrics": str(args.metrics),
                    "m6_profiling": str(args.m6_profiling),
                    "note": (
                        "Real Issue #21 assets. Predictions/interventions not fabricated; "
                        "per-method grid metrics may be pending."
                    ),
                },
            )
        )
        s.commit()

        for f in frames:
            fid = frame_slug(f["frame_id"])
            ir = img_by.get(f["frame_id"])
            if not ir:
                raise FileNotFoundError(f"Missing image manifest record for {f['frame_id']}")
            # copy assets into backend static layout
            orig_src = args.source_static_root / ir["original_relpath"]
            thumb_src = args.source_static_root / ir["thumbnail_relpath"]
            tile0_src = args.source_static_root / ir["tile_relpaths"][0]
            tile1_src = args.source_static_root / ir["tile_relpaths"][1]
            for src in (orig_src, thumb_src, tile0_src, tile1_src):
                if not src.exists():
                    raise FileNotFoundError(f"Missing source asset: {src}")
            dst_base = args.static_dir / "frames" / fid
            _copy(orig_src, dst_base / "camera.jpg")
            _copy(tile0_src, dst_base / "tile0.png")
            _copy(tile1_src, dst_base / "tile1.png")
            _copy(thumb_src, dst_base / "thumb.jpg")
            urls = static_urls(fid)
            # map command/label/speed to backend fields; keep real values only
            cmd = int(f.get("command") or 0)
            speed = float(f.get("speed_mps") or 0.0)
            target_points = []
            # use route_points/target_points if present in manifest; else empty (explicit)
            for k in ("target_points", "targets"):
                if isinstance(f.get(k), list):
                    target_points = f[k]
                    break
            route_points = f.get("route_points") if isinstance(f.get("route_points"), list) else []
            row = Frame(
                id=fid,
                frame_key=f["frame_id"],
                scenario=str(f.get("scenario") or ""),
                route=str(f.get("route") or ""),
                frame=int(f.get("frame") or 0),
                image_url=urls["image_url"],
                tile0_url=urls["tile0_url"],
                tile1_url=urls["tile1_url"],
                thumb_url=urls["thumb_url"],
                speed=speed,
                command=cmd,
                next_command=f.get("next_command"),
                target_points=target_points,
                route_points=route_points,
                gt_commentary=str(f.get("commentary") or f.get("commentary_text") or ""),
                label=str(f.get("decision_lon") or f.get("label") or ""),
                run_id=run_id,
            )
            s.merge(row)

            # overlays
            for o in ovl_by.get(f["frame_id"], []):
                name = Path(str(o.get("svg_path", ""))).name
                src = args.source_overlay_dir / name
                if not src.exists():
                    raise FileNotFoundError(f"Missing overlay svg: {src}")
                dst = args.static_dir / "overlays" / name
                _copy(src, dst)
                s.add(Overlay(
                    frame_id=fid,
                    rho=norm_rho(float(o.get("rho", 0.7))),
                    tile=int(o.get("tile_index", 0)),
                    svg_url=f"/static/overlays/{name}",
                    source_run=run_id,
                ))

        # metrics: no fabricated per-method ADE/FDE grid available for these 40 frames.
        # Keep explicit pending rows for key methods/rhos so UI can show pending state.
        method_rhos = [
            ("vanilla", [1.0]),
            ("random_split", [0.7, 0.5, 0.35]),
            ("apt", [0.7, 0.5, 0.35]),
            ("lofi", [0.7, 0.5, 0.35]),
            ("tome", [0.7, 0.5, 0.35]),
            ("drivesplit", [0.7, 0.5, 0.35]),
        ]
        for method, rhos in method_rhos:
            for rho in rhos:
                s.merge(
                    Metric(
                        method=method,
                        rho=norm_rho(rho),
                        status="pending",
                        n_frames=len(frames),
                        source_run=run_id,
                        flagged=False,
                    )
                )

        prof = _parse_profile_md(args.m6_profiling)
        if prof:
            s.add(Profile(vit_ms=prof["vit_ms"], prefill_ms=prof["prefill_ms"], decode_ms=prof["decode_ms"],
                          action_ms=prof["action_ms"], total_ms=prof["total_ms"], source_run=run_id))
        s.commit()

    refresh_availability(engine)
    # report
    import sqlite3
    con = sqlite3.connect(str(args.db))
    table_names = [
        "frames",
        "overlays",
        "metrics",
        "profile",
        "predictions",
        "interventions",
        "methods",
        "runs",
    ]
    tables = {
        t: con.execute(f"select count(*) from {t}").fetchone()[0]
        for t in table_names
    }
    con.close()
    print(
        json.dumps(
            {"db": str(args.db), "static_dir": str(args.static_dir), "tables": tables},
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
