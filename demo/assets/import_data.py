from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    _repo_root = Path(__file__).resolve().parents[2]
    if str(_repo_root) not in sys.path:
        sys.path.insert(0, str(_repo_root))

from demo.assets.common import ensure_dir, git_commit, load_json, repo_root, utc_now_iso, write_json_atomic
from demo.assets.schema_adapter import connect, get_adapter


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    root = repo_root()
    p = argparse.ArgumentParser(description="Idempotent demo data import for Issue #21.")
    p.add_argument("--frame-manifest", type=Path, default=root / "demo/data/selected_frames.json")
    p.add_argument("--image-manifest", type=Path, default=root / "demo/data/image_manifest.json")
    p.add_argument("--overlay-manifest", type=Path, default=root / "demo/data/overlay_manifest.json")
    p.add_argument("--metrics", type=Path, default=root / "results/experiment_log.csv")
    p.add_argument("--m6-profiling", type=Path, default=root / "docs/m6/phase0_10000_profiling.md")
    p.add_argument("--db", type=Path, default=root / "demo/data/demo.sqlite")
    p.add_argument("--schema-mode", choices=["local", "moamen"], default="local")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--allow-missing-frame-manifest", action="store_true", help="Allow partial import when frame manifest is unavailable (records missing_source).")
    return p.parse_args(argv)


def _load_optional_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return load_json(path)


def _metric_rows_from_csv(path: Path, source_git_commit: str) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            run_id = (row.get("run_id") or f"row_{i}").strip()
            # store each numeric-ish field as metric; empty -> pending
            for key, value in row.items():
                if key in {"run_id", "timestamp_utc", "git_commit", "git_dirty", "notes"}:
                    continue
                metric_key = f"experiment_log:{run_id}:{key}"
                val_str = (value or "").strip()
                status = "ok"
                num: float | None
                if val_str == "":
                    num = None
                    status = "pending"
                else:
                    try:
                        num = float(val_str)
                    except Exception:
                        # keep as pending-ish? no, not numeric; store null but mark ok with note
                        num = None
                        status = "pending"
                rows.append({
                    "metric_key": metric_key,
                    "scope": "experiment_log",
                    "frame_or_sample_id": None,
                    "run_id": run_id,
                    "metric_name": key,
                    "metric_value": num,
                    "metric_status": status,
                    "source_file": str(path),
                    "source_git_commit": row.get("git_commit") or source_git_commit,
                    "notes": row.get("notes") or (f"non-numeric:{val_str}" if val_str and num is None else None),
                    "created_at_utc": utc_now_iso(),
                })
    return rows


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    source_git = git_commit()

    frame_manifest = _load_optional_json(args.frame_manifest)
    if frame_manifest is None:
        if not args.allow_missing_frame_manifest:
            print(f"ERROR: required frame manifest missing: {args.frame_manifest}", file=sys.stderr)
            return 2
        frame_manifest = {"schema_version": 1, "issue": "21", "frames": [], "source_git_commit": source_git}

    image_manifest = _load_optional_json(args.image_manifest)
    overlay_manifest = _load_optional_json(args.overlay_manifest)

    adapter = get_adapter(args.schema_mode, repo_root())
    report: dict[str, Any] = {
        "schema_version": 1,
        "issue": "21",
        "generated_at_utc": utc_now_iso(),
        "source_git_commit": source_git,
        "db": str(args.db),
        "schema_mode": args.schema_mode,
        "dry_run": args.dry_run,
        "inputs": {
            "frame_manifest": str(args.frame_manifest) if args.frame_manifest.exists() else None,
            "image_manifest": str(args.image_manifest) if args.image_manifest.exists() else None,
            "overlay_manifest": str(args.overlay_manifest) if args.overlay_manifest.exists() else None,
            "metrics": str(args.metrics) if args.metrics.exists() else None,
            "m6_profiling": str(args.m6_profiling) if args.m6_profiling.exists() else None,
        },
        "counts": {},
        "warnings": [],
    }
    if not args.frame_manifest.exists():
        report["warnings"].append("frame manifest missing; imported available overlays/metrics/profiles only (no fabricated frames)")

    image_by_frame = {}
    if image_manifest:
        for rec in image_manifest.get("images", []):
            image_by_frame[rec["frame_id"]] = rec
    else:
        report["warnings"].append("image manifest missing; frame image paths imported as null")

    overlay_items = overlay_manifest.get("overlays", []) if overlay_manifest else []
    if overlay_manifest is None:
        report["warnings"].append("overlay manifest missing; no overlays imported (real overlay generation may be blocked)")

    metric_rows: list[dict[str, Any]] = []
    if args.metrics.exists():
        metric_rows = _metric_rows_from_csv(args.metrics, source_git)
        if not metric_rows:
            report["warnings"].append("metrics file exists but no metric rows found; marking metrics as pending")
            metric_rows.append({
                "metric_key": f"experiment_log:{args.metrics.name}:no_rows",
                "scope": "experiment_log",
                "frame_or_sample_id": None,
                "run_id": None,
                "metric_name": "experiment_log_rows",
                "metric_value": None,
                "metric_status": "pending",
                "source_file": str(args.metrics),
                "source_git_commit": source_git,
                "notes": "metrics source present but contains no rows",
                "created_at_utc": utc_now_iso(),
            })
    else:
        report["warnings"].append("metrics source missing; recorded as missing_source/pending")
        metric_rows.append({
            "metric_key": "metrics:missing_source",
            "scope": "experiment_log",
            "frame_or_sample_id": None,
            "run_id": None,
            "metric_name": "metrics_source",
            "metric_value": None,
            "metric_status": "missing_source",
            "source_file": str(args.metrics),
            "source_git_commit": source_git,
            "notes": "metrics source file missing; do not fabricate",
            "created_at_utc": utc_now_iso(),
        })

    profile_rows: list[dict[str, Any]] = []
    if args.m6_profiling.exists():
        profile_rows.append({
            "profile_id": "m6_phase0_10000_profiling",
            "profile_name": "m6_phase0_10000_profiling",
            "source_file": str(args.m6_profiling),
            "payload_json": json.dumps({"path": str(args.m6_profiling), "status": "present", "note": "raw file present; parse/summary can be extended"}, ensure_ascii=False),
            "source_git_commit": source_git,
            "created_at_utc": utc_now_iso(),
        })
    else:
        report["warnings"].append("m6 profiling source missing; recorded as missing_source")
        profile_rows.append({
            "profile_id": "m6_phase0_10000_profiling",
            "profile_name": "m6_phase0_10000_profiling",
            "source_file": str(args.m6_profiling),
            "payload_json": json.dumps({"path": str(args.m6_profiling), "status": "missing_source"}, ensure_ascii=False),
            "source_git_commit": source_git,
            "created_at_utc": utc_now_iso(),
        })

    if args.dry_run:
        report["counts"] = {
            "frames": len(frame_manifest.get("frames", [])),
            "images_joined": len(image_by_frame),
            "overlays": len(overlay_items),
            "metrics": len(metric_rows),
            "profiles": len(profile_rows),
        }
        print(json.dumps(report, indent=2))
        return 0

    conn = connect(args.db)
    try:
        adapter.init_schema(conn)
        with conn:
            manifest_frames = frame_manifest.get("frames", [])
            manifest_frame_ids = {f["frame_id"] for f in manifest_frames}
            if args.frame_manifest.exists() and manifest_frames:
                # Manifest is authoritative for the curated frame set: prune stale rows
                # from previous selections so DB reflects current manifest.
                existing = {r[0] for r in conn.execute("SELECT frame_id FROM frames").fetchall()}
                stale = sorted(existing - manifest_frame_ids)
                for fid in stale:
                    conn.execute("DELETE FROM frames WHERE frame_id = ?", (fid,))
                report["counts_pruned"] = {"frames": len(stale)}
            for frame in manifest_frames:
                img = image_by_frame.get(frame["frame_id"], {})
                tile_paths = img.get("tile_paths", [])
                row = {
                    "frame_id": frame["frame_id"],
                    "source_dataset": frame.get("source_dataset"),
                    "source_csv": frame.get("source_csv"),
                    "source_row_index": frame.get("source_row_index"),
                    "scenario": frame.get("scenario"),
                    "route": frame.get("route"),
                    "frame_index": frame.get("frame"),
                    "command": frame.get("command"),
                    "command_name": frame.get("command_name"),
                    "speed_mps": frame.get("speed_mps"),
                    "is_stopped": 1 if frame.get("is_stopped") else 0,
                    "hazard_tags_json": json.dumps(frame.get("hazard_tags", []), ensure_ascii=False),
                    "decision_lon": frame.get("decision_lon"),
                    "decision_lat": frame.get("decision_lat"),
                    "rgb_member_path": frame.get("rgb_path"),
                    "original_image_path": img.get("original_path"),
                    "thumbnail_path": img.get("thumbnail_path"),
                    "tile_0_path": tile_paths[0] if len(tile_paths) > 0 else None,
                    "tile_1_path": tile_paths[1] if len(tile_paths) > 1 else None,
                    "source_git_commit": frame_manifest.get("source_git_commit") or source_git,
                    "created_at_utc": frame_manifest.get("generated_at_utc") or utc_now_iso(),
                }
                adapter.upsert_frame(conn, row)

            for item in overlay_items:
                row = {
                    "overlay_id": item.get("overlay_id"),
                    "frame_or_sample_id": item.get("frame_or_sample_id"),
                    "rho": item.get("rho"),
                    "tile_index": item.get("tile_index"),
                    "svg_path": item.get("svg_path"),
                    "source_record_path": item.get("source_record_path"),
                    "selection_summary_json": json.dumps(item.get("selection_summary", {}), ensure_ascii=False),
                    "source_git_commit": item.get("source_git_commit") or source_git,
                    "created_at_utc": item.get("generated_at_utc") or utc_now_iso(),
                }
                adapter.upsert_overlay(conn, row)

            for row in metric_rows:
                adapter.upsert_metric(conn, row)

            for row in profile_rows:
                adapter.upsert_profile(conn, row)

            report["counts"] = {
                "frames": len(frame_manifest.get("frames", [])),
                "images_joined": len(image_by_frame),
                "overlays": len(overlay_items),
                "metrics": len(metric_rows),
                "profiles": len(profile_rows),
            }
            adapter.record_import(conn, {
                "import_type": "demo_import",
                "source_file": str(args.frame_manifest),
                "source_git_commit": source_git,
                "imported_at_utc": utc_now_iso(),
                "status": "ok",
                "details_json": json.dumps(report["counts"], ensure_ascii=False),
            })
    finally:
        conn.close()

    out_report = repo_root() / "demo/data/import_report.json"
    write_json_atomic(out_report, report)
    print(f"Imported demo data into {args.db}")
    print(f"Wrote import report: {out_report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
