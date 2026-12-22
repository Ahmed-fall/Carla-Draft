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

from demo.assets.common import (
    git_commit,
    load_json,
    repo_root,
    utc_now_iso,
    write_json_atomic,
)
from demo.assets.schema_adapter import connect, get_adapter


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    root = repo_root()
    p = argparse.ArgumentParser(description="Idempotent demo data import for Issue #21.")
    p.add_argument("--frame-manifest", type=Path, default=root / "demo/data/selected_frames.json")
    p.add_argument("--image-manifest", type=Path, default=root / "demo/data/generated/image_manifest.json")
    p.add_argument("--overlay-manifest", type=Path, default=root / "demo/data/generated/m2_overlay_manifest_40.json")
    p.add_argument("--metrics", type=Path, default=root / "results/experiment_log.csv")
    p.add_argument("--m6-profiling", type=Path, default=root / "docs/m6/phase0_10000_profiling.md")
    p.add_argument("--db", type=Path, default=root / "demo/data/demo.sqlite")
    p.add_argument("--schema-mode", choices=["local", "moamen"], default="local")
    p.add_argument("--static-root", type=Path, default=None, help="Static asset root for resolving image manifest relpaths (e.g. demo/data/generated/static). When provided, *relpath fields are preferred and local file existence is validated.")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--allow-missing-frame-manifest", action="store_true", help="Allow partial import when frame manifest is unavailable (records missing_source).")
    return p.parse_args(argv)


def _load_optional_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return load_json(path)


def _normalize_relpath(value: str) -> Path:
    # Manifest relpaths may use forward slashes; normalize deterministically across OSes.
    return Path(str(value).replace("\\", "/"))


def _resolve_manifest_path(
    *,
    abs_value: Any,
    rel_value: Any,
    static_root: Path | None,
    field: str,
    frame_id: str,
    validate_exists: bool = True,
) -> str | None:
    """Resolve an image manifest path.

    Preference when static_root is explicitly supplied: use relpath joined to static_root.
    Fallback: use absolute/path value from manifest (existing behavior).
    No machine-specific hardcoding; no manifest mutation.
    """
    rel = str(rel_value).strip() if rel_value is not None else ""
    abs_ = str(abs_value).strip() if abs_value is not None else ""

    if static_root is not None and rel:
        candidate = static_root / _normalize_relpath(rel)
        if validate_exists and not candidate.exists():
            raise FileNotFoundError(
                f"Image manifest path missing for frame {frame_id} field {field}: {candidate} (resolved from relpath {rel!r} under static_root {static_root})"
            )
        return str(candidate)

    if abs_:
        candidate = Path(abs_)
        # Preserve existing absolute-path fallback behavior; only enforce existence
        # checks in the explicit static-root/relpath mode.
        if validate_exists and static_root is not None and not candidate.exists():
            raise FileNotFoundError(
                f"Image manifest path missing for frame {frame_id} field {field}: {candidate} (from manifest absolute/path field)"
            )
        return str(candidate)

    return None


def _resolve_manifest_paths(
    *,
    abs_values: Any,
    rel_values: Any,
    static_root: Path | None,
    field: str,
    frame_id: str,
    validate_exists: bool = True,
) -> list[str]:
    rel_list = list(rel_values) if isinstance(rel_values, (list, tuple)) else []
    abs_list = list(abs_values) if isinstance(abs_values, (list, tuple)) else []

    if static_root is not None and rel_list:
        return [
            p for p in (
                _resolve_manifest_path(abs_value=None, rel_value=v, static_root=static_root, field=f"{field}[{i}]", frame_id=frame_id, validate_exists=validate_exists)
                for i, v in enumerate(rel_list)
            ) if p is not None
        ]

    return [
        p for p in (
            _resolve_manifest_path(abs_value=v, rel_value=None, static_root=None, field=f"{field}[{i}]", frame_id=frame_id, validate_exists=validate_exists)
            for i, v in enumerate(abs_list)
        ) if p is not None
    ]


def _resolve_overlay_svg_path(item: dict[str, Any], *, overlay_manifest_path: Path, static_root: Path | None) -> str:
    """Resolve overlay SVG to an existing local path without fabricating records.

    Preference: explicit relative path (svg_relpath) resolved against manifest dir/static-root parent.
    Fallbacks: existing svg_path; or basename lookup in known local generated dirs when svg_path is an
    absolute non-local path (e.g. Kaggle /kaggle/working/...).
    """
    frame_id = str(item.get("frame_or_sample_id") or item.get("overlay_id") or "unknown")
    manifest_dir = overlay_manifest_path.parent
    candidates: list[Path] = []

    rel = str(item.get("svg_relpath") or "").strip()
    if rel:
        rel_norm = _normalize_relpath(rel)
        candidates.append(manifest_dir / rel_norm)
        if static_root is not None:
            candidates.append(static_root / rel_norm)
            candidates.append(static_root.parent / rel_norm)

    raw = str(item.get("svg_path") or "").strip()
    if raw:
        p = Path(raw)
        candidates.append(p)
        # Kaggle/remote absolute path: map by basename into local generated overlay dir.
        if not p.exists():
            name = p.name
            candidates.append(manifest_dir / name)
            candidates.append(manifest_dir / "m2_overlays_40_rho_0.7" / name)
            candidates.append(manifest_dir / "static" / "overlays" / name)
            if static_root is not None:
                candidates.append(static_root.parent / "m2_overlays_40_rho_0.7" / name)
                candidates.append(static_root / "overlays" / name)

    # de-dupe while preserving order
    seen = set()
    uniq: list[Path] = []
    for c in candidates:
        k = str(c)
        if k in seen:
            continue
        seen.add(k)
        uniq.append(c)

    for c in uniq:
        if c.exists():
            return str(c)

    tried = "\n".join(str(c) for c in uniq[:8])
    raise FileNotFoundError(
        f"Overlay SVG missing for frame {frame_id} (overlay_id={item.get('overlay_id')} tile={item.get('tile_index')}): "
        f"raw={raw!r} rel={rel!r}. Tried:\n{tried}"
    )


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
                    except ValueError:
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
            "static_root": str(args.static_root) if args.static_root else None,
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

    # Pre-validate before DB writes (so failures don't partially corrupt DB).
    manifest_frames = frame_manifest.get("frames", [])
    if image_manifest is not None and manifest_frames:
        missing_img = [f["frame_id"] for f in manifest_frames if f["frame_id"] not in image_by_frame]
        if missing_img:
            raise FileNotFoundError(
                f"Image manifest missing {len(missing_img)}/{len(manifest_frames)} selected frame(s). "
                f"First missing: {missing_img[:5]}"
            )
    if overlay_manifest is not None and overlay_items:
        # Ensure each overlay path resolves and exists.
        for item in overlay_items:
            _resolve_overlay_svg_path(item, overlay_manifest_path=args.overlay_manifest, static_root=args.static_root)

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
            "images_joined": sum(1 for f in frame_manifest.get("frames", []) if f["frame_id"] in image_by_frame) if image_manifest is not None else 0,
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
            static_root = args.static_root
            images_joined = 0
            for frame in manifest_frames:
                img = image_by_frame.get(frame["frame_id"], {})
                tile_paths = _resolve_manifest_paths(
                    abs_values=img.get("tile_paths", []),
                    rel_values=img.get("tile_relpaths", []),
                    static_root=static_root,
                    field="tile_paths",
                    frame_id=frame["frame_id"],
                    validate_exists=bool(img),
                ) if img else []
                original_image_path = _resolve_manifest_path(
                    abs_value=img.get("original_path"),
                    rel_value=img.get("original_relpath"),
                    static_root=static_root,
                    field="original_path",
                    frame_id=frame["frame_id"],
                    validate_exists=bool(img),
                ) if img else None
                thumbnail_path = _resolve_manifest_path(
                    abs_value=img.get("thumbnail_path"),
                    rel_value=img.get("thumbnail_relpath"),
                    static_root=static_root,
                    field="thumbnail_path",
                    frame_id=frame["frame_id"],
                    validate_exists=bool(img),
                ) if img else None
                if img and original_image_path and thumbnail_path and len(tile_paths) >= 2:
                    images_joined += 1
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
                    "original_image_path": original_image_path,
                    "thumbnail_path": thumbnail_path,
                    "tile_0_path": tile_paths[0] if len(tile_paths) > 0 else None,
                    "tile_1_path": tile_paths[1] if len(tile_paths) > 1 else None,
                    "source_git_commit": frame_manifest.get("source_git_commit") or source_git,
                    "created_at_utc": frame_manifest.get("generated_at_utc") or utc_now_iso(),
                }
                adapter.upsert_frame(conn, row)

            for item in overlay_items:
                resolved_svg = _resolve_overlay_svg_path(item, overlay_manifest_path=args.overlay_manifest, static_root=args.static_root)
                row = {
                    "overlay_id": item.get("overlay_id"),
                    "frame_or_sample_id": item.get("frame_or_sample_id"),
                    "rho": item.get("rho"),
                    "tile_index": item.get("tile_index"),
                    "svg_path": resolved_svg,
                    "source_record_path": item.get("source_record_path"),
                    "selection_summary_json": json.dumps(item.get("selection_summary", {}), ensure_ascii=False),
                    "source_git_commit": (item.get("source_git_commit") if "source_git_commit" in item else (overlay_manifest.get("source_git_commit") if overlay_manifest and "source_git_commit" in overlay_manifest else source_git)),
                    "created_at_utc": item.get("generated_at_utc") or utc_now_iso(),
                }
                adapter.upsert_overlay(conn, row)

            for row in metric_rows:
                adapter.upsert_metric(conn, row)

            for row in profile_rows:
                adapter.upsert_profile(conn, row)

            report["counts"] = {
                "frames": len(frame_manifest.get("frames", [])),
                "images_joined": images_joined,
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
