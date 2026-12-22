from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in {None, ""}:
    _repo_root = Path(__file__).resolve().parents[2]
    if str(_repo_root) not in sys.path:
        sys.path.insert(0, str(_repo_root))

from demo.assets.common import (
    enrich_phase0_rows,
    git_commit,
    read_csv_rows,
    repo_root,
    utc_now_iso,
    write_csv_atomic,
    write_json_atomic,
)
from demo.assets.selection_rules import (
    DEFAULT_REQUIRED_COMMANDS,
    SelectionConfig,
    select_curated_frames,
    validate_selection,
)
from demo.assets.selection_rules import _as_int as _sel_as_int


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    root = repo_root()
    p = argparse.ArgumentParser(description="Select 40 curated demo frames for Issue #21 (deterministic, seed=42).")
    p.add_argument("--phase0-csv", type=Path, default=root / "data/simlingo_index/phase0_sample_1000.csv")
    p.add_argument("--m6-csv", type=Path, default=root / "data/index/m6/m6_junction_500.csv")
    p.add_argument("--m6-extra-csv", type=Path, default=None, help="Optional extra M6 candidate CSV (e.g. manifest_10000.csv) merged/deduped into M6 pool for command coverage; primary --m6-csv remains the junction source")
    p.add_argument("--out", type=Path, default=root / "demo/data/selected_frames.json")
    p.add_argument("--out-csv", type=Path, default=None, help="Optional CSV copy of the manifest")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--count", type=int, default=40)
    p.add_argument("--min-stopped", type=int, default=3)
    p.add_argument("--max-stopped", type=int, default=4)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--print-report", action="store_true")
    p.add_argument("--manifest-10000-csv", type=Path, default=root / "data/index/m6/manifest_10000.csv", help="Real M6 manifest used to enrich minimal Phase0 sample rows when command/speed fields are absent")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    for label, path in [("--phase0-csv", args.phase0_csv), ("--m6-csv", args.m6_csv)]:
        if not path.exists():
            print(
                f"ERROR: missing required input {label}: {path}\n"
                "Phase 1B real-data selection requires actual Phase0/M6 CSVs. "
                "Phase 1A fixture tests can still run without these inputs.",
                file=sys.stderr,
            )
            return 2

    phase0_rows_raw = read_csv_rows(args.phase0_csv)
    enrichment = None
    # Real Phase0 sample may be minimal (scenario/route/frame/rgb_path only).
    # Enrich from manifest_10000.csv using real row matches; do NOT alter source CSV.
    needs_enrichment = bool(phase0_rows_raw) and not any(str(r.get("command") or "").strip() for r in phase0_rows_raw)
    if needs_enrichment:
        phase0_rows, enrichment = enrich_phase0_rows(phase0_rows_raw, args.manifest_10000_csv)
        print(f"Enriched phase0 rows from manifest: {enrichment}")
    else:
        phase0_rows = phase0_rows_raw
    m6_rows = read_csv_rows(args.m6_csv)
    m6_extra_rows = None
    m6_extra_csv = None
    if args.m6_extra_csv is not None:
        if not args.m6_extra_csv.exists():
            print(
                f"ERROR: missing required input --m6-extra-csv: {args.m6_extra_csv}",
                file=sys.stderr,
            )
            return 2
        m6_extra_rows = read_csv_rows(args.m6_extra_csv)
        m6_extra_csv = str(args.m6_extra_csv)

    # Data-driven command requirements: require commands that exist in the combined pool.
    # Missing commands that do not exist anywhere in available data are reported explicitly.
    available_commands = set()
    for r in phase0_rows + m6_rows + (m6_extra_rows or []):
        c = _sel_as_int(r.get("command") or r.get("command_near") or r.get("cmd"), -1)
        if c >= 0:
            available_commands.add(c)
    required_commands = [c for c in DEFAULT_REQUIRED_COMMANDS if c in available_commands]
    unavailable_commands = [c for c in DEFAULT_REQUIRED_COMMANDS if c not in available_commands]
    cfg = SelectionConfig(seed=args.seed, target_count=args.count, min_stopped=args.min_stopped, max_stopped=args.max_stopped, required_commands=required_commands)

    selected = select_curated_frames(
        phase0_rows,
        m6_rows,
        cfg,
        phase0_csv=str(args.phase0_csv),
        m6_csv=str(args.m6_csv),
        m6_extra_rows=m6_extra_rows,
        m6_extra_csv=m6_extra_csv or "data/index/m6/manifest_10000.csv",
    )
    report = validate_selection(selected, cfg)
    if unavailable_commands:
        report["warnings"].append(f"commands unavailable in combined pool (cannot satisfy without fabrication): {unavailable_commands}")
        report["unavailable_commands"] = unavailable_commands
        report["required_commands_used"] = required_commands
    if enrichment is not None:
        report["phase0_enrichment"] = enrichment
    manifest = {
        "schema_version": 1,
        "issue": "21",
        "generated_at_utc": utc_now_iso(),
        "source_git_commit": git_commit(),
        "seed": args.seed,
        "target_count": args.count,
        "inputs": {
            "phase0_csv": str(args.phase0_csv),
            "m6_csv": str(args.m6_csv),
            "m6_extra_csv": str(args.m6_extra_csv) if args.m6_extra_csv else None,
            "m6_extra_rows": len(m6_extra_rows) if m6_extra_rows else 0,
            "manifest_10000_csv": str(args.manifest_10000_csv) if needs_enrichment else None,
            "phase0_rows": len(phase0_rows),
            "m6_rows": len(m6_rows),
            "phase0_enrichment_applied": bool(needs_enrichment),
        },
        "validation": report,
        "frames": selected,
    }

    if args.print_report or not report["ok"]:
        print(json.dumps(report, indent=2))

    if not report["ok"]:
        print("ERROR: frame selection validation failed; manifest not written.", file=sys.stderr)
        return 1

    if args.dry_run:
        print(f"DRY RUN: would write {len(selected)} frames to {args.out}")
        return 0

    write_json_atomic(args.out, manifest)
    if args.out_csv:
        fieldnames = [
            "frame_id", "source_dataset", "source_csv", "source_row_index", "scenario", "route", "frame",
            "command", "command_name", "speed_mps", "is_stopped", "is_hazard", "is_junction", "is_right_turn",
            "rgb_path", "selection_reason",
        ]
        rows = []
        for fr in selected:
            row = dict(fr)
            row["selection_reason"] = "|".join(fr.get("selection_reason", []))
            rows.append(row)
        write_csv_atomic(args.out_csv, rows, fieldnames)

    print(f"Wrote {len(selected)} frames to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
