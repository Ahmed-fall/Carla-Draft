from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


def repo_root() -> Path:
    # demo/assets/common.py -> repo root
    return Path(__file__).resolve().parents[2]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _git(args: list[str], cwd: Path) -> str:
    try:
        out = subprocess.check_output(["git", *args], cwd=str(cwd), stderr=subprocess.DEVNULL, text=True)
        return out.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def git_commit(cwd: Path | None = None) -> str:
    root = cwd or repo_root()
    return _git(["rev-parse", "HEAD"], root)


def git_dirty(cwd: Path | None = None) -> bool:
    root = cwd or repo_root()
    return bool(_git(["status", "--porcelain"], root))


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _json_default(obj: Any) -> Any:
    if is_dataclass(obj):
        return asdict(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, set):
        return sorted(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json_atomic(path: Path, obj: Any) -> None:
    ensure_dir(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=_json_default)
        f.write("\n")
    tmp.replace(path)


def write_csv_atomic(path: Path, rows: Iterable[dict[str, Any]], fieldnames: list[str]) -> None:
    ensure_dir(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    tmp.replace(path)


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def enrich_phase0_rows(rows: list[dict[str, str]], manifest_csv: Path) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Enrich minimal Phase0 sample rows using a real M6 manifest (read-only join).

    The original Phase0 sample CSV may contain only frame identity/path columns
    (scenario, route, frame, rgb_path, decision_lon/lat). This joins by
    (route basename, frame) against manifest_10000.csv to recover real command/
    speed/hazard/junction/sample_id/source_shard/image_path fields without
    modifying the source CSV and without fabricating values.
    """
    stats: dict[str, Any] = {"manifest_csv": str(manifest_csv), "manifest_rows": 0, "matched_route_frame": 0, "matched_tail": 0, "unmatched": 0}
    if not manifest_csv.exists():
        stats["error"] = "manifest_missing"
        return [dict(r) for r in rows], stats
    manifest_rows = read_csv_rows(manifest_csv)
    stats["manifest_rows"] = len(manifest_rows)
    by_route_frame: dict[tuple[str, str], dict[str, str]] = {}
    by_tail: dict[str, dict[str, str]] = {}
    for mr in manifest_rows:
        route_id = (mr.get("route_id") or "").split("/")[-1]
        frame_id = str(mr.get("frame_id") or "").strip()
        if route_id and frame_id:
            by_route_frame[(route_id, frame_id)] = mr
        ip = str(mr.get("image_path") or "").replace("\\", "/")
        if ".tar.gz/" in ip:
            by_tail[ip.split(".tar.gz/", 1)[1]] = mr
        elif ip:
            by_tail[ip] = mr

    out: list[dict[str, str]] = []
    for r in rows:
        row = dict(r)
        route = str(row.get("route") or "").strip()
        frame = str(row.get("frame") or "").strip()
        try:
            frame_norm = str(int(frame)) if frame != "" else ""
        except (TypeError, ValueError):
            frame_norm = frame
        mr = by_route_frame.get((route, frame_norm))
        match_kind = None
        if mr:
            match_kind = "route_frame"
            stats["matched_route_frame"] += 1
        else:
            tail = str(row.get("rgb_path") or row.get("image_path") or "").replace("\\", "/").strip()
            mr = by_tail.get(tail)
            if mr:
                match_kind = "tail"
                stats["matched_tail"] += 1
        if mr is None:
            stats["unmatched"] += 1
            out.append(row)
            continue
        # Fill only missing/empty fields; never overwrite existing non-empty values.
        mapping = {
            "sample_id": mr.get("sample_id"),
            "command": mr.get("command"),
            "next_command": mr.get("next_command"),
            "speed": mr.get("ego_speed"),
            "ego_speed": mr.get("ego_speed"),
            "hazard": mr.get("hazard_type"),
            "hazard_type": mr.get("hazard_type"),
            "junction": mr.get("junction"),
            "junction_distance": mr.get("junction_distance"),
            "source_shard": mr.get("source_shard"),
            "image_path": mr.get("image_path"),
            "metadata_path": mr.get("metadata_path"),
            "boxes_path": mr.get("boxes_path"),
            "trajectory_path": mr.get("trajectory_path"),
            "dataset_revision": mr.get("dataset_revision"),
            "split": mr.get("split"),
        }
        for k, v in mapping.items():
            if str(row.get(k) or "").strip() == "" and v is not None and str(v).strip() != "":
                row[k] = str(v)
        row["_enrichment_match"] = match_kind
        out.append(row)
    return out, stats


def relative_static_path(path: Path, static_root: Path) -> str:
    """Return a repo-relative/static-root-relative path string for manifests.

    This does NOT invent frontend URL contracts; callers should store this as a
    path field and let the backend/frontend mapping layer resolve serving URLs.
    """
    try:
        return path.resolve().relative_to(static_root.resolve()).as_posix()
    except ValueError:
        try:
            return path.resolve().relative_to(repo_root().resolve()).as_posix()
        except ValueError:
            return path.as_posix()
