"""Read-only SimLingo frame extraction helpers.

Ported/adapted from origin/m1/m6-ownership:drivesplit/causal/data.py and
main drivesplit/causal/data.py + drivesplit/offline_data.py semantics.
Keep streaming, read-only, idempotent behavior. Do not extract full archives.
"""
from __future__ import annotations

import shutil
import tarfile
from collections.abc import Iterable
from pathlib import Path


def normalize_rgb_member_path(rgb_path: str, *, source_shard: str | None = None) -> str:
    """Normalize a phase0 rgb_path or M6 shard-prefixed image_path to an archive member path.

    Accepts:
    - legacy: data/.../rgb/NNNN.jpg
    - M6 shard-prefixed: <source_shard>/data/.../rgb/NNNN.jpg
    """
    p = str(rgb_path).replace("\\", "/").strip()
    if not p:
        raise ValueError("rgb path is empty")
    # Strip explicit source_shard prefix.
    if source_shard:
        shard = str(source_shard).replace("\\", "/").strip("/")
        if p == shard:
            raise ValueError(f"rgb path equals shard name, not a member: {rgb_path!r}")
        if p.startswith(shard + "/"):
            p = p[len(shard) + 1 :]
    parts = p.split("/")
    # Some M6 manifests include shard tar.gz as first component.
    if parts and parts[0] != "data" and parts[0].endswith(".tar.gz"):
        p = "/".join(parts[1:])
        parts = p.split("/")
    if len(parts) < 3 or parts[0] != "data" or parts[-2] != "rgb" or not parts[-1].endswith(".jpg"):
        raise ValueError(f"Expected SimLingo rgb member path 'data/.../rgb/NNNN.jpg', got {rgb_path!r}")
    return "/".join(parts)


def member_paths_for(rgb_path: str, *, source_shard: str | None = None) -> dict[str, str]:
    """Archive member names (rgb, measurements, commentary) for one frame's rgb path."""
    rgb = normalize_rgb_member_path(rgb_path, source_shard=source_shard)
    parts = rgb.split("/")
    stem = parts[-1][: -len(".jpg")]
    route_dir = "/".join(parts[1:-2])
    return {
        "rgb": rgb,
        "measurements": f"data/{route_dir}/measurements/{stem}.json.gz",
        "commentary": f"commentary/{route_dir}/commentary/{stem}.json.gz",
    }


def extract_members(
    rgb_paths: Iterable[str],
    archives_dir: str | Path,
    out_dir: str | Path,
    *,
    source_shards: Iterable[str | None] | None = None,
    include_rgb: bool = True,
    include_measurements: bool = False,
    include_commentary: bool = False,
) -> dict[str, object]:
    """Extract selected members for the given rgb_paths from read-only SimLingo archives.

    Archives are opened in streaming mode; nothing is written next to them.
    Existing output files are kept (idempotent).
    """
    archives = Path(archives_dir).resolve()
    out = Path(out_dir).resolve()
    if out == archives or archives in out.parents:
        raise ValueError(f"Output dir {out} must be outside the read-only archive dir {archives}")

    rgb_list = list(rgb_paths)
    shard_list = list(source_shards) if source_shards is not None else [None] * len(rgb_list)
    if len(shard_list) != len(rgb_list):
        raise ValueError("source_shards length must match rgb_paths length")

    wanted: set[str] = set()
    for rgb_path, shard in zip(rgb_list, shard_list):
        members = member_paths_for(rgb_path, source_shard=shard)
        if include_rgb:
            wanted.add(members["rgb"])
        if include_measurements:
            wanted.add(members["measurements"])
        if include_commentary:
            wanted.add(members["commentary"])

    todo = {m for m in wanted if not (out / m).is_file()}
    skipped = len(wanted) - len(todo)
    extracted = 0

    for archive in sorted(archives.glob("*.tar.gz")):
        if not todo:
            break
        if not archive.name.startswith(("data_", "commentary_")):
            continue
        with tarfile.open(archive, mode="r|gz") as tar:
            for info in tar:
                name = info.name[2:] if info.name.startswith("./") else info.name
                if name not in todo or not info.isfile():
                    continue
                target = out / name
                target.parent.mkdir(parents=True, exist_ok=True)
                src = tar.extractfile(info)
                if src is None:
                    continue
                with src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                todo.discard(name)
                extracted += 1
                if not todo:
                    break

    return {
        "wanted": len(wanted),
        "extracted": extracted,
        "skipped_existing": skipped,
        "missing": sorted(todo),
    }
