"""Path and row adapters for the pinned M6 SimLingo manifests."""

from pathlib import Path


def archive_member(row, key):
    """Return the original archive member from an M6 shard-prefixed path."""
    path = Path(row[key].replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"Invalid M6 path in {key}: {path}")
    if path.parts[0] == row["source_shard"]:
        path = Path(*path.parts[1:])
    if not path.parts or path.parts[0] != "data":
        raise ValueError(f"Expected a SimLingo archive member in {key}: {path}")
    return path.as_posix()


def frame_path(root, row, key):
    """Resolve from either M6's per-shard tree or the selective extractor tree."""
    relative = archive_member(row, key)
    shard = row["source_shard"]
    if Path(shard).name != shard or not shard or "\\" in shard or shard in (".", ".."):
        raise ValueError(f"Invalid M6 source_shard: {shard}")
    root = Path(root)
    packed = root / shard / relative
    return packed if packed.is_file() else root / relative
