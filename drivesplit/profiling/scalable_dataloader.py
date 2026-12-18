"""Disk-backed index for the DriveSPLIT team's existing SimLingo DataLoader.

Save this file as drivesplit/profiling/scalable_dataloader.py in the team repo.

Build from existing per-shard M6 manifest CSVs (one extracted data root):
    python -m drivesplit.profiling.scalable_dataloader build /fastssd/simlingo/train.sqlite \
        /fastssd/indices/shard-*.csv --split train

The sibling <manifest_stem>_trajectories.jsonl files are optional. Building an
index does not read or copy images. Preserve the original split or supply
non-overlapping route cohorts for training and evaluation.

Load in Python:
    from drivesplit.profiling.scalable_dataloader import build_scalable_dataloader
    loader = build_scalable_dataloader(cfg, index_path="/fastssd/simlingo/train.sqlite",
                                      data_dir="/fastssd/simlingo/extracted")

Images, measurements and optional labels are read on demand. The original
SimLingo preprocessing, file layout and returned sample dictionary are reused.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sqlite3
import tempfile
from pathlib import Path

from drivesplit.profiling.dataloader import SimLingoOfflineDataset


REQUIRED_FIELDS = {"sample_id", "route_id", "frame_id", "image_path", "metadata_path", "source_shard", "split"}


def build_index(manifests, destination, *, split=None):
    """Build a new index. Publish it only after all rows pass validation."""
    manifests = tuple(Path(path) for path in manifests)
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f"Choose a new index filename: {destination}")
    if not manifests:
        raise ValueError("At least one manifest is required.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as workspace:
        staged = Path(workspace) / "index.sqlite"
        conn = sqlite3.connect(staged)
        try:
            conn.executescript("""
                CREATE TABLE frames (
                    position INTEGER PRIMARY KEY,
                    sample_id TEXT UNIQUE NOT NULL,
                    payload TEXT NOT NULL,
                    waypoints TEXT
                );
            """)
            with conn:
                for manifest in manifests:
                    conn.executemany(
                        "INSERT INTO frames (sample_id, payload) VALUES (?, ?)",
                        _frame_rows(manifest, split),
                    )
                    labels = manifest.with_name(manifest.stem + "_trajectories.jsonl")
                    if labels.is_file():
                        with labels.open(encoding="utf-8") as handle:
                            conn.executemany(
                                "UPDATE frames SET waypoints = ? WHERE sample_id = ?",
                                _label_rows(handle),
                            )
                count = conn.execute("SELECT COUNT(*) FROM frames").fetchone()[0]
                if not count:
                    raise ValueError("No frames matched the requested split.")
        finally:
            conn.close()
        # Atomic publication without overwriting an index built by another run.
        os.link(staged, destination)
    return count


def _frame_rows(manifest, split):
    with manifest.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED_FIELDS.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{manifest}: missing columns {sorted(missing)}")
        for row in reader:
            if split is not None and row["split"] != split:
                continue
            if any(not row[field] for field in REQUIRED_FIELDS):
                raise ValueError(f"{manifest}:{reader.line_num}: missing required frame value.")
            yield row["sample_id"], json.dumps(row, separators=(",", ":"))


def _label_rows(handle):
    for line in handle:
        row = json.loads(line)
        yield json.dumps(row["speed_waypoints_xy_m"], separators=(",", ":")), row["sample_id"]


class _FrameIndex:
    """Read-only SQLite lookup. Every DataLoader worker opens its own connection."""

    def __init__(self, path):
        self.path = Path(path).resolve(strict=True)
        self._connection = None
        self._pid = None
        connection = self._connect()
        try:
            self.size = connection.execute("SELECT COUNT(*) FROM frames").fetchone()[0]
        finally:
            connection.close()
        if not self.size:
            raise ValueError(f"Empty frame index: {self.path}")

    def _connect(self):
        return sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)

    def _db(self):
        pid = os.getpid()
        if self._pid != pid:
            if self._connection is not None:
                self._connection.close()
            self._connection = self._connect()
            self._pid = pid
        return self._connection

    def __getstate__(self):
        return dict(self.__dict__, _connection=None, _pid=None)

    def __len__(self):
        return self.size

    def __getitem__(self, position):
        if position < 0:
            position += self.size
        if not 0 <= position < self.size:
            raise IndexError(position)
        row = self._db().execute(
            "SELECT payload FROM frames WHERE position = ?", (int(position) + 1,)
        ).fetchone()
        return json.loads(row[0])

    def get(self, sample_id, default=None):
        row = self._db().execute(
            "SELECT waypoints FROM frames WHERE sample_id = ?", (sample_id,)
        ).fetchone()
        return default if row is None or row[0] is None else json.loads(row[0])


class ScalableSimLingoDataset(SimLingoOfflineDataset):
    """Use the team's existing per-frame implementation with an on-disk index."""

    def __init__(self, data_dir, index_path):
        self.data_dir = Path(data_dir)
        self.records = _FrameIndex(index_path)
        self.speed_waypoints = self.records


def build_scalable_dataloader(cfg, *, index_path, data_dir, shuffle=False):
    """Return a PyTorch loader using the team's batch size, workers and seed."""
    import torch

    profiling = cfg.get("profiling", {})
    seed = int(cfg.get("experiment", {}).get("default_seed", 42))
    dataset = ScalableSimLingoDataset(data_dir, index_path)
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=int(profiling.get("batch_size", 8)),
        shuffle=shuffle,
        num_workers=int(profiling.get("num_workers", 4)),
        pin_memory=bool(profiling.get("pin_memory", True)),
        generator=torch.Generator().manual_seed(seed),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    build = subcommands.add_parser("build", help="Build a SQLite index from M6 manifest CSVs.")
    build.add_argument("destination", type=Path)
    build.add_argument("manifests", type=Path, nargs="+")
    build.add_argument("--split")
    args = parser.parse_args()
    count = build_index(args.manifests, args.destination, split=args.split)
    print(f"Indexed {count:,} frames in {args.destination}")


if __name__ == "__main__":
    main()
