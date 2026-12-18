"""Create a deterministic command-4 follow-road cohort from an M6 manifest."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path


def pin(source: Path, output: Path, count: int, seed: int) -> None:
    with source.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        rows = list(reader)
    eligible = [row for row in rows if row.get("command") == "4"]
    if count < 1 or count > len(eligible):
        raise ValueError(f"count must be in [1, {len(eligible)}]")
    if len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("source manifest contains duplicate sample IDs")
    eligible.sort(key=lambda row: row["sample_id"])
    chosen = random.Random(seed).sample(eligible, count)
    chosen.sort(key=lambda row: row["sample_id"])

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(chosen)

    report = {
        "source_manifest": source.name,
        "source_manifest_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "seed": seed,
        "procedure": "sort command-4 rows by sample_id, sample Random(seed), sort selection by sample_id",
        "frames": len(chosen),
        "routes": len({row["route_id"] for row in chosen}),
        "command_distribution": dict(Counter(row["command"] for row in chosen)),
        "sample_ids": [row["sample_id"] for row in chosen],
        "output": output.name,
        "output_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    }
    output.with_name(output.stem + "_provenance.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    pin(args.source, args.output, args.count, args.seed)


if __name__ == "__main__":
    main()
