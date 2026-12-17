#!/usr/bin/env python3
"""Rebuild legacy longitudinal labels with M5's leading-verb rule."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drivesplit.causal.labels import load_lexicon, longitudinal_label  # noqa: E402


def relabel(source, output, lexicon):
    """Write a new index with original labels and count old-to-new transitions."""
    original = "decision_lon_original"
    with source.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        if original in fields or not {"commentary", "decision_lon"}.issubset(fields):
            raise ValueError("Expected the original legacy index with commentary and decision_lon")
        rows = list(reader)
    if not rows:
        raise ValueError("Legacy frame index has no rows")
    changes = Counter()
    for row in rows:
        old = row["decision_lon"]
        new = longitudinal_label(row["commentary"], lexicon)
        row[original], row["decision_lon"] = old, new
        changes[old, new] += 1
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*fields, original])
        writer.writeheader()
        writer.writerows(rows)
    return {
        "frames": len(rows),
        "changed": sum(count for (old, new), count in changes.items() if old != new),
        "transitions": [{"from": old, "to": new, "frames": count}
                        for (old, new), count in sorted(changes.items())],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lexicon", type=Path)
    args = parser.parse_args()
    print(json.dumps(relabel(args.source, args.output, load_lexicon(args.lexicon)), indent=2))


if __name__ == "__main__":
    main()
