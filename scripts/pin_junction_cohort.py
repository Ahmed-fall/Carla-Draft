"""Pin M4's junction cohort and a 20-frame pilot from a measured M6 manifest."""
import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

EDGES = ((0, 5), (5, 10), (10, 15), (15, 20))
COMMANDS = ("1", "2", "3")


def pin(manifest, output):
    with manifest.open(newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        rows = list(reader)
    if len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("Source manifest contains duplicate sample IDs")
    buckets = defaultdict(list)
    for row in rows:
        if row["command"] not in COMMANDS or not row["junction_distance"]:
            continue
        distance = float(row["junction_distance"])
        for index, (low, high) in enumerate(EDGES):
            if low <= distance < high or (index == 3 and distance == high):
                buckets[row["command"], index].append(row)
                break
    rng = random.Random(42)
    strata = [(command, index) for command in COMMANDS for index in range(len(EDGES))]
    for stratum in strata:
        bucket = buckets[stratum]
        bucket.sort(key=lambda row: row["sample_id"])
        rng.shuffle(bucket)

    selection = []
    while len(selection) < 500:
        previous = len(selection)
        for stratum in strata:
            if buckets[stratum]:
                selection.append((stratum, buckets[stratum].pop()))
                if len(selection) == 500:
                    break
        if previous == len(selection):
            raise ValueError("Source has fewer than 500 eligible junction frames")

    output.mkdir(parents=True, exist_ok=True)
    report = dict(seed=42, source=manifest.name,
                  source_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(), cohorts={})
    for count in (20, 500):
        chosen = selection[:count]
        name = f"m6_junction_{count}"
        csv_path = output / f"{name}.csv"
        with csv_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(row for _, row in chosen)
        counts = Counter(key for key, _ in chosen)
        report["cohorts"][str(count)] = dict(
            manifest=csv_path.name, sha256=hashlib.sha256(csv_path.read_bytes()).hexdigest(),
            frames=len(chosen), routes=len({row["route_id"] for _, row in chosen}),
            splits=dict(Counter(row["split"] for _, row in chosen)),
            shards=sorted({row["source_shard"] for _, row in chosen}),
            strata=[dict(command=command, distance_edges_m=EDGES[band], frames=counts[command, band])
                    for command, band in strata],
        )
    (output / "m6_junction_provenance.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pin(args.manifest, args.output)
