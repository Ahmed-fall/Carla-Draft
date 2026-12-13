#!/usr/bin/env python3
"""Prepare Member 1's Bench2Drive Dev10 and Stratified 44-route XML splits."""

from __future__ import annotations

import argparse
from pathlib import Path

from drivesplit.carla.route_splits import (
    create_dev10_split,
    create_stratified44_split,
    generate_synthetic_bench2drive_xml,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Bench2Drive Dev10 and Stratified-44 splits.")
    parser.add_argument(
        "--source-xml",
        type=Path,
        default=None,
        help="Path to Bench2Drive's bench2drive220.xml",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("configs/routes"),
        help="Directory to write dev10.xml, stratified44.xml, and JSON manifests",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic split sampling seed (default: 42)",
    )
    parser.add_argument(
        "--dev10-ids",
        nargs="*",
        default=None,
        help="Optional explicit route IDs for Dev10",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Generate a synthetic 220-route XML fixture first (for CI / offline testing)",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    source_xml = args.source_xml

    if args.synthetic:
        source_xml = args.output_dir / "synthetic_bench2drive220.xml"
        generate_synthetic_bench2drive_xml(source_xml, routes_per_skill=5)
        print(f"[splits] Generated synthetic 220-route fixture at {source_xml}")

    if source_xml is None or not source_xml.exists():
        raise FileNotFoundError(
            f"Source Bench2Drive XML not found: {source_xml}. "
            "Pass --source-xml <path/to/bench2drive220.xml> or use --synthetic for testing."
        )

    dev10_manifest = create_dev10_split(
        source_xml=source_xml,
        output_xml=args.output_dir / "dev10.xml",
        route_ids=args.dev10_ids,
        seed=args.seed,
    )
    strat44_manifest = create_stratified44_split(
        source_xml=source_xml,
        output_xml=args.output_dir / "stratified44.xml",
        seed=args.seed,
    )

    print(
        f"[splits] Dev10: {dev10_manifest['num_routes']} routes "
        f"({dev10_manifest['num_unique_scenarios']} unique skills, "
        f"{len(dev10_manifest['emergency_brake_route_ids'])} emergency-brake) -> {args.output_dir / 'dev10.xml'}"
    )
    print(
        f"[splits] Stratified44: {strat44_manifest['num_routes']} routes "
        f"({strat44_manifest['num_unique_scenarios']} unique skills, "
        f"{len(strat44_manifest['emergency_brake_route_ids'])} emergency-brake) -> {args.output_dir / 'stratified44.xml'}"
    )


if __name__ == "__main__":
    main()
