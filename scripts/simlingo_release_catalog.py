"""Catalogue every archive in the pinned SimLingo release without downloading images.

Install huggingface_hub, then run:
    python simlingo_release_catalog.py simlingo_release_catalog.json

The catalogue identifies archive URLs, sizes, checksums when published,
official split hints, and matching commentary archives. It is an archive
inventory. Frame-level indexes are built after selective extraction.
"""

import argparse
import json
from pathlib import Path, PurePosixPath
from urllib.parse import quote


REPOSITORY = "RenzKa/simlingo"
REVISION = "796abab62acaddb6183d0d01c9b43a622c5c58c8"


def archive_catalog(entries, revision=REVISION):
    archives = {}
    for entry in entries:
        if not hasattr(entry, "size"):
            continue
        path = PurePosixPath(entry.path)
        if not path.name.endswith((".tar.gz", ".tgz", ".zip", ".tar")):
            continue
        if path.name.startswith("data_"):
            kind = "driving"
        elif path.name.startswith("commentary_"):
            kind = "commentary"
        else:
            kind = "other"
        if "routes_training" in path.name:
            split = "train"
        elif "routes_validation" in path.name:
            split = "validation"
        elif "routes_test" in path.name:
            split = "test"
        else:
            split = None
        lfs = getattr(entry, "lfs", None)
        archives[str(path)] = {
            "path": str(path),
            "kind": kind,
            "split_hint": split,
            "bytes": entry.size,
            "sha256": getattr(lfs, "sha256", None),
            "url": f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{revision}/{quote(str(path))}",
        }

    driving = [row for _, row in sorted(archives.items()) if row["kind"] == "driving"]
    if not driving:
        raise RuntimeError("No driving archives found. Check the repository and revision.")
    for row in driving:
        path = PurePosixPath(row["path"])
        companion = str(path.with_name("commentary_" + path.name.removeprefix("data_")))
        row["commentary_archive"] = companion if companion in archives else None

    return {
        "repository": REPOSITORY,
        "revision": revision,
        "archive_bytes": sum(row["bytes"] for row in archives.values()),
        "driving_archive_count": len(driving),
        "driving_without_matching_commentary": [
            row["path"] for row in driving if row["commentary_archive"] is None
        ],
        "archives": [row for _, row in sorted(archives.items())],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    from huggingface_hub import HfApi

    files = HfApi().list_repo_tree(REPOSITORY, repo_type="dataset", revision=REVISION, recursive=True)
    catalog = archive_catalog(files)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(catalog, handle, indent=2)
        handle.write("\n")
    print(
        f"{len(catalog['archives']):,} archives, "
        f"{catalog['archive_bytes'] / 1e12:.3f} TB of archived payload. Saved {args.output}"
    )


if __name__ == "__main__":
    main()
