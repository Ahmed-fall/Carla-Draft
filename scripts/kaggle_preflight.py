#!/usr/bin/env python3
"""Materialize and validate the portable Kaggle package before dependencies."""
from __future__ import annotations

import argparse
import hashlib
import re
import shutil
from pathlib import Path

REQUIRED = (
    "scripts/prepare_simlingo_external.py",
    "scripts/kaggle_drivesplit_adaptive_validation.py",
    "scripts/run_kaggle_real_adaptive.py",
    "drivesplit/integration/simlingo_external_patch.py",
    "drivesplit/integration/simlingo_hooks.py",
    "drivesplit/integration/simlingo_runtime.py",
    "data/index/m6/manifest_5_validation.csv",
    "configs/experimental/m2_m3_adaptive.yaml",
    "requirements-kaggle.txt",
)

# Kaggle supplies these binary wheels. Installing a second copy into the
# isolated overlay can shadow a working CUDA stack even with --no-deps.
KAGGLE_BINARY_PACKAGES = frozenset({
    "torch", "torchvision", "torchaudio", "numpy", "opencv-python",
    "opencv-python-headless", "pillow", "triton",
})


def check_runtime_overlay(requirements: Path) -> None:
    forbidden = []
    for raw in requirements.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        package = re.split(r"[<>=!~;\[\s]", line, maxsplit=1)[0].lower().replace("_", "-").replace(".", "-")
        if package in KAGGLE_BINARY_PACKAGES or package.startswith("nvidia-"):
            forbidden.append(line)
    if forbidden:
        raise SystemExit(
            "Kaggle runtime overlay must preserve its binary Torch/CUDA stack; "
            "remove these package pins before installation: " + ", ".join(forbidden)
        )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_root(source: Path) -> Path:
    candidates = [source] + [p for p in source.rglob("*") if p.is_dir()]
    for candidate in candidates:
        if (candidate / "scripts" / "prepare_simlingo_external.py").is_file():
            return candidate
    for archive in sorted(source.rglob("*.zip")):
        print(f"archive: {archive} sha256={sha256(archive)}")
    raise SystemExit(f"No package root found under {source}; expected scripts/prepare_simlingo_external.py")


def materialize(source: Path, work_root: Path) -> Path:
    source = source.resolve()
    work_root.mkdir(parents=True, exist_ok=True)
    if source.is_file():
        shutil.unpack_archive(str(source), str(work_root))
    else:
        archives = sorted(source.glob("*.zip")) + sorted(source.glob("*.tar")) + sorted(source.glob("*.tar.gz"))
        if archives and not (source / "scripts").is_dir():
            for archive in archives:
                print(f"archive: {archive} sha256={sha256(archive)}")
                shutil.unpack_archive(str(archive), str(work_root))
        else:
            root = resolve_root(source)
            if root != work_root:
                shutil.copytree(root, work_root, dirs_exist_ok=True)
    return resolve_root(work_root)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--work-root", type=Path, required=True)
    args = ap.parse_args()
    source = args.source.resolve()
    print(f"mounted_source: {source}")
    if source.is_dir():
        files = sorted(p.relative_to(source).as_posix() for p in source.rglob("*") if p.is_file())
        print("mounted_files:")
        for name in files[:200]:
            print(f"  {name}")
        if len(files) > 200:
            print(f"  ... ({len(files) - 200} more)")
    root = materialize(source, args.work_root.resolve())
    print(f"resolved_root: {root}")
    extracted = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
    print("extracted_files:")
    for name in extracted[:200]:
        print(f"  {name}")
    missing = [name for name in REQUIRED if not (root / name).is_file()]
    print("required_paths:")
    for name in REQUIRED:
        print(f"  {'OK' if name not in missing else 'MISSING'} {root / name}")
    if missing:
        raise SystemExit("Preflight failed; missing required files: " + ", ".join(missing))
    check_runtime_overlay(root / "requirements-kaggle.txt")
    print("runtime_overlay: binary Torch/CUDA packages preserved")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
