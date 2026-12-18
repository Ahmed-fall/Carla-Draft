#!/usr/bin/env python3
"""Build the Kaggle source dataset and portable ZIP from current tracked files."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from kaggle_preflight import check_runtime_overlay

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"
DATASET_ID = "amr120230247/drivesplit-experimental-kaggle-final"
SIMLINGO_SOURCE = "743b243afd6cf5ff51b9fa1f8cac86f22d569684"
SIMLINGO_CHECKPOINT = "26c7c89e797d4e25bbf640013317af8da26a5454"
FILES = (
    "README-KAGGLE-EXPERIMENTAL.md",
    "requirements-kaggle.txt",
    "configs/experimental/m2_m3_adaptive.yaml",
    "data/index/m6/manifest_5_validation.csv",
    "docs/experimental_simlingo_integration.md",
    "docs/experimental_training_path.md",
    "notebooks/experimental/DriveSPLIT-Kaggle-Preflight.ipynb",
    "notebooks/experimental/DriveSPLIT-M2-Adaptive-Kaggle.ipynb",
    "scripts/build_kaggle_experimental_package.py",
    "scripts/analyze_m2_optimization_results.py",
    "scripts/export_m2_selection_overlays.py",
    "scripts/kaggle_drivesplit_adaptive_validation.py",
    "scripts/kaggle_preflight.py",
    "scripts/prepare_simlingo_external.py",
    "scripts/run_cuda_profile.py",
    "scripts/run_kaggle_real_adaptive.py",
    "scripts/validate_m2_dense_internvit_reference_colab.py",
    "tests/test_kaggle_preflight_binary_overlay.py",
    "tests/test_m2_faithful_budget_selection.py",
    "tests/test_m2_simlingo_input_adapter.py",
    "tests/test_simlingo_dynamic_placeholders.py",
)


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    if git("status", "--porcelain"):
        raise SystemExit("Commit source changes before building the Kaggle package")
    commit = git("rev-parse", "HEAD")
    tracked = set(git("ls-files").splitlines())
    files = sorted(set(FILES) | {name for name in tracked if name.startswith("drivesplit/") and name.endswith(".py")})
    missing = [name for name in files if name not in tracked or not (ROOT / name).is_file()]
    if missing:
        raise SystemExit(f"Required tracked package source is missing: {missing}")
    check_runtime_overlay(ROOT / "requirements-kaggle.txt")
    notebook = ROOT / "notebooks/experimental/DriveSPLIT-M2-Adaptive-Kaggle.ipynb"
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    for cell in cells:
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            compile(source, str(notebook), "exec")
            if re.search(r"\b[A-Za-z]:[\\/]", source):
                raise SystemExit("Kaggle notebook contains a local Windows path")

    DIST.mkdir(parents=True, exist_ok=True)
    stage = DIST / f"DriveSPLIT-Experimental-Kaggle-{commit[:7]}"
    if stage.exists():
        raise SystemExit(f"Refusing to reuse an existing package stage: {stage}")
    stage.mkdir()
    for name in files:
        target = stage / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)

    metadata = {
        "package": "DriveSPLIT-Experimental-Kaggle",
        "branch": git("branch", "--show-current"),
        "git_commit": commit,
        "simlingo_source": SIMLINGO_SOURCE,
        "simlingo_checkpoint": SIMLINGO_CHECKPOINT,
        "excluded": ["raw dataset archives", "model weights", "credentials", "full 10K prediction archive"],
    }
    (stage / "PACKAGE_METADATA.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    (stage / "dataset-metadata.json").write_text(json.dumps({
        "title": "DriveSPLIT Experimental Kaggle",
        "id": DATASET_ID,
        "subtitle": "Portable five-frame adaptive SimLingo validation package",
        "description": "Experimental source only; no model weights, credentials or raw dataset archives.",
        "licenses": [{"name": "CC0-1.0"}],
    }, indent=2) + "\n", encoding="utf-8")
    checksums = {name: sha256(stage / name) for name in files}
    (stage / "SOURCE_CHECKSUMS.json").write_text(json.dumps(checksums, indent=2) + "\n", encoding="utf-8")
    (stage / "ARTIFACT_CHECKSUMS.md").write_text(
        "# Experimental Kaggle artifact provenance\n\n"
        f"- DriveSPLIT source commit: `{commit}`\n"
        f"- SimLingo source: `{SIMLINGO_SOURCE}`\n"
        f"- SimLingo checkpoint asset: `{SIMLINGO_CHECKPOINT}`\n"
        f"- Five-frame manifest SHA-256: `{checksums['data/index/m6/manifest_5_validation.csv']}`\n"
        "- Individual packaged source hashes: `SOURCE_CHECKSUMS.json`\n"
        "- Final ZIP SHA-256: printed by the builder after packaging\n", encoding="utf-8")

    archive = DIST / "DriveSPLIT-Experimental-Kaggle.zip"
    if archive.exists():
        archive.unlink()
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zipped:
        for path in sorted(p for p in stage.rglob("*") if p.is_file()):
            zipped.write(path, path.relative_to(stage).as_posix())
    with tempfile.TemporaryDirectory(prefix="drivesplit-package-smoke-") as temp:
        source = Path(temp) / "source"
        with zipfile.ZipFile(archive) as zipped:
            zipped.extractall(source)
        work = Path(temp) / "work"
        result = subprocess.run(
            [sys.executable, str(source / "scripts/kaggle_preflight.py"),
             "--source", str(source), "--work-root", str(work)],
            capture_output=True, text=True,
        )
        if result.returncode:
            raise SystemExit(f"Clean-room package preflight failed:\n{result.stdout}\n{result.stderr}")
        if not (work / "scripts/run_kaggle_real_adaptive.py").is_file():
            raise SystemExit("Clean-room package is missing the real inference runner")
    print(json.dumps({"commit": commit, "stage": str(stage), "archive": str(archive),
                      "archive_sha256": sha256(archive), "source_files": len(files),
                      "clean_room_preflight": "passed"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
