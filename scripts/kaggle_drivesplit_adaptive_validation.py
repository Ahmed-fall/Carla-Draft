#!/usr/bin/env python3
"""Five-frame, real-checkpoint Kaggle validation gate for DriveSPLIT.

This runner is intentionally fail-closed.  It prepares provenance and frame
selection locally, then requires the real SimLingo integration and checkpoint
before attempting model inference.  It never substitutes random weights.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

SOURCE_REVISION = "743b243afd6cf5ff51b9fa1f8cac86f22d569684"
CHECKPOINT_REVISION = "26c7c89e797d4e25bbf640013317af8da26a5454"


def _git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--simlingo-root", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--frames", type=int, default=5)
    ap.add_argument("--output", type=Path, default=Path("/kaggle/working/drivesplit_adaptive_validation.json"))
    ap.add_argument("--run-dense-gate", action="store_true")
    args = ap.parse_args()
    repo = args.repo_root.resolve()
    simlingo = args.simlingo_root.resolve()
    manifest = (args.manifest or repo / "data/index/m6/manifest_5_validation.csv").resolve()
    checkpoint = args.checkpoint.resolve()
    if args.frames <= 0:
        raise SystemExit("--frames must be positive")
    if not torch_available():
        raise SystemExit("PyTorch is required; install the pinned Kaggle environment first")
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this validation; no CPU fallback is allowed")
    props = torch.cuda.get_device_properties(0)
    if props.major != 7 or props.minor != 5:
        print(f"WARNING: requested Tesla T4, detected {props.name} (compute {props.major}.{props.minor})")
    if not simlingo.exists() or not (simlingo / ".git").exists():
        raise SystemExit(f"External SimLingo checkout missing: {simlingo}")
    actual_source = _git(simlingo, "rev-parse", "HEAD")
    if actual_source != SOURCE_REVISION:
        raise SystemExit(f"SimLingo source revision mismatch: expected {SOURCE_REVISION}, got {actual_source}")
    if checkpoint.is_dir():
        candidates = list(checkpoint.rglob("pytorch_model.pt"))
        checkpoint = candidates[0] if candidates else checkpoint
    if not checkpoint.exists() or checkpoint.is_dir():
        raise SystemExit(f"Real SimLingo checkpoint is missing: {checkpoint}; expected revision {CHECKPOINT_REVISION}")
    if not manifest.exists():
        raise SystemExit(f"M6 manifest is missing: {manifest}")
    patched_file = simlingo / "simlingo_training/models/encoder/internvl2_model.py"
    patched = patched_file.exists() and "simlingo_external_patch" in patched_file.read_text(encoding="utf-8")
    if not patched:
        raise SystemExit("SimLingo source is pinned but the DriveSPLIT runtime hook was not installed; rerun prepare_simlingo_external.py")
    with manifest.open(newline="", encoding="utf-8") as handle:
        selected = list(csv.DictReader(handle))[: args.frames]
    if len(selected) != args.frames:
        raise SystemExit(f"Manifest contains only {len(selected)} rows, need {args.frames}")
    os.environ["PYTORCH_ENABLE_FLASH_SDP"] = "0"
    os.environ["TORCH_SDPA_KERNEL"] = "eager"
    result = {
        "status": "prepared",
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "device": props.name,
        "dtype": "float16",
        "attention": "eager",
        "flash_attention": False,
        "source_revision": actual_source,
        "checkpoint_revision": CHECKPOINT_REVISION,
        "checkpoint": str(checkpoint),
        "manifest": str(manifest),
        "frames": selected,
        "gates": {
            "environment": True,
            "source_revision": True,
            "checkpoint_present": True,
            "dense14_equivalence": "pending" if not args.run_dense_gate else "requires real model invocation",
            "adaptive_inference": "ready for model-specific SimLingo launcher",
            "runtime_hook_installed": patched,
        },
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    raise SystemExit(main())

