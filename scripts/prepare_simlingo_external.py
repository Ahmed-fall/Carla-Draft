#!/usr/bin/env python3
"""Prepare an external SimLingo checkout without vendoring it into DriveSPLIT."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

SIMLINGO_URL = "https://github.com/RenzKa/simlingo.git"
SOURCE_REVISION = "743b243afd6cf5ff51b9fa1f8cac86f22d569684"
CHECKPOINT_REVISION = "26c7c89e797d4e25bbf640013317af8da26a5454"


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--simlingo-root", type=Path, required=True)
    ap.add_argument("--repo-url", default=SIMLINGO_URL)
    ap.add_argument("--source-revision", default=SOURCE_REVISION)
    ap.add_argument("--output", type=Path, default=Path("outputs/simlingo_external_provenance.json"))
    ap.add_argument("--download-checkpoint-dir", type=Path, default=None)
    ap.add_argument("--skip-checkpoint", action="store_true")
    args = ap.parse_args()
    root = args.simlingo_root.resolve()
    if not (root / ".git").exists():
        root.parent.mkdir(parents=True, exist_ok=True)
        subprocess.check_call(["git", "clone", args.repo_url, str(root)])
    subprocess.check_call(["git", "fetch", "--tags", "origin"], cwd=root)
    subprocess.check_call(["git", "checkout", "--detach", args.source_revision], cwd=root)
    actual = git(root, "rev-parse", "HEAD")
    if actual != args.source_revision:
        raise SystemExit(f"SimLingo revision mismatch: expected {args.source_revision}, got {actual}")
    target = root / "simlingo_training/models/encoder/internvl2_model.py"
    source = target.read_text(encoding="utf-8")
    hook_line = "from drivesplit.integration.simlingo_external_patch import install as _drivesplit_install; _drivesplit_install(LingoInternVLModel)"
    if hook_line not in source:
        target.write_text(source + "\n\n" + hook_line + "\n", encoding="utf-8")
    checkpoint_dir = None
    if args.download_checkpoint_dir is not None and not args.skip_checkpoint:
        from huggingface_hub import snapshot_download
        checkpoint_dir = snapshot_download(
            repo_id="RenzKa/simlingo",
            revision=CHECKPOINT_REVISION,
            allow_patterns=["simlingo/.hydra/config.yaml", "simlingo/checkpoints/epoch=013.ckpt/pytorch_model.pt"],
            local_dir=str(args.download_checkpoint_dir.resolve()),
        )
    payload = {
        "simlingo_root": str(root),
        "source_revision": actual,
        "official_checkpoint_revision": CHECKPOINT_REVISION,
        "vendored": False,
        "dynamic_placeholder_hook": "drivesplit.integration.simlingo_hooks.compact_image_placeholders",
        "required_call_site": "after projected per-sample visual tokens and before language attention",
        "patched_source": "simlingo_training/models/encoder/internvl2_model.py",
        "checkpoint_dir": checkpoint_dir,
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

