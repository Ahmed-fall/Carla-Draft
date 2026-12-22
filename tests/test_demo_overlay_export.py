from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.export_m2_selection_overlays import export_with_manifest


def _comparison() -> dict:
    return {
        "records": {
            "adaptive:0.5": [
                {
                    "sample_id": "frame_001",
                    "vision_stats": {
                        "selection_records": [
                            {
                                "patch_size": [14, 28, 56],
                                "row": [0, 2, 4],
                                "col": [0, 2, 4],
                                "height": [1, 2, 4],
                                "width": [1, 2, 4],
                            }
                        ]
                    },
                }
            ],
            "adaptive:1.0": [
                {
                    "sample_id": "frame_001",
                    "vision_stats": {
                        "selection_records": [
                            {
                                "patch_size": [28],
                                "row": [0],
                                "col": [0],
                                "height": [2],
                                "width": [2],
                            }
                        ]
                    },
                }
            ],
        }
    }


def test_export_with_manifest_writes_svgs_and_provenance(tmp_path: Path):
    result = export_with_manifest(_comparison(), tmp_path, samples_per_budget=1, source_path="comparison.json")
    assert result["count"] == 2
    manifest = result["manifest"]
    assert manifest["count"] == 2
    assert manifest["source_comparison"] == "comparison.json"
    assert len(manifest["overlays"]) == 2
    for item in manifest["overlays"]:
        assert Path(item["svg_path"]).exists()
        assert item["source_record_path"] == "comparison.json"
        assert "generated_at_utc" in item
        text = Path(item["svg_path"]).read_text(encoding="utf-8")
        assert "actual M2 selection output" in text


def test_export_fails_when_no_selection_records(tmp_path: Path):
    bad = {"records": {"adaptive:0.5": [{"sample_id": "x", "vision_stats": {}}]}}
    with pytest.raises(RuntimeError, match="No selection_records"):
        export_with_manifest(bad, tmp_path)


def test_cli_compatibility_existing_args(tmp_path: Path):
    comp = tmp_path / "comparison.json"
    comp.write_text(json.dumps(_comparison()), encoding="utf-8")
    out = tmp_path / "out"
    cmd = [sys.executable, str(REPO_ROOT / "scripts/export_m2_selection_overlays.py"), "--comparison", str(comp), "--output-dir", str(out)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert len(list(out.glob("*.svg"))) == 2
