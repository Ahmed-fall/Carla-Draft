from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from demo.assets import build_images


def _make_image(path: Path, size=(1024, 512)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, (10, 20, 30))
    img.save(path, format="JPEG")


def test_build_images_generates_assets_and_manifest(tmp_path: Path, monkeypatch):
    # Arrange fixture extracted frame
    rgb_rel = "data/simlingo/lb1_split/routes_training/ScenarioA/route_00/rgb/0001.jpg"
    extracted_root = tmp_path / "extracted"
    _make_image(extracted_root / rgb_rel, (1024, 512))

    manifest = {
        "frames": [
            {
                "frame_id": "phase0/ScenarioA/route_00/0001",
                "rgb_path": rgb_rel,
                "scenario": "ScenarioA",
                "route": "route_00",
                "frame": 1,
            }
        ]
    }
    manifest_path = tmp_path / "selected_frames.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    out_dir = tmp_path / "static"
    # run in temp cwd context? build_images writes manifest to repo_root()/demo/data/image_manifest.json
    # so monkeypatch repo_root to tmp_path
    import demo.assets.build_images as bi
    monkeypatch.setattr(bi, "repo_root", lambda: tmp_path)
    monkeypatch.setattr("demo.assets.common.repo_root", lambda: tmp_path)

    rc = bi.main([
        "--manifest", str(manifest_path),
        "--extracted-root", str(extracted_root),
        "--out-dir", str(out_dir),
        "--thumbnail-width", "320",
    ])
    assert rc == 0

    original = out_dir / "original" / "phase0__ScenarioA__route_00__0001.jpg"
    tile0 = out_dir / "tiles" / "phase0__ScenarioA__route_00__0001_tile_0.png"
    tile1 = out_dir / "tiles" / "phase0__ScenarioA__route_00__0001_tile_1.png"
    thumb = out_dir / "thumbnails" / "phase0__ScenarioA__route_00__0001.jpg"
    assert original.exists()
    assert tile0.exists()
    assert tile1.exists()
    assert thumb.exists()

    with Image.open(original) as im:
        assert im.size == (1024, 512)
    with Image.open(tile0) as im:
        assert im.size == (448, 448)
    with Image.open(tile1) as im:
        assert im.size == (448, 448)
    with Image.open(thumb) as im:
        assert im.size == (320, 160)

    out_manifest = json.loads((tmp_path / "demo/data/image_manifest.json").read_text(encoding="utf-8"))
    assert out_manifest["count"] == 1
    rec = out_manifest["images"][0]
    assert rec["tile_count"] == 2
    assert rec["original_width"] == 1024
    assert rec["original_height"] == 512
    assert rec["thumbnail_width"] == 320
