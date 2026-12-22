from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from demo.assets.simlingo_preprocess import load_canonical_internvl2_utils, make_thumbnail, preprocess_camera_image


def _make_image(size=(1024, 512)) -> Image.Image:
    # deterministic gradient image
    w, h = size
    img = Image.new("RGB", (w, h))
    px = img.load()
    for y in range(h):
        for x in range(w):
            px[x, y] = (x % 256, y % 256, (x + y) % 256)
    return img


def test_make_thumbnail_width_320():
    img = _make_image((1024, 512))
    thumb = make_thumbnail(img, width=320)
    assert thumb.size == (320, 160)


def test_canonical_preprocess_produces_two_448_tiles_for_1024x512():
    try:
        module, src = load_canonical_internvl2_utils()
    except Exception as e:
        pytest.skip(f"Canonical SimLingo internvl2_utils not importable in this env: {e}")

    img = _make_image((1024, 512))
    res = preprocess_camera_image(img, input_size=448, use_thumbnail=False, max_num=2)

    # Canonical adapter behavior: crop bottom (4.8/16) then dynamic_preprocess.
    # 512 - (512*4.8)//16 = 512 - 153 = 359
    rgb = np.asarray(img.convert("RGB"))
    crop_bottom = lambda arr: arr[: int(arr.shape[0] - (arr.shape[0] * 4.8) // 16), :, :]
    cropped = crop_bottom(rgb)
    canonical_tiles = module.dynamic_preprocess(Image.fromarray(cropped), min_num=1, max_num=2, image_size=448, use_thumbnail=False)

    assert res.original_size == (1024, 512)
    assert res.cropped_size == (1024, 359)
    assert len(res.tiles) == 2
    assert len(canonical_tiles) == 2
    assert res.target_size == (896, 448)
    assert [t.size for t in res.tiles] == [(448, 448), (448, 448)]
    assert [t.size for t in canonical_tiles] == [(448, 448), (448, 448)]

    # Pixel-level equivalence (not dimensions-only)
    for i, (a, b) in enumerate(zip(res.tiles, canonical_tiles)):
        assert list(a.getdata()) == list(b.getdata()), f"tile {i} pixels differ from canonical adapter preprocessing"


def test_preprocess_rejects_bad_thumbnail_width():
    img = _make_image((100, 50))
    with pytest.raises(ValueError):
        make_thumbnail(img, width=0)
