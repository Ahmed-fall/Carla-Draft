from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from demo.assets.common import repo_root


@dataclass
class PreprocessResult:
    original_size: tuple[int, int]
    cropped_size: tuple[int, int]
    target_size: tuple[int, int]
    tile_boxes: list[tuple[int, int, int, int]]
    tiles: list[Image.Image]
    input_size: int
    max_num: int
    use_thumbnail: bool
    preprocess_source: str
    crop_source: str


def _candidate_internvl2_utils_paths() -> list[Path]:
    root = repo_root()
    # Known local locations (third_party is gitignored in this repo; may exist only in some worktrees).
    # Also check sibling worktrees by repo name (no machine-specific absolute paths).
    sibling_main = root.parent / "Carla-Draft"
    return [
        root / "third_party/simlingo/simlingo_training/utils/internvl2_utils.py",
        root / "simlingo/simlingo_training/utils/internvl2_utils.py",
        sibling_main / "third_party/simlingo/simlingo_training/utils/internvl2_utils.py",
        sibling_main / "simlingo/simlingo_training/utils/internvl2_utils.py",
    ]


def _candidate_simlingo_adapter_paths() -> list[Path]:
    root = repo_root()
    sibling_main = root.parent / "Carla-Draft"
    return [
        root / "drivesplit/causal/adapters/simlingo_adapter.py",
        sibling_main / "drivesplit/causal/adapters/simlingo_adapter.py",
    ]


def resolve_canonical_internvl2_utils_path() -> Path:
    for p in _candidate_internvl2_utils_paths():
        if p.exists():
            return p.resolve()
    searched = "\n".join(str(p) for p in _candidate_internvl2_utils_paths())
    raise FileNotFoundError(
        "Canonical SimLingo preprocessing implementation not found. Searched:\n" + searched
    )


def resolve_canonical_simlingo_adapter_path() -> Path:
    for p in _candidate_simlingo_adapter_paths():
        if p.exists():
            return p.resolve()
    searched = "\n".join(str(p) for p in _candidate_simlingo_adapter_paths())
    raise FileNotFoundError(
        "Canonical SimLingo adapter not found. Searched:\n" + searched
    )


def load_canonical_crop_bottom() -> tuple[Any, Path]:
    """Load canonical crop_bottom from drivesplit/causal/adapters/simlingo_adapter.py.

    Uses source extraction to avoid importing heavy adapter dependencies.
    """
    path = resolve_canonical_simlingo_adapter_path()
    text = path.read_text(encoding="utf-8")
    src = _extract_function_source(text, "crop_bottom")
    ns: dict[str, Any] = {"np": np}
    # Intentional: execute canonical function source extracted from the resolved local SimLingo adapter file.
    exec(compile(src, str(path), "exec"), ns)  # noqa: S102
    return ns["crop_bottom"], path


def _extract_function_source(text: str, func_name: str) -> str:
    """Extract a top-level function source block from a Python file (canonical code reuse)."""
    lines = text.splitlines()
    start = None
    for i, line in enumerate(lines):
        if line.startswith(f"def {func_name}("):
            start = i
            break
    if start is None:
        raise AttributeError(f"Function {func_name} not found in canonical source")
    end = len(lines)
    for j in range(start + 1, len(lines)):
        line = lines[j]
        if line.startswith(("def ", "class ")):
            end = j
            break
    return "\n".join(lines[start:end]) + "\n"


def load_canonical_internvl2_utils() -> tuple[Any, Path]:
    """Load canonical SimLingo internvl2_utils.

    Preferred: import the real module. Fallback: execute only the canonical
    function sources needed for image preprocessing (dynamic_preprocess,
    find_closest_aspect_ratio, build_transform) when unrelated module-level
    deps (e.g. torch) prevent full import. This still uses canonical code.
    """
    path = resolve_canonical_internvl2_utils_path()
    try:
        spec = importlib.util.spec_from_file_location("_simlingo_internvl2_utils_canonical", path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load canonical internvl2_utils from {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)  # type: ignore[attr-defined]
        return module, path
    except Exception:  # noqa: BLE001 - intentional fallback when canonical module import fails due to optional heavy deps
        # Fallback: extract canonical function source (no reimplementation).
        text = path.read_text(encoding="utf-8")
        ns: dict[str, Any] = {"Image": Image}
        # constants sometimes referenced
        ns["IMAGENET_MEAN"] = (0.485, 0.456, 0.406)
        ns["IMAGENET_STD"] = (0.229, 0.224, 0.225)
        for fn in ("find_closest_aspect_ratio", "dynamic_preprocess"):
            src = _extract_function_source(text, fn)
            # Intentional: execute canonical function source extracted from the resolved local SimLingo utils file.
            exec(compile(src, str(path), "exec"), ns)  # noqa: S102
        module = type("_CanonicalInternVL2UtilsSubset", (), {})()
        for fn in ("find_closest_aspect_ratio", "dynamic_preprocess"):
            setattr(module, fn, ns[fn])
        module._canonical_load_mode = "source_extracted_functions"
        return module, path


def preprocess_camera_image(
    image: Image.Image,
    *,
    input_size: int = 448,
    use_thumbnail: bool = False,
    max_num: int = 2,
) -> PreprocessResult:
    """Use canonical SimLingo adapter crop + dynamic_preprocess to produce tile images.

    Canonical spatial path (matches drivesplit/causal/adapters/simlingo_adapter.py):
      RGB image -> crop_bottom (remove bottom 4.8/16) -> dynamic_preprocess(max_num=2, 448, no thumbnail)
      -> two 448x448 PIL tiles (pre-normalization). build_transform normalization is applied by the model.
    """
    crop_bottom, crop_src = load_canonical_crop_bottom()
    module, src_path = load_canonical_internvl2_utils()
    if not hasattr(module, "dynamic_preprocess"):
        raise AttributeError(f"Canonical module {src_path} missing dynamic_preprocess")

    rgb = np.asarray(image.convert("RGB"))
    cropped = crop_bottom(rgb)
    cropped_h, cropped_w = int(cropped.shape[0]), int(cropped.shape[1])
    cropped_image = Image.fromarray(cropped)

    tiles = module.dynamic_preprocess(
        cropped_image,
        min_num=1,
        max_num=max_num,
        image_size=input_size,
        use_thumbnail=use_thumbnail,
    )
    if not isinstance(tiles, list) or not tiles:
        raise ValueError("dynamic_preprocess returned no tiles")

    # Recompute expected boxes using canonical function's own logic contract by
    # calling find_closest_aspect_ratio when available. We do not reimplement
    # the resize/crop; we only record metadata for manifest/debug.
    orig_width, orig_height = image.size
    aspect_ratio = cropped_w / cropped_h
    target_ratios = {
        (i, j)
        for n in range(1, max_num + 1)
        for i in range(1, n + 1)
        for j in range(1, n + 1)
        if i * j <= max_num and i * j >= 1
    }
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])
    if hasattr(module, "find_closest_aspect_ratio"):
        target_aspect_ratio = module.find_closest_aspect_ratio(
            aspect_ratio, target_ratios, cropped_w, cropped_h, input_size
        )
    else:
        # Fallback only for metadata; tile content still comes from canonical dynamic_preprocess.
        target_aspect_ratio = (max_num, 1) if aspect_ratio >= 1 else (1, max_num)
    target_width = input_size * target_aspect_ratio[0]
    target_height = input_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]
    boxes: list[tuple[int, int, int, int]] = []
    for i in range(blocks):
        box = (
            (i % (target_width // input_size)) * input_size,
            (i // (target_width // input_size)) * input_size,
            ((i % (target_width // input_size)) + 1) * input_size,
            ((i // (target_width // input_size)) + 1) * input_size,
        )
        boxes.append(box)
    # If thumbnail was added, record no box for it.
    if use_thumbnail and len(tiles) == blocks + 1:
        boxes.append((0, 0, input_size, input_size))

    return PreprocessResult(
        original_size=(orig_width, orig_height),
        cropped_size=(cropped_w, cropped_h),
        target_size=(target_width, target_height),
        tile_boxes=boxes,
        tiles=tiles,
        input_size=input_size,
        max_num=max_num,
        use_thumbnail=use_thumbnail,
        preprocess_source=str(src_path),
        crop_source=str(crop_src),
    )


def make_thumbnail(image: Image.Image, *, width: int = 320) -> Image.Image:
    if width <= 0:
        raise ValueError("thumbnail width must be positive")
    w, h = image.size
    if w == 0 or h == 0:
        raise ValueError("invalid image size")
    new_h = max(1, round(h * (width / w)))
    return image.copy().resize((width, new_h), Image.Resampling.LANCZOS)
