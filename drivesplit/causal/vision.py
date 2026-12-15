"""Vision interventions (handoff Section 5.1).

* CAM_BLANK works on the normalised tensor: every tile set to the normalisation mean, i.e. 0.
* NOISE_sigma / FOG_alpha / DARK work on the cropped uint8 RGB image (1024x359), before
  SimLingo's resize, tiling and normalisation. Whether they should instead follow the resize to
  896x448 is open (metrics.md C.5); the image-level functions do not depend on that choice.
* Fog is a uniform blend towards a fog colour (default white): out = (1 - alpha) * img +
  alpha * colour (decided, metrics.md C.7). Lost in Fog uses the Narasimhan-Nayar scattering
  model; this blend is that model at constant depth, since the frames have no depth.
"""

from __future__ import annotations

import dataclasses
from typing import Callable, Dict

import numpy as np

from drivesplit.causal.adapters.base import Prepared


def _check(img: np.ndarray) -> None:
    if img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"expected HxWx3 uint8 RGB, got {img.dtype} {img.shape}")


def _to_uint8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def gaussian_noise(img: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    _check(img)
    return _to_uint8(img.astype(np.float64) + rng.normal(0.0, sigma, size=img.shape))


def fog(img: np.ndarray, alpha: float, colour: float = 255.0) -> np.ndarray:
    _check(img)
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"fog alpha must be in [0, 1], got {alpha}")
    return _to_uint8((1.0 - alpha) * img.astype(np.float64) + alpha * colour)


def darken(img: np.ndarray, factor: float = 0.4) -> np.ndarray:
    _check(img)
    return _to_uint8(img.astype(np.float64) * factor)


CORRUPTIONS: Dict[str, Callable[[np.ndarray, np.random.Generator], np.ndarray]] = {
    "NOISE_30": lambda img, rng: gaussian_noise(img, 30.0, rng),
    "NOISE_50": lambda img, rng: gaussian_noise(img, 50.0, rng),
    "FOG_0.3": lambda img, rng: fog(img, 0.3),
    "FOG_0.7": lambda img, rng: fog(img, 0.7),
    "DARK": lambda img, rng: darken(img, 0.4),
}


def apply_corruption(name: str, img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if name not in CORRUPTIONS:
        raise KeyError(f"unknown corruption {name!r}; known: {sorted(CORRUPTIONS)}")
    return CORRUPTIONS[name](img, rng)


def cam_blank(prep: Prepared) -> Prepared:
    """All tiles = normalisation mean (zeros after normalise). Prompt and split_mask unchanged."""
    import torch

    return dataclasses.replace(prep, pixel_values=torch.zeros_like(prep.pixel_values))
