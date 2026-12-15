"""Make the pinned SimLingo checkout (third_party/simlingo) importable without modifying it."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional, Union

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SIMLINGO_ROOT = REPO_ROOT / "third_party" / "simlingo"


def simlingo_root(root: Optional[Union[str, Path]] = None) -> Path:
    """Resolve the SimLingo checkout: explicit arg > $SIMLINGO_ROOT > third_party/simlingo."""
    path = Path(root) if root is not None else Path(os.environ.get("SIMLINGO_ROOT", DEFAULT_SIMLINGO_ROOT))
    if not (path / "simlingo_training").is_dir():
        raise FileNotFoundError(
            f"SimLingo not found at {path}. Clone https://github.com/RenzKa/simlingo there and check out "
            "the commit pinned in config.yaml (upstream_pins.simlingo_commit)."
        )
    return path


def ensure_simlingo_importable(root: Optional[Union[str, Path]] = None) -> Path:
    """Put the SimLingo root on sys.path so `simlingo_training` / `team_code` import."""
    path = simlingo_root(root)
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    return path
