"""Runtime settings, all from environment variables so the same image runs locally, in Docker and on a host.

| Variable | Default | Meaning |
|---|---|---|
| ``DEMO_DB`` | ``demo/data/demo.db`` | SQLite file written by ``precompute.py`` / ``seed_fake.py`` |
| ``DEMO_STATIC_DIR`` | ``demo/data/static`` | camera JPEGs, tiles, thumbnails and overlays served at ``/static`` |
| ``DEMO_MODE`` | ``replay`` | ``replay`` (precomputed only) or ``live`` (enables ``POST /api/infer``) |
| ``DEMO_CORS_ORIGINS`` | ``http://localhost:3000,http://127.0.0.1:3000`` | comma-separated app origins |
| ``DEMO_CORS_ORIGIN_REGEX`` | Framer domains | regex for the Framer site's origins |
| ``DEMO_STATIC_MAX_AGE`` | ``2592000`` (30 days) | ``Cache-Control: max-age`` for ``/static`` |
| ``DEMO_LIVE_TIMEOUT_S`` | ``60`` | live inference timeout per job |

Paths are relative to the repository root when the backend runs from a checkout; the Docker image
sets absolute paths.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[3] if len(_HERE.parents) > 3 else _HERE.parents[-1]  # Docker sets absolute paths
FRAMER_ORIGIN_REGEX = r"https://([a-z0-9-]+\.)*framer\.(app|website|ai|com)"
MODES = ("replay", "live")


def _path(name: str, default: Path) -> Path:
    raw = os.environ.get(name)
    return Path(raw) if raw else default


def _origins() -> List[str]:
    raw = os.environ.get("DEMO_CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000")
    return [o.strip() for o in raw.split(",") if o.strip()]


@dataclass(frozen=True)
class Settings:
    db_path: Path = field(default_factory=lambda: _path("DEMO_DB", REPO_ROOT / "demo" / "data" / "demo.db"))
    static_dir: Path = field(default_factory=lambda: _path("DEMO_STATIC_DIR", REPO_ROOT / "demo" / "data" / "static"))
    mode: str = field(default_factory=lambda: os.environ.get("DEMO_MODE", "replay").strip().lower())
    cors_origins: List[str] = field(default_factory=_origins)
    cors_origin_regex: str = field(default_factory=lambda: os.environ.get("DEMO_CORS_ORIGIN_REGEX",
                                                                           FRAMER_ORIGIN_REGEX))
    static_max_age: int = field(default_factory=lambda: int(os.environ.get("DEMO_STATIC_MAX_AGE", "2592000")))
    live_timeout_s: float = field(default_factory=lambda: float(os.environ.get("DEMO_LIVE_TIMEOUT_S", "60")))

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"DEMO_MODE must be one of {MODES}, got {self.mode!r}")


def get_settings() -> Settings:
    return Settings()
