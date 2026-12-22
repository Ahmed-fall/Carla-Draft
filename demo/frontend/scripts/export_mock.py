#!/usr/bin/env python3
"""Dump the demo API's own responses to public/mock/, so the app runs with no backend.

Seeds Moamen's deterministic fake database and reads every endpoint through the real FastAPI app, so the
mock has exactly the shapes of API contract v1. Every row is source="seed_fake"; the app labels it simulated.

    uv run --no-project --python 3.11 --with-requirements demo/backend/requirements-dev.txt \
        python demo/frontend/scripts/export_mock.py
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "demo" / "frontend" / "public" / "mock"
sys.path.insert(0, str(ROOT / "demo" / "backend"))

from fastapi.testclient import TestClient  # noqa: E402

from app.main import create_app  # noqa: E402
from app.settings import Settings  # noqa: E402
from seed_fake import build  # noqa: E402


def dump(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    shutil.rmtree(OUT, ignore_errors=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        db = build(Path(tmp) / "demo.db")
        with TestClient(create_app(Settings(db_path=db, static_dir=Path(tmp) / "static"))) as client:

            def get(url: str, **params: object) -> object:
                r = client.get(url, params=params)
                r.raise_for_status()
                return r.json()

            methods = get("/api/methods")
            frames = get("/api/frames")
            for name in ("health", "methods", "frames", "metrics", "profile", "overlays"):
                dump(OUT / f"{name}.json", get(f"/api/{name}"))
            for f in frames:
                base = f"/api/frames/{f['id']}"
                dump(OUT / "frames" / f"{f['id']}.json", {
                    "frame": get(base),
                    "predictions": {f"{m['id']}@{rho}": get(f"{base}/predictions", method=m["id"], rho=rho)
                                    for m in methods if m["available"] for rho in m["rhos"]},
                    "interventions": {"vanilla@1.0": get(f"{base}/interventions", method="vanilla", rho=1.0)},
                })
    print(f"wrote {len(frames)} frames to {OUT}")


if __name__ == "__main__":
    main()
