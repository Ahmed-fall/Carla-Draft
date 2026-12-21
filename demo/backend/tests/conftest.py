"""Shared fixtures: a seed_fake database built once per session and API clients over it."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1]
REPO = BACKEND.parents[1]
for p in (BACKEND, REPO):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

CONTRACT = BACKEND / "contract"


@pytest.fixture(scope="session")
def fake_db(tmp_path_factory) -> Path:
    import seed_fake

    return seed_fake.build(tmp_path_factory.mktemp("db") / "demo_fake.db")


@pytest.fixture()
def make_client(fake_db, tmp_path, monkeypatch):
    """Factory: a TestClient over a private copy of the fake DB (tests may write to it)."""
    import shutil

    from fastapi.testclient import TestClient

    from app.main import create_app
    from app.settings import Settings

    def _make(*, mode: str = "replay", runner_factory=None, timeout_s: float = 60.0, db: Path = None):
        target = tmp_path / "demo.db"
        if db is None and not target.exists():
            shutil.copy(fake_db, target)
        static = tmp_path / "static"
        (static / "frames" / "f").mkdir(parents=True, exist_ok=True)
        (static / "frames" / "f" / "thumb.jpg").write_bytes(b"\xff\xd8 fake jpeg " * 50)
        settings = Settings(db_path=db or target, static_dir=static, mode=mode,
                            cors_origins=["http://localhost:3000"], live_timeout_s=timeout_s)
        return TestClient(create_app(settings, live_runner_factory=runner_factory))

    return _make


@pytest.fixture()
def client(make_client):
    with make_client() as c:
        yield c


@pytest.fixture()
def first_frame(client) -> str:
    return client.get("/api/frames").json()[0]["id"]
