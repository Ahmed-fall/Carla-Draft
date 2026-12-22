"""SQLite schema of the demo (SQLModel). Shared by the API, ``precompute.py``, ``seed_fake.py`` and
Mona's ``demo/assets/import_data.py`` (issue #21): it writes ``frames``, ``metrics``, ``profile`` and
``overlays`` rows into these tables.

Conventions (issue #19, do not reinvent):

* ego frame: x forward, y right, metres; ``path`` 20 points 1 m apart; ``speed_wps`` 10 points 0.25 s apart
* ``merged_mask``: 128 blocks, tile-major, True = merged (DECISIONS D1); NULL for methods without a
  2x2 block merge (LoFi, ToMe)
* ``rho``: target budget (LLM image tokens / 512), stored rounded to 2 decimals; vanilla is 1.0
* every row points to a ``runs`` row (``run_id``) that records the ``git_commit`` and the source
* a frame's public ``id`` is ``frame_slug(dataset frame_id)``: URL-safe, stable across rebuilds
* static files live under ``/static/frames/<id>/{camera.jpg, tile0.png, tile1.png, thumb.jpg}``
  (``static_urls``) and ``/static/overlays/<file>.svg``

JSON columns hold plain lists / dicts.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import JSON, Column, Index, UniqueConstraint
from sqlmodel import Field, SQLModel

SCHEMA_VERSION = 1
N_BLOCKS = 128
RHO_DECIMALS = 2


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def frame_slug(frame_key: str) -> str:
    """Dataset frame id (``scenario/route/0012`` or an M6 ``sample_id``) -> URL-safe demo id."""
    slug = re.sub(r"[^A-Za-z0-9._-]+", "--", str(frame_key)).strip("-.")
    if not slug:
        raise ValueError(f"cannot build a frame id from {frame_key!r}")
    return slug


def norm_rho(rho: float) -> float:
    return round(float(rho), RHO_DECIMALS)


def static_urls(frame_id: str) -> Dict[str, str]:
    base = f"/static/frames/{frame_id}"
    return {"image_url": f"{base}/camera.jpg", "tile0_url": f"{base}/tile0.png", "tile1_url": f"{base}/tile1.png",
            "thumb_url": f"{base}/thumb.jpg"}


def _json(nullable: bool = False) -> Any:
    """JSON column; Python None is stored as SQL NULL (not the JSON text 'null')."""
    return Field(default=None, sa_column=Column(JSON(none_as_null=True), nullable=nullable))


class Run(SQLModel, table=True):
    __tablename__ = "runs"

    run_id: str = Field(primary_key=True)
    git_commit: str
    created_at: str = Field(default_factory=utc_now)
    source: str  # precompute | seed_fake | import:<file> | live
    params: Optional[Dict[str, Any]] = _json(nullable=True)


class Frame(SQLModel, table=True):
    __tablename__ = "frames"

    id: str = Field(primary_key=True)
    frame_key: str = Field(index=True, unique=True)  # dataset frame id (FrameRecord.frame_id)
    scenario: str = Field(index=True)
    route: str
    frame: int
    image_url: str
    tile0_url: str
    tile1_url: str
    thumb_url: str
    speed: float
    command: int = Field(index=True)
    next_command: Optional[int] = None
    target_points: List[List[float]] = _json()  # [[x, y], [x, y]]
    route_points: List[List[float]] = _json()  # up to 40 [x, y]
    gt_commentary: str = ""
    label: str = Field(default="", index=True)  # longitudinal decision label of the GT commentary
    run_id: str = Field(foreign_key="runs.run_id")


class Method(SQLModel, table=True):
    __tablename__ = "methods"

    id: str = Field(primary_key=True)
    name: str
    family: str  # baseline | control | ours
    rhos: List[float] = _json()
    available: bool = False
    sort_order: int = 0


class Prediction(SQLModel, table=True):
    __tablename__ = "predictions"
    __table_args__ = (UniqueConstraint("frame_id", "method", "rho", name="uq_prediction"),
                      Index("ix_prediction_key", "frame_id", "method", "rho"))

    id: Optional[int] = Field(default=None, primary_key=True)
    frame_id: str = Field(foreign_key="frames.id")
    method: str = Field(foreign_key="methods.id")
    rho: float
    commentary: str
    path: List[List[float]] = _json()
    speed_wps: List[List[float]] = _json()
    merged_mask: Optional[List[bool]] = _json(nullable=True)
    n_tokens_llm: int
    n_tokens_vit: int
    rho_realized: float
    ms_per_frame: float
    ade_p: float = 0.0  # drift vs vanilla on the same frame
    fde_p: float = 0.0
    ade_w: float = 0.0
    fde_w: float = 0.0
    source: str  # precompute | seed_fake | live
    run_id: str = Field(foreign_key="runs.run_id")


class Intervention(SQLModel, table=True):
    __tablename__ = "interventions"
    __table_args__ = (UniqueConstraint("frame_id", "method", "rho", "op", "mode", name="uq_intervention"),
                      Index("ix_intervention_key", "frame_id", "method", "rho"))

    id: Optional[int] = Field(default=None, primary_key=True)
    frame_id: str = Field(foreign_key="frames.id")
    method: str = Field(foreign_key="methods.id")
    rho: float
    op: str  # M5 op name (CAM_BLANK, NEGATE, ...)
    mode: str  # held | regen
    input_change: str
    commentary_after: Optional[str] = None
    path: Optional[List[List[float]]] = _json(nullable=True)
    speed_wps: Optional[List[List[float]]] = _json(nullable=True)
    ade_p: Optional[float] = None  # drift vs a_self (M5 metrics.md), NULL when skipped
    fde_p: Optional[float] = None
    ade_w: Optional[float] = None
    fde_w: Optional[float] = None
    skipped: Optional[str] = None  # reason, NULL when the op ran
    run_id: str = Field(foreign_key="runs.run_id")


class Metric(SQLModel, table=True):
    __tablename__ = "metrics"
    __table_args__ = (UniqueConstraint("method", "rho", name="uq_metric"),)

    id: Optional[int] = Field(default=None, primary_key=True)
    method: str = Field(foreign_key="methods.id")
    rho: float
    ade_p: Optional[float] = None
    fde_p: Optional[float] = None
    sr_speed: Optional[float] = None
    cis: Optional[float] = None
    rho_negate: Optional[float] = None
    flagged: bool = False
    n_frames: int = 0
    ci95: Optional[Dict[str, List[float]]] = _json(nullable=True)  # metric -> [low, high]
    status: str = "pending"  # done | pending
    source_run: Optional[str] = Field(default=None, foreign_key="runs.run_id")


class Profile(SQLModel, table=True):
    __tablename__ = "profile"

    id: Optional[int] = Field(default=None, primary_key=True)
    vit_ms: Optional[float] = None
    prefill_ms: Optional[float] = None
    decode_ms: Optional[float] = None
    action_ms: Optional[float] = None
    total_ms: Optional[float] = None
    source_run: str = Field(foreign_key="runs.run_id")


class Overlay(SQLModel, table=True):
    __tablename__ = "overlays"

    id: Optional[int] = Field(default=None, primary_key=True)
    frame_id: Optional[str] = Field(default=None, foreign_key="frames.id", index=True)
    rho: float = Field(index=True)
    tile: int  # 0 = left half of the cropped image
    svg_url: str
    source_run: str = Field(foreign_key="runs.run_id")


class Meta(SQLModel, table=True):
    """Key/value facts about the database (schema version)."""

    __tablename__ = "meta"

    key: str = Field(primary_key=True)
    value: str


TABLES = ("runs", "frames", "methods", "predictions", "interventions", "metrics", "profile", "overlays", "meta")
