"""Pydantic response models: API contract v1 (issue #19), field for field.

These models are the contract. ``contract/*.json`` holds one example per endpoint, and the tests
check every live response against both. Additions beyond the v1 table, agreed with issue #21:
``tile_urls`` on the frame detail, ``status`` / ``source_run`` on metrics, and ``GET /api/overlays``.
"""

from __future__ import annotations

from typing import Annotated, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

Point = Annotated[List[float], Field(min_length=2, max_length=2)]  # [x, y] ego frame: x fwd, y right, m
Path20 = Annotated[List[Point], Field(min_length=20, max_length=20)]  # path: 20 points 1 m apart
Wps10 = Annotated[List[Point], Field(min_length=10, max_length=10)]  # speed waypoints: 10 points 0.25 s apart
Mask128 = Annotated[List[bool], Field(min_length=128, max_length=128)]  # tile-major, True = merged


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Health(_Model):
    status: Literal["ok"]
    version: str
    mode: Literal["replay", "live"]


class FrameSummary(_Model):
    id: str
    scenario: str
    command: int
    speed: float
    label: str
    thumb_url: str


class FrameDetail(_Model):
    id: str
    scenario: str
    route: str
    frame: int
    image_url: str
    tile_urls: List[str] = Field(min_length=2, max_length=2)
    speed: float
    command: int
    next_command: Optional[int]
    target_points: List[Point] = Field(default_factory=list, max_length=2)  # [] when the source run did not record them
    route_points: List[Point] = Field(max_length=40)
    gt_commentary: str
    label: str


class MethodInfo(_Model):
    id: str
    name: str
    family: Literal["baseline", "control", "ours"]
    rhos: List[float]
    available: bool


class Drift(_Model):
    ade_p: float
    fde_p: float
    ade_w: float
    fde_w: float


class PredictionOut(_Model):
    commentary: str
    path: Path20
    speed_wps: Wps10
    merged_mask: Optional[Mask128]  # null for methods without a 2x2 block merge (LoFi, ToMe)
    n_tokens_llm: int
    n_tokens_vit: int
    rho_realized: float
    ms_per_frame: float
    drift_vs_vanilla: Drift
    source: str


class InterventionOut(_Model):
    op: str
    mode: Literal["held", "regen"]
    input_change: str
    commentary_after: Optional[str]
    path: Optional[Path20]
    speed_wps: Optional[Wps10]
    ade_p: Optional[float]
    fde_p: Optional[float]
    ade_w: Optional[float]
    fde_w: Optional[float]
    skipped: Optional[str]


class MetricOut(_Model):
    method: str
    rho: float
    ade_p: Optional[float]
    fde_p: Optional[float]
    sr_speed: Optional[float]
    cis: Optional[float]
    rho_negate: Optional[float]
    flagged: bool
    n_frames: int
    ci95: Optional[Dict[str, List[float]]]
    status: Literal["done", "pending"]
    source_run: Optional[str]


class ProfileOut(_Model):
    vit_ms: Optional[float] = None
    prefill_ms: Optional[float] = None
    decode_ms: Optional[float] = None
    action_ms: Optional[float] = None
    total_ms: Optional[float] = None
    source_run: str


class OverlayOut(_Model):
    frame_id: Optional[str] = None
    rho: float
    tile: int
    svg_url: str
    source_run: str


class InferRequest(_Model):
    frame_id: str
    method: str
    rho: float = Field(gt=0.0, le=1.0)


class InferAccepted(_Model):
    job_id: str


class JobOut(_Model):
    job_id: str
    status: Literal["queued", "running", "done", "error", "timeout"]
    prediction: Optional[PredictionOut]
    error: Optional[str]


class ErrorOut(_Model):
    error: str
    detail: str
