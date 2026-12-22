"""DriveSPLIT demo API (contract v1, issue #19).

Run from ``demo/backend``: ``uvicorn app.main:create_app --factory --port 8000``.

Read-mostly: every GET is served from SQLite; nothing here imports torch or the model code. Errors are
``{"error": <code>, "detail": <message>}`` with the matching HTTP status. OpenAPI: ``/docs``.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, Callable, List, Optional

from fastapi import Depends, FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import func
from sqlmodel import Session, select
from starlette.exceptions import HTTPException as StarletteHTTPException

from app import __version__
from app.db import init_db, make_engine
from app.live import Busy, LiveQueue
from app.models import Frame, Intervention, Method, Metric, Overlay, Prediction, Profile, norm_rho
from app.schemas import (
    Drift,
    ErrorOut,
    FrameDetail,
    FrameSummary,
    Health,
    InferAccepted,
    InferRequest,
    InterventionOut,
    JobOut,
    MethodInfo,
    MetricOut,
    OverlayOut,
    PredictionOut,
    ProfileOut,
)
from app.settings import Settings, get_settings

ERRORS = {400: "bad_request", 403: "forbidden", 404: "not_found", 405: "method_not_allowed", 409: "conflict",
          422: "invalid_request", 500: "internal_error", 503: "unavailable"}
GROUPINGS = ("method,rho",)


class ApiError(StarletteHTTPException):
    def __init__(self, status_code: int, detail: str, error: Optional[str] = None) -> None:
        super().__init__(status_code=status_code, detail=detail)
        self.error = error or ERRORS.get(status_code, "error")


class CachedStatic(StaticFiles):
    """StaticFiles (ETag + Last-Modified, 304 on If-None-Match) plus a long Cache-Control."""

    def __init__(self, *args: Any, max_age: int, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.max_age = int(max_age)

    def file_response(self, *args: Any, **kwargs: Any):
        resp = super().file_response(*args, **kwargs)
        resp.headers["Cache-Control"] = f"public, max-age={self.max_age}"
        return resp


def prediction_out(p: Prediction) -> PredictionOut:
    return PredictionOut(
        commentary=p.commentary, path=p.path, speed_wps=p.speed_wps, merged_mask=p.merged_mask,
        n_tokens_llm=p.n_tokens_llm, n_tokens_vit=p.n_tokens_vit, rho_realized=p.rho_realized,
        ms_per_frame=p.ms_per_frame, drift_vs_vanilla=Drift(ade_p=p.ade_p, fde_p=p.fde_p, ade_w=p.ade_w, fde_w=p.fde_w),
        source=p.source)


def create_app(settings: Optional[Settings] = None, *,
               live_runner_factory: Optional[Callable[[], Callable[[str, str, float], None]]] = None) -> FastAPI:
    settings = settings or get_settings()
    engine = make_engine(settings.db_path)
    init_db(engine)  # an empty DB still serves /api/health and /api/methods
    live: Optional[LiveQueue] = None
    if settings.mode == "live":
        if live_runner_factory is None:
            def live_runner_factory():  # GPU machine only: imports torch and SimLingo lazily
                from precompute import LivePredictor

                return LivePredictor.from_env(settings.db_path)
        live = LiveQueue(live_runner_factory, timeout_s=settings.live_timeout_s)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        if live is not None:
            live.shutdown()
        engine.dispose()

    app = FastAPI(title="DriveSPLIT demo API", version=__version__, lifespan=lifespan,
                  description="Precomputed SimLingo / DriveSPLIT results for the demo app (contract v1).",
                  responses={404: {"model": ErrorOut}, 422: {"model": ErrorOut}})
    app.state.settings, app.state.engine, app.state.live = settings, engine, live

    app.add_middleware(GZipMiddleware, minimum_size=500)
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins,
                       allow_origin_regex=settings.cors_origin_regex or None,
                       allow_methods=["GET", "POST", "OPTIONS"], allow_headers=["*"], max_age=3600)

    settings.static_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/static", CachedStatic(directory=settings.static_dir, check_dir=False,
                                      max_age=settings.static_max_age), name="static")

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(_req: Request, exc: StarletteHTTPException):
        code = getattr(exc, "error", None) or ERRORS.get(exc.status_code, "error")
        return JSONResponse({"error": code, "detail": str(exc.detail)}, status_code=exc.status_code,
                            headers=getattr(exc, "headers", None))

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_req: Request, exc: RequestValidationError):
        parts = []
        for e in exc.errors():
            loc = ".".join(str(x) for x in e.get("loc", ()) if x not in ("query", "body", "path"))
            parts.append(f"{loc}: {e.get('msg')}" if loc else str(e.get("msg")))
        return JSONResponse({"error": "invalid_request", "detail": "; ".join(parts)}, status_code=422)

    @app.exception_handler(Exception)
    async def _unexpected(_req: Request, exc: Exception):  # pragma: no cover - last resort
        return JSONResponse({"error": "internal_error", "detail": type(exc).__name__}, status_code=500)

    def session():
        with Session(engine) as s:
            yield s

    def get_frame(s: Session, frame_id: str) -> Frame:
        frame = s.get(Frame, frame_id)
        if frame is None:
            raise ApiError(404, f"frame {frame_id!r} not found")
        return frame

    def get_method(s: Session, method: str) -> Method:
        m = s.get(Method, method)
        if m is None:
            raise ApiError(404, f"method {method!r} not found")
        return m

    # ------------------------------------------------------------------ endpoints
    @app.get("/api/health", response_model=Health, tags=["meta"])
    def health() -> Health:
        return Health(status="ok", version=__version__, mode=settings.mode)

    @app.get("/api/frames", response_model=List[FrameSummary], tags=["frames"])
    def frames(command: Optional[int] = Query(None, ge=1, le=6), scenario: Optional[str] = None,
               label: Optional[str] = None, q: Optional[str] = Query(None, max_length=200),
               s: Session = Depends(session)) -> List[FrameSummary]:
        stmt = select(Frame)
        if command is not None:
            stmt = stmt.where(Frame.command == command)
        if scenario:
            stmt = stmt.where(Frame.scenario == scenario)
        if label:
            stmt = stmt.where(Frame.label == label)
        if q:
            like = f"%{q.lower()}%"
            stmt = stmt.where(func.lower(Frame.id).like(like) | func.lower(Frame.scenario).like(like)
                              | func.lower(Frame.route).like(like) | func.lower(Frame.gt_commentary).like(like))
        rows = s.exec(stmt.order_by(Frame.id)).all()
        return [FrameSummary(id=f.id, scenario=f.scenario, command=f.command, speed=f.speed, label=f.label,
                             thumb_url=f.thumb_url) for f in rows]

    @app.get("/api/frames/{frame_id}", response_model=FrameDetail, tags=["frames"])
    def frame(frame_id: str, s: Session = Depends(session)) -> FrameDetail:
        f = get_frame(s, frame_id)
        return FrameDetail(id=f.id, scenario=f.scenario, route=f.route, frame=f.frame, image_url=f.image_url,
                           tile_urls=[f.tile0_url, f.tile1_url], speed=f.speed, command=f.command,
                           next_command=f.next_command, target_points=f.target_points, route_points=f.route_points,
                           gt_commentary=f.gt_commentary, label=f.label)

    @app.get("/api/methods", response_model=List[MethodInfo], tags=["methods"])
    def methods(s: Session = Depends(session)) -> List[MethodInfo]:
        rows = s.exec(select(Method).order_by(Method.sort_order, Method.id)).all()
        return [MethodInfo(id=m.id, name=m.name, family=m.family, rhos=m.rhos, available=m.available) for m in rows]

    @app.get("/api/frames/{frame_id}/predictions", response_model=PredictionOut, tags=["frames"])
    def predictions(frame_id: str, method: str = Query(...), rho: float = Query(..., gt=0.0, le=1.0),
                    s: Session = Depends(session)) -> PredictionOut:
        get_frame(s, frame_id)
        m = get_method(s, method)
        p = s.exec(select(Prediction).where(Prediction.frame_id == frame_id, Prediction.method == method,
                                            Prediction.rho == norm_rho(rho))).first()
        if p is None:
            why = "coming soon" if not m.available else f"no prediction at rho={norm_rho(rho)}"
            raise ApiError(404, f"{method} on {frame_id}: {why}")
        return prediction_out(p)

    @app.get("/api/frames/{frame_id}/interventions", response_model=List[InterventionOut], tags=["frames"])
    def interventions(frame_id: str, method: str = Query(...), rho: float = Query(..., gt=0.0, le=1.0),
                      s: Session = Depends(session)) -> List[InterventionOut]:
        get_frame(s, frame_id)
        get_method(s, method)
        rows = s.exec(select(Intervention).where(Intervention.frame_id == frame_id, Intervention.method == method,
                                                 Intervention.rho == norm_rho(rho))
                      .order_by(Intervention.id)).all()
        return [InterventionOut(op=r.op, mode=r.mode, input_change=r.input_change,
                                commentary_after=r.commentary_after, path=r.path, speed_wps=r.speed_wps,
                                ade_p=r.ade_p, fde_p=r.fde_p, ade_w=r.ade_w, fde_w=r.fde_w, skipped=r.skipped)
                for r in rows]

    @app.get("/api/metrics", response_model=List[MetricOut], tags=["results"])
    def metrics(group_by: str = Query("method,rho"), s: Session = Depends(session)) -> List[MetricOut]:
        if group_by.replace(" ", "") not in GROUPINGS:
            raise ApiError(400, f"group_by must be one of {list(GROUPINGS)}, got {group_by!r}")
        rows = s.exec(select(Metric, Method.sort_order).join(Method, Method.id == Metric.method)
                      .order_by(Method.sort_order, Metric.rho.desc())).all()
        return [MetricOut(method=r.method, rho=r.rho, ade_p=r.ade_p, fde_p=r.fde_p, sr_speed=r.sr_speed, cis=r.cis,
                          rho_negate=r.rho_negate, flagged=r.flagged, n_frames=r.n_frames, ci95=r.ci95,
                          status=r.status, source_run=r.source_run) for r, _ in rows]

    @app.get("/api/profile", response_model=ProfileOut, tags=["results"])
    def profile(s: Session = Depends(session)) -> ProfileOut:
        p = s.exec(select(Profile).order_by(Profile.id.desc())).first()
        if p is None:
            raise ApiError(404, "no profile imported yet")
        return ProfileOut(vit_ms=p.vit_ms, prefill_ms=p.prefill_ms, decode_ms=p.decode_ms, action_ms=p.action_ms,
                          total_ms=p.total_ms, source_run=p.source_run)

    @app.get("/api/overlays", response_model=List[OverlayOut], tags=["results"])
    def overlays(
        rho: Optional[float] = Query(None, gt=0.0, le=1.0),
        frame_id: Optional[str] = None,
        s: Session = Depends(session),
    ) -> List[OverlayOut]:
        stmt = select(Overlay)
        if frame_id is not None:
            stmt = stmt.where(Overlay.frame_id == frame_id)
        if rho is not None:
            stmt = stmt.where(Overlay.rho == norm_rho(rho))
        rows = s.exec(
            stmt.order_by(Overlay.frame_id, Overlay.rho.desc(), Overlay.tile, Overlay.id)
        ).all()
        return [
            OverlayOut(
                frame_id=o.frame_id,
                rho=o.rho,
                tile=o.tile,
                svg_url=o.svg_url,
                source_run=o.source_run,
            )
            for o in rows
        ]

    # ------------------------------------------------------------------ live mode
    def require_live() -> LiveQueue:
        if live is None:
            raise ApiError(404, "live inference is off (DEMO_MODE=replay); results are precomputed",
                           error="live_mode_off")
        return live

    @app.post("/api/infer", response_model=InferAccepted, status_code=202, tags=["live"])
    def infer(req: InferRequest, s: Session = Depends(session)) -> InferAccepted:
        q = require_live()
        get_frame(s, req.frame_id)
        get_method(s, req.method)
        rho = norm_rho(req.rho)
        hit = s.exec(select(Prediction.id).where(Prediction.frame_id == req.frame_id, Prediction.method == req.method,
                                                 Prediction.rho == rho)).first()
        try:
            job = q.submit(req.frame_id, req.method, rho, cached=hit is not None)
        except Busy as e:
            raise ApiError(409, str(e), error="busy") from e
        return InferAccepted(job_id=job.job_id)

    @app.get("/api/jobs/{job_id}", response_model=JobOut, tags=["live"])
    def job(job_id: str, s: Session = Depends(session)) -> JobOut:
        q = require_live()
        j = q.jobs.get(job_id)
        if j is None:
            raise ApiError(404, f"job {job_id!r} not found")
        status = q.status(j)
        pred = None
        if status == "done":
            p = s.exec(select(Prediction).where(Prediction.frame_id == j.frame_id, Prediction.method == j.method,
                                                Prediction.rho == j.rho)).first()
            if p is None:
                status = "error"
            else:
                pred = prediction_out(p)
        err = q.error(j) if status in ("error", "timeout") else None
        if status == "error" and err is None:
            err = "the job finished without writing a prediction"
        return JobOut(job_id=j.job_id, status=status, prediction=pred, error=err)

    return app
