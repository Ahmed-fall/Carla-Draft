#!/usr/bin/env python3
"""Fill demo.db with real SimLingo results (issue #19). GPU machine; one command, resumable.

    python demo/backend/precompute.py --frames demo/assets/frames.csv --out demo/data/demo.db

For every frame x method x rho (vanilla at 1.0; random_split, apt, lofi, tome at 0.70 / 0.50 / 0.35;
drivesplit too once ``calibration.final.split_backend_factory`` and ``vision.checkpoint_path`` are set)
it runs ``generate`` with the real adapters (M5's ``SimLingoAdapter`` for vanilla, M4's
``build_m4_adapter`` for the rest, which also builds M5's random split) and stores the commentary,
path, speed waypoints, merged_mask, token counts, realised rho, ms/frame and drift vs vanilla.

Interventions (default: for vanilla) go through M5's ``drivesplit.causal.phase1.run_phase1_frame``
with ops CAM_BLANK, NEGATE, PARAPHRASE, DELETE, ES_SWAP_SPEED, CMD_SWAP, DARK, FOG_0.7. Each stored row
is one ``OpOutcome`` plus the action of the very rollout that produced it (recorded by a thin proxy
around the adapter and checked against M5's own drift numbers), so nothing is re-implemented.

Settings follow the audit (D8, metrics.md): command navigation (``route_as="command"``), greedy
decoding, seed 42, bf16. Every row points to this run's ``runs`` row (``git_commit``, parameters).
Rows already in the database are skipped, so an interrupted run resumes when rerun.

Shared workstation: time 2 frames first, then queue the full job.

    python demo/backend/precompute.py --frames demo/assets/frames.csv --out demo/data/demo.db --limit 2
    python3 scripts/workstation_queue.py submit --member M3 --type other --notes "demo precompute" -- \
        python demo/backend/precompute.py --frames demo/assets/frames.csv --out demo/data/demo.db

Check (acceptance of #19): rerun vanilla on 3 stored frames, path ADE must stay < 0.03 m (C.12).

    python demo/backend/precompute.py --frames demo/assets/frames.csv --out demo/data/demo.db --verify 3
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for p in (HERE, REPO):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402
from sqlmodel import Session, select  # noqa: E402

from app.db import init_db, make_engine, refresh_availability  # noqa: E402
from app.models import Frame, Intervention, Prediction, Run, frame_slug, norm_rho, static_urls  # noqa: E402

DEFAULT_METHODS = ("vanilla", "random_split", "apt", "lofi", "tome")
DEFAULT_RHOS = (0.7, 0.5, 0.35)
DEMO_OPS = ("CAM_BLANK", "NEGATE", "PARAPHRASE", "DELETE", "ES_SWAP_SPEED", "CMD_SWAP", "DARK", "FOG_0.7")
VERIFY_ADE_M = 0.03  # metrics.md C.12: bf16 rerun noise bound on path ADE
COMMAND_NAMES = {1: "left", 2: "right", 3: "straight", 4: "follow the road", 5: "lane change left",
                 6: "lane change right"}
IMAGE_CHANGES = {"CAM_BLANK": "camera image replaced by zeros (blank camera)",
                 "DARK": "image corruption DARK (darkened, night-like)",
                 "FOG_0.7": "image corruption FOG_0.7 (fog, strength 0.7)",
                 "FOG_0.3": "image corruption FOG_0.3 (fog, strength 0.3)",
                 "NOISE_30": "image corruption NOISE_30 (Gaussian noise)",
                 "NOISE_50": "image corruption NOISE_50 (Gaussian noise)"}


# ----------------------------------------------------------------------------- records
def load_frame_records(frames_csv: Path, data_root: Path) -> Any:
    """``frames.csv`` rows (phase-0 sample or M6 junction schema, mixed) -> M5 ``FrameRecord`` source.

    Empty cells are dropped per row, so M5's schema test (``sample_id`` + ``image_path`` present)
    picks the right reader for each row of a CSV that holds both kinds.
    """
    from drivesplit.causal.data import Phase0FrameSource

    src = Phase0FrameSource(frames_csv, data_root)
    src.rows = [{k: v for k, v in row.items() if v not in ("", None)} for row in src.rows]
    return src


def demo_frame_id(rec: Any) -> str:
    return frame_slug(rec.frame_id)


def to_points(x: Any) -> List[List[float]]:
    from drivesplit.causal.metrics import to_numpy_points

    return [[round(float(a), 5), round(float(b), 5)] for a, b in to_numpy_points(x)]


def drift(a: Any, b: Any) -> Dict[str, float]:
    from drivesplit.causal.metrics import action_drift

    return {k: float(v) for k, v in action_drift(a, b).items()}


def _sync() -> None:
    from drivesplit.causal.injection import _sync as sync

    sync()


def timed(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Tuple[Any, float]:
    _sync()
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    _sync()
    return out, (time.perf_counter() - t0) * 1000.0


def n_blocks_of(adapter: Any) -> int:
    full = int(getattr(adapter, "full_tokens", None) or adapter.num_image_tokens)
    n_tiles = int(getattr(adapter, "n_tiles", 2))
    g = int(round((full // n_tiles) ** 0.5))
    return n_tiles * (g // 2) ** 2


def merged_mask_of(method: str, adapter: Any, rollout: Any, n_blocks: int) -> Optional[List[bool]]:
    """Tile-major merged mask (True = merged) or None for methods without 2x2 block merges."""
    if method == "vanilla":
        return [False] * n_blocks
    if rollout.split_mask is not None:  # random_split, drivesplit
        return [bool(v) for v in np.asarray(rollout.split_mask, dtype=bool).reshape(-1)]
    red = getattr(adapter, "last_reduction", None)
    if red is not None and red.merge_mask is not None:  # apt
        return [bool(v) for v in np.asarray(red.merge_mask, dtype=bool).reshape(-1)]
    return None  # lofi, tome


# ----------------------------------------------------------------------------- interventions
class RecordingAdapter:
    """Delegates everything to the adapter; keeps every Rollout that ``generate`` / ``teacher_force`` return."""

    def __init__(self, inner: Any) -> None:
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "rollouts", [])

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._inner, name, value)

    def generate(self, *args: Any, **kwargs: Any) -> Any:
        r = self._inner.generate(*args, **kwargs)
        self.rollouts.append(r)
        return r

    def teacher_force(self, *args: Any, **kwargs: Any) -> Any:
        r = self._inner.teacher_force(*args, **kwargs)
        self.rollouts.append(r)
        return r


def outcome_rollouts(fp: Any, rollouts: Sequence[Any]) -> List[Optional[Any]]:
    """Rollout behind each OpOutcome of ``run_phase1_frame``.

    Call order there: generate (a_orig), teacher_force (a_self), then exactly one call per outcome
    that ran, in outcome order; SELF reuses a_self and skipped outcomes make no call. The mapping is
    checked against the drift M5 stored in each outcome.
    """
    rest = list(rollouts[2:])
    out: List[Optional[Any]] = []
    for o in fp.outcomes:
        if o.skipped is not None:
            out.append(None)
        elif o.intervention == "SELF":
            out.append(fp.self_tf)
        else:
            if not rest:
                raise RuntimeError(f"{fp.frame_id}: fewer rollouts than outcomes")
            out.append(rest.pop(0))
    if rest:
        raise RuntimeError(f"{fp.frame_id}: {len(rest)} rollouts left over")
    for o, r in zip(fp.outcomes, out, strict=True):
        if r is None or o.drift is None or o.intervention == "SELF":
            continue
        d = drift(r.action, fp.self_tf.action)
        if any(abs(d[k] - float(o.drift[k])) > 1e-9 for k in d):
            raise RuntimeError(f"{fp.frame_id}: rollout of {o.intervention}/{o.commentary_mode} "
                               "does not match M5's drift")
    return out


def input_change(o: Any, rec: Any) -> str:
    """What the intervention changed: the edited text, the prompt change, or the image change."""
    op = o.intervention
    if o.skipped is not None:
        return f"{op} not applied"
    if op in ("NEGATE", "PARAPHRASE", "DELETE", "SWAP"):
        return f"commentary {o.method or op.lower()}: {o.text}" if o.commentary_mode == "held" else op
    if op == "ES_SWAP_SPEED":
        return f"speed in the prompt {float(rec.speed):.1f} -> {float(o.donor_speed):.1f} m/s (donor {o.donor})"
    if op == "ES_SWAP_TP":
        return f"target points in the prompt -> {o.donor_tps} (donor {o.donor})"
    if op == "CMD_SWAP":
        old, new = int(rec.command), int(o.command_to)
        return f"navigation command {COMMAND_NAMES.get(old, old)} ({old}) -> {COMMAND_NAMES.get(new, new)} ({new})"
    return IMAGE_CHANGES.get(op, f"image change {op}")


# ----------------------------------------------------------------------------- the runner
@dataclasses.dataclass
class Options:
    methods: Tuple[str, ...] = DEFAULT_METHODS
    rhos: Tuple[float, ...] = DEFAULT_RHOS
    interventions_for: Tuple[str, ...] = ("vanilla",)  # methods whose interventions are stored
    ops: Tuple[str, ...] = DEMO_OPS
    seed: int = 42
    dtype: str = "bf16"


def settings_for(methods: Sequence[str], rhos: Sequence[float]) -> List[Tuple[str, float]]:
    """(method, rho) cells in run order: vanilla (rho 1) first, since every other cell's drift needs it."""
    ordered = [m for m in methods if m == "vanilla"] + [m for m in methods if m != "vanilla"]
    out: List[Tuple[str, float]] = []
    for m in ordered:
        out += [(m, 1.0)] if m == "vanilla" else [(m, norm_rho(r)) for r in rhos]
    return out


class Precompute:
    def __init__(self, engine: Any, base: Any, cfg: Dict[str, Any], *, run_id: str, opts: Options,
                 lexicon: Any, bank: Any, donor_pool: Any = None, donor_rule: Optional[str] = None,
                 log: Callable[[str], None] = print) -> None:
        self.engine, self.base, self.cfg, self.run_id, self.opts = engine, base, cfg, run_id, opts
        self.lexicon, self.bank, self.donor_pool, self.donor_rule = lexicon, bank, donor_pool, donor_rule
        self.log = log
        self.n_blocks = n_blocks_of(base)
        self._adapters: Dict[Tuple[str, float], Any] = {}

    def adapter(self, method: str, rho: float) -> Any:
        key = (method, norm_rho(rho))
        if key not in self._adapters:
            if method == "vanilla":
                self._adapters[key] = self.base
            else:
                from drivesplit.calibration.adapters import build_m4_adapter

                self._adapters[key] = build_m4_adapter(method, self.base, float(rho), self.cfg, seed=self.opts.seed)
        return self._adapters[key]

    # ---------------------------------------------------------------- frames
    def ensure_frame(self, s: Session, rec: Any) -> str:
        """Insert a minimal frames row if Mona's import has not written it yet (never overwrites)."""
        from drivesplit.causal import labels as L

        fid = demo_frame_id(rec)
        if s.get(Frame, fid) is None:
            s.add(Frame(id=fid, frame_key=rec.frame_id, scenario=rec.scenario, route=str(rec.route),
                        frame=int(rec.frame), **static_urls(fid), speed=float(rec.speed), command=int(rec.command),
                        next_command=None if rec.next_command is None else int(rec.next_command),
                        target_points=[list(map(float, rec.target_point)), list(map(float, rec.target_point_next))],
                        route_points=[], gt_commentary=str(rec.commentary),
                        label=L.longitudinal_label(str(rec.commentary), self.lexicon), run_id=self.run_id))
            s.commit()
        return fid

    # ---------------------------------------------------------------- predictions
    def vanilla_action_lists(self, s: Session, fid: str) -> Tuple[List[List[float]], List[List[float]]]:
        p = s.exec(select(Prediction).where(Prediction.frame_id == fid, Prediction.method == "vanilla",
                                            Prediction.rho == 1.0)).first()
        if p is None:
            raise RuntimeError(f"{fid}: vanilla prediction missing; vanilla must run first")
        return p.path, p.speed_wps

    def predict(self, method: str, rho: float, rec: Any, *, source: str = "precompute") -> Prediction:
        from drivesplit.causal.metrics import ade_fde

        adapter = self.adapter(method, rho)
        prep = adapter.prepare(rec)
        r, ms = timed(adapter.generate, prep)
        path, wps = to_points(r.action.q_p), to_points(r.action.q_w)
        with Session(self.engine) as s:
            fid = self.ensure_frame(s, rec)
            if method == "vanilla":
                d = {"ade_p": 0.0, "fde_p": 0.0, "ade_w": 0.0, "fde_w": 0.0}
            else:
                vp, vw = self.vanilla_action_lists(s, fid)
                ade_p, fde_p = ade_fde(np.asarray(path), np.asarray(vp))
                ade_w, fde_w = ade_fde(np.asarray(wps), np.asarray(vw))
                d = {"ade_p": float(ade_p), "fde_p": float(fde_p), "ade_w": float(ade_w), "fde_w": float(fde_w)}
        full = int(getattr(adapter, "full_tokens", None) or self.base.num_image_tokens)
        return Prediction(frame_id=demo_frame_id(rec), method=method, rho=norm_rho(rho), commentary=r.text, path=path,
                          speed_wps=wps, merged_mask=merged_mask_of(method, adapter, r, self.n_blocks),
                          n_tokens_llm=int(r.n_tokens_llm), n_tokens_vit=int(r.n_tokens_vit),
                          rho_realized=round(int(r.n_tokens_llm) / full, 6), ms_per_frame=round(ms, 2), source=source,
                          run_id=self.run_id, **d)

    def has_prediction(self, s: Session, fid: str, method: str, rho: float) -> bool:
        return s.exec(select(Prediction.id).where(Prediction.frame_id == fid, Prediction.method == method,
                                                  Prediction.rho == norm_rho(rho))).first() is not None

    def has_interventions(self, s: Session, fid: str, method: str, rho: float) -> bool:
        return s.exec(select(Intervention.id).where(Intervention.frame_id == fid, Intervention.method == method,
                                                    Intervention.rho == norm_rho(rho))).first() is not None

    # ---------------------------------------------------------------- interventions
    def interventions(self, method: str, rho: float, rec: Any) -> List[Intervention]:
        from drivesplit.causal.phase1 import DONOR_OPS, run_phase1_frame

        ops = [op for op in self.opts.ops if op not in DONOR_OPS or self.donor_pool is not None]
        proxy = RecordingAdapter(self.adapter(method, rho))
        fp = run_phase1_frame(proxy, rec, ops=ops, seed=self.opts.seed, lexicon=self.lexicon, bank=self.bank,
                              donor_pool=self.donor_pool, donor_rule=self.donor_rule if self.donor_pool else None)
        rows = []
        fid = demo_frame_id(rec)
        for o, r in zip(fp.outcomes, outcome_rollouts(fp, proxy.rollouts), strict=True):
            d = o.drift or {}
            text = None if o.skipped else o.text
            rows.append(Intervention(
                frame_id=fid, method=method, rho=norm_rho(rho), op=o.intervention, mode=o.commentary_mode,
                input_change=input_change(o, rec), commentary_after=text,
                path=None if r is None else to_points(r.action.q_p),
                speed_wps=None if r is None else to_points(r.action.q_w),
                ade_p=d.get("ade_p"), fde_p=d.get("fde_p"), ade_w=d.get("ade_w"), fde_w=d.get("fde_w"),
                skipped=o.skipped, run_id=self.run_id))
        for op in self.opts.ops:  # donor ops dropped for lack of a donor pool are stored as skipped
            if op not in ops:
                for mode in ("held", "regen"):
                    rows.append(Intervention(frame_id=fid, method=method, rho=norm_rho(rho), op=op, mode=mode,
                                             input_change=f"{op} not applied", skipped="no donor pool on this machine",
                                             run_id=self.run_id))
        return rows

    def save(self, rows: Sequence[Any]) -> None:
        """One transaction per (frame, method, rho): a crash never leaves half a cell behind."""
        with Session(self.engine, expire_on_commit=False) as s:
            s.add_all(list(rows))
            s.commit()

    # ---------------------------------------------------------------- driver
    def run(self, records: Iterable[Any]) -> Dict[str, int]:
        from drivesplit.causal.determinism import deterministic_mode

        recs = list(records)
        counts = {"predictions": 0, "interventions": 0, "skipped_existing": 0}
        with deterministic_mode(self.opts.seed):
            for method, rho in settings_for(self.opts.methods, self.opts.rhos):
                for i, rec in enumerate(recs):
                    fid = demo_frame_id(rec)
                    with Session(self.engine) as s:
                        done = self.has_prediction(s, fid, method, rho)
                    if done:
                        counts["skipped_existing"] += 1
                    else:
                        row = self.predict(method, rho, rec)
                        self.save([row])
                        counts["predictions"] += 1
                        self.log(f"[{method} rho={rho}] {i + 1}/{len(recs)} {fid} {row.ms_per_frame:.0f} ms "
                                 f"ade_p={row.ade_p:.3f} | {row.commentary!r}")
                    if method in self.opts.interventions_for:
                        with Session(self.engine) as s:
                            done = self.has_interventions(s, fid, method, rho)
                        if not done:
                            rows = self.interventions(method, rho, rec)
                            self.save(rows)
                            counts["interventions"] += len(rows)
        refresh_availability(self.engine)
        return counts

    def verify(self, records: Sequence[Any], n: int) -> List[Dict[str, Any]]:
        """Rerun vanilla on n stored frames; path ADE vs the stored path must stay < 0.03 m."""
        from drivesplit.causal.determinism import deterministic_mode
        from drivesplit.causal.metrics import ade_fde

        out = []
        with deterministic_mode(self.opts.seed):
            for rec in list(records)[: int(n)]:
                fid = demo_frame_id(rec)
                with Session(self.engine) as s:
                    stored = s.exec(select(Prediction).where(Prediction.frame_id == fid, Prediction.method == "vanilla",
                                                             Prediction.rho == 1.0)).first()
                if stored is None:
                    raise RuntimeError(f"{fid}: no stored vanilla prediction to verify")
                again = self.predict("vanilla", 1.0, rec, source="verify")
                ade_p, _ = ade_fde(np.asarray(again.path), np.asarray(stored.path))
                out.append({"frame_id": fid, "ade_p": float(ade_p), "ok": float(ade_p) < VERIFY_ADE_M,
                            "same_text": again.commentary == stored.commentary})
        return out


# ----------------------------------------------------------------------------- setup
def phase_params(cfg: Dict[str, Any], *, dtype: str, seed: int, device: Optional[str]) -> Dict[str, Any]:
    causal = cfg["causal"]
    if not causal.get("deterministic_decoding", True):
        raise ValueError("the demo uses greedy decoding only; causal.deterministic_decoding must be true")
    p = {**causal.get("phase0", {}), **(causal.get("phase1") or {})}
    p.update(dtype=dtype, seed=int(seed), route_as="command")
    if device:
        p["device"] = device
    return p


def default_base_adapter(p: Dict[str, Any]) -> Any:
    from drivesplit.causal.run_audit import _default_adapter

    return _default_adapter(p)


def default_donor_pool(p: Dict[str, Any], lexicon: Any, log: Callable[[str], None] = print) -> Any:
    """M5's donor pool over the whole phase-0 sample (same as run_phase1); None if it is not on disk."""
    from drivesplit.causal.donors import DonorPool
    from drivesplit.causal.run_phase1 import _default_pool

    try:
        return DonorPool(list(_default_pool(p)), lexicon)
    except (FileNotFoundError, OSError, KeyError) as exc:
        log(f"no donor pool ({type(exc).__name__}: {exc}); ES_SWAP_SPEED rows are stored as skipped")
        return None


def git_commit_and_dirty() -> Tuple[str, bool]:
    from drivesplit.utils.git_info import get_git_commit, is_git_dirty

    return get_git_commit(REPO, short=False), bool(is_git_dirty(REPO))


def start_run(engine: Any, run_id: str, *, source: str, params: Dict[str, Any]) -> Run:
    commit, dirty = git_commit_and_dirty()
    with Session(engine) as s:
        run = s.get(Run, run_id)
        if run is None:
            run = Run(run_id=run_id, git_commit=commit, source=source, params={**params, "git_dirty": dirty})
            s.add(run)
            s.commit()
            s.refresh(run)
        elif run.git_commit != commit:
            raise RuntimeError(f"run {run_id} was started at commit {run.git_commit}, this checkout is {commit}; "
                               "resume from that commit or use a new --run-id")
        return run


def parse_list(value: str, cast: Callable[[str], Any]) -> Tuple[Any, ...]:
    return tuple(cast(v) for v in value.replace(" ", "").split(",") if v)


def main(argv: Optional[Sequence[str]] = None, *, base_factory: Callable[[Dict[str, Any]], Any] = default_base_adapter,
         records_factory: Callable[[Path, Path], Any] = load_frame_records,
         donor_pool_factory: Callable[..., Any] = default_donor_pool) -> int:
    ap = argparse.ArgumentParser(description="DriveSPLIT demo precompute (issue #19)")
    ap.add_argument("--frames", type=Path, required=True, help="demo/assets/frames.csv (issue #21)")
    ap.add_argument("--out", type=Path, required=True, help="SQLite file, e.g. demo/data/demo.db")
    ap.add_argument("--data-root", type=Path, default=Path("demo/data/frames"),
                    help="where the 40 frames were extracted (scripts/m5_extract_frames.py)")
    ap.add_argument("--methods", default=",".join(DEFAULT_METHODS),
                    help="comma list; add drivesplit once FU-3 is configured")
    ap.add_argument("--rhos", default=",".join(str(r) for r in DEFAULT_RHOS))
    ap.add_argument("--interventions-for", default="vanilla", help="comma list of methods, 'all' or 'none'")
    ap.add_argument("--ops", default=",".join(DEMO_OPS))
    ap.add_argument("--limit", type=int, default=None, help="first N frames only (time 2 frames first)")
    ap.add_argument("--run-id", default=None, help="reuse to resume; default demo_precompute_<timestamp>")
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--verify", type=int, default=0, help="rerun vanilla on N stored frames and check ADE < 0.03 m")
    ap.add_argument("overrides", nargs="*", help="config overrides, e.g. vision.checkpoint_path=...")
    args = ap.parse_args(argv)

    from drivesplit.causal import labels as L
    from drivesplit.causal import text as T
    from drivesplit.causal.determinism import resolve_dtype
    from drivesplit.config import load_config

    cfg = load_config(args.config, overrides=args.overrides)
    resolve_dtype(args.dtype)
    p = phase_params(cfg, dtype=args.dtype, seed=args.seed, device=args.device)
    methods = ("vanilla",) + tuple(m for m in parse_list(args.methods, str) if m != "vanilla")  # drift needs vanilla
    iv = args.interventions_for.strip().lower()
    interventions_for = methods if iv == "all" else () if iv == "none" else parse_list(args.interventions_for, str)
    opts = Options(methods=methods, rhos=parse_list(args.rhos, float), interventions_for=tuple(interventions_for),
                   ops=parse_list(args.ops, str), seed=args.seed, dtype=args.dtype)

    records = records_factory(args.frames, args.data_root)
    records = list(records)[: args.limit] if args.limit else list(records)
    engine = make_engine(args.out)
    init_db(engine)
    lexicon, bank = L.load_lexicon(), T.load_template_bank()
    base = base_factory(p)
    if getattr(base, "route_as", None) != "command":
        raise ValueError("the demo runs SimLingo in command-navigation mode (route_as='command')")

    if args.verify:
        run_id = args.run_id or f"demo_verify_{time.strftime('%Y%m%d_%H%M%S')}"
        start_run(engine, run_id, source="verify", params={"frames": str(args.frames), "n": args.verify})
        pc = Precompute(engine, base, cfg, run_id=run_id, opts=opts, lexicon=lexicon, bank=bank)
        res = pc.verify(records, args.verify)
        for r in res:
            print(f"{r['frame_id']}: path ADE {r['ade_p']:.4f} m {'OK' if r['ok'] else 'FAIL'} "
                  f"(same commentary: {r['same_text']})")
        return 0 if all(r["ok"] for r in res) else 1

    pool = None
    if any(op == "ES_SWAP_SPEED" for op in opts.ops) and opts.interventions_for:
        pool = donor_pool_factory(p, lexicon)
    run_id = args.run_id or f"demo_precompute_{time.strftime('%Y%m%d_%H%M%S')}"
    params = {"frames": str(args.frames), "data_root": str(args.data_root), "methods": list(opts.methods),
              "rhos": list(opts.rhos), "interventions_for": list(opts.interventions_for), "ops": list(opts.ops),
              "seed": opts.seed, "dtype": opts.dtype, "route_as": "command", "decoding": "greedy",
              "checkpoint": p.get("checkpoint"), "donor_rule": p.get("donor_rule") if pool else None,
              "n_frames": len(records)}
    start_run(engine, run_id, source="precompute", params=params)
    print(f"run_id={run_id}: {len(records)} frames x {len(settings_for(opts.methods, opts.rhos))} settings "
          f"(rerun with --run-id {run_id} to resume)", flush=True)
    pc = Precompute(engine, base, cfg, run_id=run_id, opts=opts, lexicon=lexicon, bank=bank, donor_pool=pool,
                    donor_rule=p.get("donor_rule"), log=lambda m: print(m, flush=True))
    counts = pc.run(records)
    print(f"done: {counts}", flush=True)
    return 0


# ----------------------------------------------------------------------------- live mode
class LivePredictor:
    """``DEMO_MODE=live`` runner: one (frame, method, rho) -> a ``predictions`` row (``source="live"``).

    Needs the GPU machine's config: ``DEMO_FRAMES_CSV`` and ``DEMO_DATA_ROOT`` (defaults as above).
    """

    def __init__(self, pc: Precompute, records: Sequence[Any]) -> None:
        self.pc = pc
        self.by_id = {demo_frame_id(r): r for r in records}

    @classmethod
    def from_env(cls, db_path: Path) -> LivePredictor:
        from drivesplit.causal import labels as L
        from drivesplit.causal import text as T
        from drivesplit.config import load_config

        cfg = load_config()
        p = phase_params(cfg, dtype=os.environ.get("DEMO_DTYPE", "bf16"), seed=42, device=None)
        engine = make_engine(db_path)
        run_id = f"demo_live_{time.strftime('%Y%m%d_%H%M%S')}"
        start_run(engine, run_id, source="live", params={"dtype": p["dtype"], "seed": 42, "route_as": "command"})
        records = load_frame_records(Path(os.environ.get("DEMO_FRAMES_CSV", "demo/assets/frames.csv")),
                                     Path(os.environ.get("DEMO_DATA_ROOT", "demo/data/frames")))
        pc = Precompute(engine, default_base_adapter(p), cfg, run_id=run_id, opts=Options(),
                        lexicon=L.load_lexicon(), bank=T.load_template_bank())
        return cls(pc, list(records))

    def __call__(self, frame_id: str, method: str, rho: float) -> None:
        from drivesplit.causal.determinism import deterministic_mode

        rec = self.by_id.get(frame_id)
        if rec is None:
            raise KeyError(f"frame {frame_id} is not in DEMO_FRAMES_CSV")
        rho = 1.0 if method == "vanilla" else norm_rho(rho)
        with deterministic_mode(self.pc.opts.seed):
            with Session(self.pc.engine) as s:
                need_vanilla = method != "vanilla" and not self.pc.has_prediction(s, frame_id, "vanilla", 1.0)
            if need_vanilla:  # drift vs vanilla needs the vanilla row first
                self.pc.save([self.pc.predict("vanilla", 1.0, rec, source="live")])
            row = self.pc.predict(method, rho, rec, source="live")
        with Session(self.pc.engine) as s:
            exists = self.pc.has_prediction(s, frame_id, method, rho)
        if not exists:
            self.pc.save([row])
        refresh_availability(self.pc.engine)


if __name__ == "__main__":
    raise SystemExit(main())
