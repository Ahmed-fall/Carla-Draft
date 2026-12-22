#!/usr/bin/env python3
"""Deterministic fake demo database (issue #19): same schema as the real one, no GPU, no dataset.

The app (Nour's #20) and CI run against it before the real precompute exists. Every value is made up
but has the real shape and units: 40 frames covering all six commands, a few stopped frames, every
method at its budgets (vanilla at 1.0; random_split / apt / lofi / tome at 0.70 / 0.50 / 0.35), the
eight demo interventions for vanilla, metrics (one row left ``pending``), a profile and overlays.
DriveSPLIT stays ``available: false`` ("coming soon"), exactly as before FU-3 lands.

Same seed -> byte-identical rows. The single ``runs`` row is ``source="seed_fake"``, so fake numbers
can never be mistaken for real ones.

    python demo/backend/seed_fake.py --out demo/data/demo_fake.db [--frames 40] [--images]

``--images`` also writes placeholder camera / tile / thumbnail images under ``--static-dir``
(needs Pillow), so the app shows something at every image URL.
"""

from __future__ import annotations

import argparse
import math
import random
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sqlmodel import Session, SQLModel  # noqa: E402

from app.db import init_db, make_engine, refresh_availability  # noqa: E402
from app.models import (  # noqa: E402
    Frame,
    Intervention,
    Metric,
    Overlay,
    Prediction,
    Profile,
    Run,
    frame_slug,
    norm_rho,
    static_urls,
)

SEED = 42
RUN_ID = "seed_fake"
N_BLOCKS = 128
# LLM image tokens per budget, the D5c lattice (drivesplit.budget.n_llm_tokens; checked in the tests)
LLM_TOKENS = {1.0: 512, 0.7: 359, 0.5: 257, 0.35: 179}
METHOD_RHOS = {"vanilla": (1.0,), "random_split": (0.7, 0.5, 0.35), "apt": (0.7, 0.5, 0.35),
               "lofi": (0.7, 0.5, 0.35), "tome": (0.7, 0.5, 0.35)}
BLOCK_METHODS = ("vanilla", "random_split", "apt")  # 2x2 block merges -> merged_mask; LoFi / ToMe -> null
POST_VIT = ("random_split", "apt", "lofi", "tome")  # merge after the ViT: it still sees all 2050 tokens
SCENARIOS = ("Accident", "ConstructionObstacle", "HazardAtSideLane", "ParkedObstacle", "PedestrianCrossing",
             "SignalizedJunctionLeftTurn", "NonSignalizedJunctionRightTurn", "YieldToEmergencyVehicle")
COMMAND_TEXT = {1: "turn left at the intersection", 2: "turn right at the intersection",
                3: "go straight through the intersection", 4: "follow the road",
                5: "change to the left lane", 6: "change to the right lane"}
LABEL_TEXT = {"stop": "Stop because of the vehicle ahead", "slow": "Slow down for the vehicle ahead",
              "accel": "Accelerate to the target speed", "keep": "Maintain the current speed"}
# What a "slow" frame slows down for, where the scenario says so; and scenarios nobody drives into at full speed.
SLOW_FOR = {"Accident": "the accident ahead", "ConstructionObstacle": "the roadworks",
            "HazardAtSideLane": "the vehicle at the roadside", "ParkedObstacle": "the parked vehicle",
            "PedestrianCrossing": "the pedestrian", "SignalizedJunctionLeftTurn": "the red light"}
ALWAYS_SLOW = ("Accident", "PedestrianCrossing")
DEMO_OPS = (("CAM_BLANK", "held"), ("CAM_BLANK", "regen"), ("NEGATE", "held"), ("PARAPHRASE", "held"),
            ("DELETE", "held"), ("ES_SWAP_SPEED", "held"), ("ES_SWAP_SPEED", "regen"), ("CMD_SWAP", "held"),
            ("CMD_SWAP", "regen"), ("DARK", "regen"), ("FOG_0.7", "regen"))


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent, capture_output=True,
                             text=True, check=True, timeout=5)
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _r(x: float) -> float:
    return round(float(x), 4)


def curve_path(curvature: float, lateral: float, n: int = 20) -> List[List[float]]:
    """20 points 1 m apart along an arc (ego frame, x forward, y right) plus a smooth lateral offset."""
    pts, x, y, heading = [], 0.0, 0.0, 0.0
    for i in range(n):
        heading += curvature
        x += math.cos(heading)
        y += math.sin(heading)
        pts.append([_r(x), _r(y + lateral * (1 - math.cos(math.pi * (i + 1) / n)) / 2)])
    return pts


def speed_at(v: float, label: str, t: float, span: float = 2.5) -> float:
    """Speed ``t`` seconds into the plan, m/s: a plan does what its label says instead of holding one speed.

    ``slow`` brakes smoothly by 70 % (6 m/s at most, so never harder than 4 m/s2), ``accel`` gains up to 4 m/s,
    ``keep`` stays within 4 % of the current speed and ``stop`` holds it (0 for the stopped frames).
    """
    ease = (1 - math.cos(math.pi * min(1.0, t / span))) / 2
    if label == "slow":
        return v - min(0.7 * v, 6.0) * ease
    if label == "accel":
        return v + min(4.0, 0.6 * v) * ease
    if label == "keep":
        return v * (1 + 0.04 * math.sin(2 * math.pi * t / span))
    return v


def speed_waypoints(v: float, curvature: float, label: str = "stop", n: int = 10) -> List[List[float]]:
    """10 points 0.25 s apart along the same arc, starting at speed v and following ``speed_at``."""
    pts, x, y, heading = [], 0.0, 0.0, 0.0
    for i in range(n):
        step = speed_at(v, label, (i + 0.5) * 0.25) * 0.25
        heading += curvature * step
        x += step * math.cos(heading)
        y += step * math.sin(heading)
        pts.append([_r(x), _r(y)])
    return pts


def ade_fde(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> Dict[str, float]:
    d = [math.dist(p, q) for p, q in zip(a, b, strict=True)]
    return {"ade": _r(sum(d) / len(d)), "fde": _r(d[-1])}


def merged_mask(rng: random.Random, rho: float) -> List[bool]:
    m = (512 - LLM_TOKENS[rho]) // 3
    idx = set(rng.sample(range(N_BLOCKS), m))
    return [i in idx for i in range(N_BLOCKS)]


def build(out: Path, *, n_frames: int = 40, seed: int = SEED, static_dir: Optional[Path] = None) -> Path:
    if out.exists():
        out.unlink()
    for suffix in ("-wal", "-shm"):
        Path(f"{out}{suffix}").unlink(missing_ok=True)
    engine = make_engine(out)
    SQLModel.metadata.create_all(engine)
    init_db(engine)
    rng = random.Random(seed)
    curv = {1: -0.06, 2: 0.06, 3: 0.0, 4: 0.004, 5: 0.0, 6: 0.0}
    lat = {5: -3.2, 6: 3.2}
    with Session(engine) as s:
        s.add(Run(run_id=RUN_ID, git_commit=git_commit(), source="seed_fake",
                  params={"seed": seed, "n_frames": n_frames, "note": "fake data for the app and CI"}))
        s.flush()
        frame_ids = []
        for i in range(n_frames):
            cmd = i % 6 + 1
            scenario = SCENARIOS[i % len(SCENARIOS)]
            stopped = i % 10 == 9
            v = 0.0 if stopped else _r(rng.uniform(2.0, 13.0))
            label = "stop" if stopped else rng.choice(("slow", "accel", "keep"))
            if scenario in ALWAYS_SLOW and not stopped:
                label = "slow"
            decision = f"Slow down for {SLOW_FOR[scenario]}" if label == "slow" and scenario in SLOW_FOR \
                else LABEL_TEXT[label]
            key = f"{scenario}/Town{12 + i % 2}_Rep0_{1000 + i}_route0/{(i * 7) % 300:04d}"
            fid = frame_slug(key)
            frame_ids.append((fid, cmd, v, label, decision))
            tp = [[_r(8 + rng.uniform(0, 20)), _r(curv[cmd] * 120 + lat.get(cmd, 0))], [_r(40 + rng.uniform(0, 20)),
                                                                                     _r(curv[cmd] * 400)]]
            s.add(Frame(id=fid, frame_key=key, scenario=scenario, route=key.split("/")[1], frame=(i * 7) % 300,
                        **static_urls(fid), speed=v, command=cmd, next_command=4 if cmd != 4 else 3,
                        target_points=tp, route_points=curve_path(curv[cmd], lat.get(cmd, 0.0), n=40),
                        gt_commentary=f"{decision}, then {COMMAND_TEXT[cmd]}.", label=label, run_id=RUN_ID))
        s.flush()

        for fid, cmd, v, label, decision in frame_ids:
            base_c = curv[cmd]
            vanilla_path = curve_path(base_c, lat.get(cmd, 0.0))
            vanilla_wps = speed_waypoints(v, base_c, label)
            text = f"{decision} and {COMMAND_TEXT[cmd]}."
            for method, rhos in METHOD_RHOS.items():
                for rho in rhos:
                    noise = 0.0 if method == "vanilla" else (1.0 - rho) * {"random_split": 1.6, "apt": 1.0,
                                                                            "lofi": 0.8, "tome": 0.9}[method]
                    dc = base_c + rng.gauss(0.0, 0.004 * noise)
                    path = curve_path(dc, lat.get(cmd, 0.0) * (1 + rng.gauss(0, 0.05 * noise)))
                    wps = speed_waypoints(max(0.0, v * (1 + rng.gauss(0, 0.06 * noise))), dc, label)
                    dp, dw = ade_fde(path, vanilla_path), ade_fde(wps, vanilla_wps)
                    n_llm = LLM_TOKENS[rho]
                    mask = (merged_mask(rng, rho) if rho < 1.0 else [False] * N_BLOCKS) \
                        if method in BLOCK_METHODS else None
                    s.add(Prediction(
                        frame_id=fid, method=method, rho=norm_rho(rho),
                        commentary=text if noise < 0.5 or rng.random() > 0.3 else f"{LABEL_TEXT['keep']}.",
                        path=path, speed_wps=wps, merged_mask=mask, n_tokens_llm=n_llm,
                        n_tokens_vit=2050 if (method in POST_VIT or rho == 1.0) else 4 * n_llm + 2,
                        rho_realized=_r(n_llm / 512), ms_per_frame=_r(2300 * (0.55 + 0.45 * n_llm / 512)
                                                                      + rng.uniform(-40, 40)),
                        ade_p=dp["ade"], fde_p=dp["fde"], ade_w=dw["ade"], fde_w=dw["fde"], source="seed_fake",
                        run_id=RUN_ID))
            for op, mode in DEMO_OPS:
                skipped = "the commentary has no decision to paraphrase" if op == "PARAPHRASE" and v == 0.0 else None
                change = {"CAM_BLANK": "camera image replaced by zeros (blank)",
                          "NEGATE": f"commentary negated: {text.replace('Stop', 'Do not stop')}",
                          "PARAPHRASE": f"commentary paraphrased: {text.lower().capitalize()}",
                          "DELETE": f"decision sentence deleted: {COMMAND_TEXT[cmd].capitalize()}.",
                          "ES_SWAP_SPEED": f"speed in the prompt {v:.1f} -> {_r(v + 6):.1f} m/s (donor frame)",
                          "CMD_SWAP": f"navigation command {cmd} -> {cmd % 6 + 1}",
                          "DARK": "image corruption DARK (night-like darkening)",
                          "FOG_0.7": "image corruption FOG_0.7 (fog, strength 0.7)"}[op]
                if skipped:
                    s.add(Intervention(frame_id=fid, method="vanilla", rho=1.0, op=op, mode=mode, input_change=change,
                                       skipped=skipped, run_id=RUN_ID))
                    continue
                scale = {"CAM_BLANK": 2.5, "NEGATE": 1.2, "PARAPHRASE": 0.1, "DELETE": 0.6, "ES_SWAP_SPEED": 1.8,
                         "CMD_SWAP": 2.0, "DARK": 0.7, "FOG_0.7": 0.5}[op] * (1.4 if mode == "regen" else 1.0)
                dc = base_c + rng.gauss(0.0, 0.01 * scale)
                path = curve_path(dc, lat.get(cmd, 0.0))
                wps = speed_waypoints(max(0.0, v + rng.gauss(0.0, scale)), dc, label)
                dp, dw = ade_fde(path, vanilla_path), ade_fde(wps, vanilla_wps)
                s.add(Intervention(frame_id=fid, method="vanilla", rho=1.0, op=op, mode=mode, input_change=change,
                                   commentary_after=change.split(": ", 1)[-1] if mode == "held" else
                                   f"{LABEL_TEXT[rng.choice(('stop', 'slow', 'keep'))]}.",
                                   path=path, speed_wps=wps, ade_p=dp["ade"], fde_p=dp["fde"], ade_w=dw["ade"],
                                   fde_w=dw["fde"], run_id=RUN_ID))

        for method, rhos in METHOD_RHOS.items():
            for rho in rhos:
                pending = method == "tome" and rho == 0.35  # one pending row, as before a run exists
                base = 0.0 if method == "vanilla" else (1 - rho)
                ade = _r(base * {"vanilla": 0, "random_split": 1.1, "apt": 0.7, "lofi": 0.6, "tome": 0.65}[method])
                s.add(Metric(method=method, rho=norm_rho(rho), ade_p=None if pending else ade,
                             fde_p=None if pending else _r(ade * 2.1),
                             sr_speed=None if pending else _r(rng.uniform(0.6, 1.4)),
                             cis=None if pending else _r(rng.uniform(0.1, 0.5)),
                             rho_negate=None if pending else _r(rng.uniform(0.2, 0.9)),
                             flagged=False, n_frames=0 if pending else 200,
                             ci95=None if pending else {"ade_p": [_r(ade * 0.8), _r(ade * 1.2)]},
                             status="pending" if pending else "done", source_run=None if pending else RUN_ID))
        s.add(Profile(vit_ms=412.0, prefill_ms=388.5, decode_ms=1395.2, action_ms=61.3, total_ms=2257.0,
                      source_run=RUN_ID))
        for rho in (1.0, 0.85, 0.7, 0.5, 0.35):
            for tile in (0, 1):
                s.add(Overlay(rho=norm_rho(rho), tile=tile, source_run=RUN_ID,
                              svg_url=f"/static/overlays/adaptive-{rho:.2f}-tile{tile}.svg"))
        s.commit()
    refresh_availability(engine)
    engine.dispose()
    if static_dir is not None:
        write_placeholder_images(out, static_dir)
    return out


def write_placeholder_images(db: Path, static_dir: Path) -> int:
    """Grey gradient placeholders at every frame's image URLs (needs Pillow)."""
    from PIL import Image, ImageDraw
    from sqlmodel import select

    engine = make_engine(db)
    n = 0
    with Session(engine) as s:
        for f in s.exec(select(Frame)).all():
            for url, size in ((f.image_url, (1024, 512)), (f.tile0_url, (448, 448)), (f.tile1_url, (448, 448)),
                              (f.thumb_url, (320, 160))):
                path = static_dir / url.removeprefix("/static/")
                path.parent.mkdir(parents=True, exist_ok=True)
                img = Image.linear_gradient("L").resize(size).convert("RGB")
                ImageDraw.Draw(img).text((8, 8), f"{f.id}\n(placeholder)", fill=(255, 255, 255))
                img.save(path)
                n += 1
    engine.dispose()
    return n


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=Path("demo/data/demo_fake.db"))
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--images", action="store_true", help="also write placeholder images (Pillow)")
    ap.add_argument("--static-dir", type=Path, default=Path("demo/data/static"))
    args = ap.parse_args(argv)
    out = build(args.out, n_frames=args.frames, seed=args.seed, static_dir=args.static_dir if args.images else None)
    print(f"wrote {out} ({args.frames} frames, run_id={RUN_ID})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
