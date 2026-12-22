#!/usr/bin/env python3
"""Build demo.db from the workstation hand-off (2026-12-22) instead of a new GPU run (issue #19).

The hand-off folder (``drivesplit_handoff`` on Drive) already holds real SimLingo results for every
demo method and budget, so the demo does not need ``precompute.py`` to run again:

* ``m4_smoke/<method>_rho<rho>_s<seed>/frames.parquet``: M4's offline audit on the 20 junction frames
  of ``data/index/m6/m6_junction_20.csv`` (commit 81b3ff2, bf16, seed 42): vanilla at rho 1 and
  random_split / apt / lofi / tome at 0.70 / 0.50 / 0.35. Each frame was run with its own command and
  with the two other junction commands (held and regenerated commentary); every row has SimLingo's
  path (20 points) and speed waypoints (10 points), the wall-clock ms, the LLM token count and the
  realised budget. ``m4_smoke/summary.json`` has the per-cell aggregates.
* ``m5_phase1_vanilla_bf16_s42_*/summary.json``: M5's Phase-1 audit of vanilla on 100 phase-0 frames
  (SR_speed, CIS, rho_NEGATE with 95 % CIs).
* ``experiment_log.csv``: M6's 10K-frame stage profile (run aefd3794).

What goes where:

* frames: the 20 junction frames (metadata from the M6 index: scenario, route, frame, command, next
  command, speed; ``label`` is M6's ``hazard_type``). Not recorded by these runs, so left empty:
  target points, route points, GT commentary.
* predictions: per frame x (method, rho), the row with the frame's own command and regenerated
  commentary. Drift vs vanilla is recomputed from the stored paths and checked against M4's numbers.
  M4's audit does not keep the commentary text or the merge mask: ``commentary`` is "" and
  ``merged_mask`` is null. ViT tokens are 2050 (all these methods merge after the ViT).
* interventions: ``CMD_SWAP_<c>``, the frame run with junction command c instead of its own (two per
  frame), held and regen. M4 keeps
  only the end point of these rows, so ``path`` / ``speed_wps`` are null; the drift is M4's, against
  vanilla's own-command action on the same frame (M5's interventions measure against a_self).
* metrics: one row per (method, rho): ADE / FDE vs vanilla and budget error from M4 (mean over the
  seeds that ran); vanilla's SR_speed, CIS and rho_NEGATE from M5 (with M5's bootstrap CIs).
* profile: M6's stage timings. drivesplit stays "coming soon" (no FU-3 run yet).

Every row points to a ``runs`` row (m4_smoke, the M5 run, M6's run, and this import with the
checkout's commit). Re-running gives the same rows.

    python demo/backend/import_handoff.py --handoff ~/Downloads/drivesplit_handoff --out demo/data/demo.db
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sqlmodel import Session, SQLModel  # noqa: E402

from app.db import init_db, make_engine, refresh_availability  # noqa: E402
from app.models import (  # noqa: E402
    Frame,
    Intervention,
    Metric,
    Prediction,
    Profile,
    Run,
    frame_slug,
    norm_rho,
    static_urls,
)

DEMO_CELLS = (("vanilla", 1.0),) + tuple((m, r) for m in ("random_split", "apt", "lofi", "tome")
                                         for r in (0.7, 0.5, 0.35))
SEED = 42
N_TOKENS_VIT_POST = 2050  # SimLingo's ViT sees 2 tiles x 1025 tokens; these methods merge after it
COMMAND_NAMES = {1: "left", 2: "right", 3: "straight", 4: "follow the road", 5: "lane change left",
                 6: "lane change right"}
M6_PROFILE_RUN = "aefd3794eff84fd691876be91e36a90e"
IMPORT_RUN = "demo_import_handoff_20261222"


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True,
                             timeout=5)
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def cell_dir(handoff: Path, method: str, rho: float, seed: int = SEED) -> Path:
    tag = "1" if rho == 1.0 else f"{rho:g}"
    return handoff / "m4_smoke" / f"{method}_rho{tag}_s{seed}"


def points(raw: Any) -> List[List[float]]:
    arr = json.loads(raw) if isinstance(raw, str) else raw
    return [[round(float(x), 5), round(float(y), 5)] for x, y in arr]


def ade_fde(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> Tuple[float, float]:
    d = np.linalg.norm(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64), axis=1)
    return float(d.mean()), float(d[-1])


def drift(p: Dict[str, Any], ref: Dict[str, Any]) -> Dict[str, float]:
    ade_p, fde_p = ade_fde(p["path"], ref["path"])
    ade_w, fde_w = ade_fde(p["speed_wps"], ref["speed_wps"])
    return {"ade_p": ade_p, "fde_p": fde_p, "ade_w": ade_w, "fde_w": fde_w}


def load_cell(handoff: Path, method: str, rho: float) -> pd.DataFrame:
    path = cell_dir(handoff, method, rho) / "frames.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"missing M4 cell {path}")
    df = pd.read_parquet(path)
    bad = df[df.skip_reason.notna()]
    if len(bad):
        raise ValueError(f"{path}: {len(bad)} skipped rows")
    return df


def own_rows(df: pd.DataFrame) -> pd.DataFrame:
    own = df[(df.run_command == df.command) & (df.commentary_mode == "regen")]
    if own.frame_id.duplicated().any():
        raise ValueError("more than one own-command regen row per frame")
    return own.set_index("frame_id")


def frame_rows(index_csv: Path, frame_ids: Sequence[str], run_id: str) -> List[Frame]:
    idx = pd.read_csv(index_csv, dtype={"sample_id": str}).set_index("sample_id")
    out = []
    for sid in frame_ids:
        r = idx.loc[sid]
        route = str(r.route_id).rstrip("/").split("/")[-1]
        fid = frame_slug(sid)
        out.append(Frame(id=fid, frame_key=sid, scenario=str(r.scenario), route=route, frame=int(r.frame_id),
                         **static_urls(fid), speed=round(float(r.ego_speed), 4), command=int(r.command),
                         next_command=None if pd.isna(r.next_command) else int(r.next_command),
                         target_points=[], route_points=[], gt_commentary="",
                         label=str(r.hazard_type) if not pd.isna(r.hazard_type) else "", run_id=run_id))
    return out


def m4_metric(summary: Dict[str, Any], method: str, rho: float) -> Optional[Dict[str, Any]]:
    cells = [c for c in summary["cells"] if c["method"] == method and math.isclose(float(c["rho_target"]), rho)]
    if not cells:
        return None
    mean = lambda k: float(np.mean([c[k] for c in cells]))  # noqa: E731
    return {"ade_p": mean("ade_p"), "fde_p": mean("fde_p"), "n_frames": int(cells[0]["n_frames"]),
            "seeds": sorted(int(c["seed"]) for c in cells), "budget_error": mean("budget_error"),
            "flagged": any(bool(c.get("csi_ci", {}).get("flagged", False)) for c in cells)}


def m5_vanilla(handoff: Path) -> Tuple[str, Dict[str, Any]]:
    runs = sorted(handoff.glob("m5_phase1_vanilla_*/summary.json"))
    if not runs:
        raise FileNotFoundError("no m5_phase1_vanilla_*/summary.json in the hand-off")
    s = json.loads(runs[-1].read_text())

    def v(key):
        e = s[key]
        return float(e["value"]), [float(e["ci"]["low"]), float(e["ci"]["high"])], bool(e.get("flagged", False))

    sr, sr_ci, f1 = v("sr__ade_p__regen")
    cis, cis_ci, f2 = v("cis__ade_p__regen")
    neg, neg_ci, f3 = v("rho_NEGATE__ade_p__den_CAM_BLANK_regen")
    return s["run_id"], {"git_commit": s.get("git_commit", "unknown"), "sr_speed": sr, "cis": cis, "rho_negate": neg,
                         "ci95": {"ade_p": [0.0, 0.0], "sr_speed": sr_ci, "cis": cis_ci, "rho_negate": neg_ci},
                         "n_frames": int(s["n_frames"]), "flagged": f1 or f2 or f3,
                         "params": {k: s.get(k) for k in ("dtype", "route_as", "donor_rule", "seed", "model")}}


def m6_profile(log_csv: Path) -> Dict[str, Any]:
    log = pd.read_csv(log_csv, dtype=str)
    row = log[log.run_id == M6_PROFILE_RUN]
    if row.empty:
        raise ValueError(f"run {M6_PROFILE_RUN} not in {log_csv}")
    r = row.iloc[0]
    return {"vit_ms": float(r.t_vit_ms), "prefill_ms": float(r.t_prefill_ms), "decode_ms": float(r.t_decode_ms),
            "action_ms": float(r.action_llm_latency_ms), "total_ms": float(r.ms_per_frame),
            "params": {"n_frames": int(float(r.number_of_frames)), "gpu": r.gpu_name, "precision": r.precision,
                       "simlingo_commit": r.simlingo_commit, "timestamp_utc": r.timestamp_utc}}


def build(handoff: Path, out: Path, *, index_csv: Path, commit: Optional[str] = None) -> Dict[str, int]:
    handoff = Path(handoff).expanduser()
    summary = json.loads((handoff / "m4_smoke" / "summary.json").read_text())
    cells = {(m, r): load_cell(handoff, m, r) for m, r in DEMO_CELLS}
    vanilla = own_rows(cells[("vanilla", 1.0)])
    frame_ids = sorted(vanilla.index)
    m5_run, m5 = m5_vanilla(handoff)
    prof = m6_profile(handoff / "experiment_log.csv")

    for p in (out, Path(f"{out}-wal"), Path(f"{out}-shm")):
        p.unlink(missing_ok=True)
    engine = make_engine(out)
    SQLModel.metadata.create_all(engine)
    init_db(engine)
    counts = {"frames": 0, "predictions": 0, "interventions": 0, "metrics": 0}
    with Session(engine) as s:
        s.add(Run(run_id=IMPORT_RUN, git_commit=commit or git_commit(), source="import:drivesplit_handoff",
                  params={"handoff": "drivesplit_handoff (Drive, 2026-12-22)", "index": str(index_csv.name)}))
        s.add(Run(run_id="m4_smoke", git_commit=str(summary.get("git_commit", "unknown")), source="import:m4_smoke",
                  params={"phase": summary.get("phase"), "frames_csv": "data/index/m6/m6_junction_20.csv",
                          "dtype": "bf16", "seed_for_demo_rows": SEED}))
        s.add(Run(run_id=m5_run, git_commit=m5["git_commit"], source=f"import:{m5_run}/summary.json",
                  params=m5["params"]))
        s.add(Run(run_id=M6_PROFILE_RUN, git_commit="unknown", source="import:experiment_log.csv",
                  params=prof["params"]))
        s.flush()
        for f in frame_rows(index_csv, frame_ids, IMPORT_RUN):
            s.add(f)
            counts["frames"] += 1
        s.flush()

        for (method, rho), df in cells.items():
            own = own_rows(df)
            if sorted(own.index) != frame_ids:
                raise ValueError(f"{method} rho={rho}: frames differ from vanilla")
            for sid in frame_ids:
                r, v = own.loc[sid], vanilla.loc[sid]
                pred = {"path": points(r.q_p), "speed_wps": points(r.q_w)}
                d = drift(pred, {"path": points(v.q_p), "speed_wps": points(v.q_w)})
                for k in ("ade_p", "fde_p", "ade_w", "fde_w"):  # agree with M4's own drift numbers
                    if abs(d[k] - float(r[k])) > 1e-3:
                        raise ValueError(f"{method} rho={rho} {sid}: {k} {d[k]} vs M4 {r[k]}")
                s.add(Prediction(frame_id=frame_slug(sid), method=method, rho=norm_rho(rho), commentary="",
                                 merged_mask=[False] * 128 if method == "vanilla" else None,
                                 n_tokens_llm=int(r.n_tokens_llm),
                                 n_tokens_vit=N_TOKENS_VIT_POST, rho_realized=round(float(r.rho_llm_realized), 6),
                                 ms_per_frame=round(float(r.ms), 2), source="m4_smoke", run_id="m4_smoke",
                                 **pred, **{k: round(x, 6) for k, x in d.items()}))
                counts["predictions"] += 1
                swaps = df[(df.frame_id == sid) & (df.run_command != df.command)]
                for _, w in swaps.sort_values(["run_command", "commentary_mode"]).iterrows():
                    old, new = int(w.command), int(w.run_command)
                    s.add(Intervention(
                        frame_id=frame_slug(sid), method=method, rho=norm_rho(rho), op=f"CMD_SWAP_{new}",
                        mode=str(w.commentary_mode) if str(w.commentary_mode) in ("held", "regen") else "regen",
                        input_change=f"navigation command {COMMAND_NAMES.get(old, old)} ({old}) -> "
                                     f"{COMMAND_NAMES.get(new, new)} ({new})",
                        commentary_after=None, path=None, speed_wps=None, skipped=None, run_id="m4_smoke",
                        **{k: round(float(w[k]), 6) for k in ("ade_p", "fde_p", "ade_w", "fde_w")}))
                    counts["interventions"] += 1

        for method, rho in DEMO_CELLS:
            m = m4_metric(summary, method, rho)
            if method == "vanilla":
                s.add(Metric(method="vanilla", rho=1.0, ade_p=0.0, fde_p=0.0, sr_speed=m5["sr_speed"], cis=m5["cis"],
                             rho_negate=m5["rho_negate"], flagged=m5["flagged"], n_frames=m5["n_frames"],
                             ci95=m5["ci95"], status="done", source_run=m5_run))
            elif m is None:
                s.add(Metric(method=method, rho=norm_rho(rho), status="pending", source_run=None))
            else:
                s.add(Metric(method=method, rho=norm_rho(rho), ade_p=round(m["ade_p"], 6), fde_p=round(m["fde_p"], 6),
                             flagged=m["flagged"], n_frames=m["n_frames"], ci95=None, status="done",
                             source_run="m4_smoke"))
            counts["metrics"] += 1
        s.add(Profile(vit_ms=prof["vit_ms"], prefill_ms=prof["prefill_ms"], decode_ms=prof["decode_ms"],
                      action_ms=prof["action_ms"], total_ms=prof["total_ms"], source_run=M6_PROFILE_RUN))
        s.commit()
    refresh_availability(engine)
    engine.dispose()
    return counts


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="demo.db from the 2026-12-22 workstation hand-off (issue #19)")
    ap.add_argument("--handoff", type=Path, required=True, help="the drivesplit_handoff folder from Drive")
    ap.add_argument("--out", type=Path, default=Path("demo/data/demo.db"))
    ap.add_argument("--index", type=Path, default=REPO / "data" / "index" / "m6" / "m6_junction_20.csv")
    ap.add_argument("--git-commit", default=None, help="record this commit for the import run (default: HEAD)")
    args = ap.parse_args(argv)
    counts = build(args.handoff, args.out, index_csv=args.index, commit=args.git_commit)
    print(f"wrote {args.out}: {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
