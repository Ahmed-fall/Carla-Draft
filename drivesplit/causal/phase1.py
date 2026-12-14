"""Phase 1: offline intervention audit of one model, frame by frame.

Per frame: ``generate`` on the clean input gives a_orig and the model's own commentary c;
``teacher_force(c)`` gives the reference a_self. Every intervention is then measured as
d_op = D(a_op, a_self) (handoff Section 5.2), separately for ADE/FDE on q_p and q_w.

| op | input | commentary | mode |
|---|---|---|---|
| SELF | clean | c (d is measured against a_orig: the injection residual) | held |
| PARAPHRASE / NEGATE / DELETE | clean | edited c | held |
| CAM_BLANK | tiles = 0 | c, and a fresh generation | held, regen |
| NOISE_30/50, FOG_0.3/0.7, DARK | corrupted image | fresh generation | regen |

Not here yet: SWAP, ES_SWAP_SPEED, ES_SWAP_TP (donor rule open, metrics.md C.1),
follow-through (C.2), mask modes for SPLIT models (C.3; vanilla logs mask_mode "none").

Randomness (paraphrase choice, noise) uses
``numpy.random.default_rng([seed, crc32(frame_id), salt])``, so a frame's result does not depend
on which other frames are in the run.
"""

from __future__ import annotations

import math
import statistics
import time
import zlib
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np

from drivesplit.causal import labels as L
from drivesplit.causal import text as T
from drivesplit.causal import vision
from drivesplit.causal.adapters.base import Rollout
from drivesplit.causal.io import frame_row
from drivesplit.causal.metrics import (
    BOOTSTRAP_METHOD,
    action_drift,
    modality_share,
    modality_share_ci,
    rho_op,
    rho_op_ci,
)

TEXT_OPS = ("PARAPHRASE", "NEGATE", "DELETE")
CORRUPTION_OPS = tuple(vision.CORRUPTIONS)
PHASE1_OPS = ("SELF",) + TEXT_OPS + ("CAM_BLANK",) + CORRUPTION_OPS
BLOCKED_OPS = {
    "SWAP": "needs the donor rule (metrics.md C.1)",
    "ES_SWAP_SPEED": "needs the donor rule (metrics.md C.1)",
    "ES_SWAP_TP": "needs the donor rule (metrics.md C.1)",
    "OBJ_REMOVE": "Phase 2, paired frames from M1",
}
RHO_OPS = ("NEGATE", "DELETE", "SWAP")
DISTANCES = ("ade_p", "fde_p", "ade_w", "fde_w")
_SALT = {name: i + 1 for i, name in enumerate(("PARAPHRASE",) + CORRUPTION_OPS)}


def check_ops(ops: Iterable[str]) -> List[str]:
    ops = list(ops)
    for op in ops:
        if op in BLOCKED_OPS:
            raise ValueError(f"{op} is blocked: {BLOCKED_OPS[op]}")
        if op not in PHASE1_OPS:
            raise ValueError(f"unknown intervention {op!r}; known: {PHASE1_OPS}")
    return ops


def frame_rng(seed: int, frame_id: str, salt: int) -> np.random.Generator:
    return np.random.default_rng([int(seed), zlib.crc32(frame_id.encode("utf-8")), int(salt)])


@dataclass(frozen=True)
class OpOutcome:
    intervention: str
    commentary_mode: str  # held | regen
    condition: str  # clean, or the corruption name
    drift: Optional[Dict[str, float]]  # None when skipped
    ms: float
    text: Optional[str] = None  # commentary fed (held) or generated (regen)
    method: Optional[str] = None
    label_after: Optional[str] = None
    skipped: Optional[str] = None
    n_tokens_vit: Optional[int] = None
    n_tokens_llm: Optional[int] = None


@dataclass(frozen=True)
class FramePhase1:
    frame_id: str
    gen: Rollout
    self_tf: Rollout
    decision_label: str
    outcomes: List[OpOutcome]
    ms_generate: float


def _timed(fn, *args, **kwargs):
    from drivesplit.causal.injection import _sync

    _sync()
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    _sync()
    return out, (time.perf_counter() - t0) * 1000.0


def run_phase1_frame(
    adapter: Any,
    record: Any,
    *,
    ops: Sequence[str],
    seed: int,
    lexicon: L.Lexicon,
    bank: T.TemplateBank,
) -> FramePhase1:
    ops = check_ops(ops)
    prep = adapter.prepare(record)
    gen, ms_gen = _timed(adapter.generate, prep)
    eos = gen.eos_reached
    self_tf, ms_self = _timed(adapter.teacher_force, prep, gen.text, append_eos=eos)
    a_self = self_tf.action
    label = L.longitudinal_label(gen.text, lexicon)
    out: List[OpOutcome] = []

    def held(name: str, p, txt: str, ms_extra: float = 0.0, **kw) -> OpOutcome:
        r, ms = _timed(adapter.teacher_force, p, txt, append_eos=eos)
        return OpOutcome(name, "held", kw.pop("condition", "clean"), action_drift(r.action, a_self), ms + ms_extra,
                         text=txt, n_tokens_vit=r.n_tokens_vit, n_tokens_llm=r.n_tokens_llm, **kw)

    def regen(name: str, p, condition: str, ms_extra: float = 0.0) -> OpOutcome:
        r, ms = _timed(adapter.generate, p)
        return OpOutcome(name, "regen", condition, action_drift(r.action, a_self), ms + ms_extra, text=r.text,
                         label_after=L.longitudinal_label(r.text, lexicon),
                         n_tokens_vit=r.n_tokens_vit, n_tokens_llm=r.n_tokens_llm)

    for op in ops:
        if op == "SELF":
            out.append(OpOutcome("SELF", "held", "clean", action_drift(a_self, gen.action), ms_self, text=gen.text,
                                 method="self", label_after=label,
                                 n_tokens_vit=self_tf.n_tokens_vit, n_tokens_llm=self_tf.n_tokens_llm))
        elif op in TEXT_OPS:
            try:
                if op == "PARAPHRASE":
                    edit = T.paraphrase(gen.text, frame_rng(seed, prep.frame_id, _SALT[op]), bank, lexicon)
                elif op == "NEGATE":
                    edit = T.negate(gen.text, lexicon)
                else:
                    edit = T.delete(gen.text, lexicon)
            except T.NotApplicable as e:
                out.append(OpOutcome(op, "held", "clean", None, 0.0, skipped=str(e)))
                continue
            out.append(held(op, prep, edit.text, method=edit.method, label_after=edit.label_after))
        elif op == "CAM_BLANK":
            blank = vision.cam_blank(prep)
            out.append(held(op, blank, gen.text, method="zeros", label_after=label))
            out.append(regen(op, blank, "clean"))
        else:  # corruption
            rng = frame_rng(seed, prep.frame_id, _SALT[op])
            p_c, ms_prep = _timed(adapter.prepare, record, image_fn=lambda img, rng=rng, op=op: vision.apply_corruption(op, img, rng))
            out.append(regen(op, p_c, op, ms_extra=ms_prep))
    return FramePhase1(prep.frame_id, gen, self_tf, label, out, ms_gen)


def phase1_rows(
    fp: FramePhase1,
    *,
    run_id: str,
    git_commit: str,
    seed: int,
    model: str,
    scenario_name: str,
    gt_commentary: str,
    lexicon: L.Lexicon,
) -> List[Dict[str, Any]]:
    nan = float("nan")
    rows = []
    for o in fp.outcomes:
        d = o.drift or {}
        rows.append(frame_row(
            run_id=run_id, git_commit=git_commit, seed=seed, model=model, rho_target=None,
            rho_vit_realized=1.0, rho_llm_realized=1.0,
            n_tokens_vit=o.n_tokens_vit if o.n_tokens_vit is not None else fp.gen.n_tokens_vit,
            n_tokens_llm=o.n_tokens_llm if o.n_tokens_llm is not None else fp.gen.n_tokens_llm,
            intervention=o.intervention, condition=o.condition, mask_mode="none",
            commentary_mode=o.commentary_mode,
            ade_p=d.get("ade_p", nan), fde_p=d.get("fde_p", nan), ade_w=d.get("ade_w", nan), fde_w=d.get("fde_w", nan),
            decision_label=fp.decision_label, follow_through=None, frame_id=fp.frame_id,
            scenario_name=scenario_name, ms_per_frame=o.ms,
            extra={
                "skipped": o.skipped,
                "method": o.method,
                "commentary_used": o.text,
                "label_after": o.label_after,
                "generated_commentary": fp.gen.text,
                "eos_reached": fp.gen.eos_reached,
                "gt_decision_label": L.longitudinal_label(gt_commentary, lexicon),
            },
        ))
    return rows


def _per_frame(rows: Iterable[Mapping[str, Any]], intervention: str, mode: str, dist: str) -> Dict[str, float]:
    return {
        r["frame_id"]: float(r[dist])
        for r in rows
        if r["intervention"] == intervention and r["commentary_mode"] == mode and not r.get("skipped")
        and not math.isnan(float(r[dist]))
    }


def _ratio_dict(res) -> Dict[str, Any]:
    return {"value": res.value, "log2": res.log2, "numerator": res.numerator, "denominator": res.denominator,
            "n": res.n, "dropped": res.frames_dropped, "flagged": res.flagged}


def summarize(rows: Sequence[Mapping[str, Any]], *, n_resamples: int = 0, seed: int = 42,
              confidence: float = 0.95) -> Dict[str, Any]:
    """Medians per intervention/mode, rho_op against both CAM_BLANK modes, and MS.

    Which CAM_BLANK mode is the rho denominator is still open (metrics.md C.4), so both are
    reported. SR needs ES_SWAP_SPEED and is added once the donor rule is settled.
    With ``n_resamples > 0`` each ratio gets a "ci" entry from M5's flagged frame bootstrap
    (metrics.BOOTSTRAP_METHOD).
    """
    rows = list(rows)
    s: Dict[str, Any] = {"n_frames": len({r["frame_id"] for r in rows}), "medians": {}, "skipped": {}}
    if n_resamples > 0:
        s["bootstrap"] = {"method": BOOTSTRAP_METHOD, "n_resamples": n_resamples, "confidence": confidence,
                          "seed": seed}

    def with_ci(entry: Dict[str, Any], ci_fn, *inputs) -> Dict[str, Any]:
        if n_resamples > 0:
            entry["ci"] = ci_fn(*inputs, n_resamples=n_resamples, confidence=confidence, seed=seed).as_dict()
        return entry

    for key in sorted({(r["intervention"], r["commentary_mode"]) for r in rows}):
        name = f"{key[0]}/{key[1]}"
        s["medians"][name] = {}
        for dist in DISTANCES:
            vals = list(_per_frame(rows, key[0], key[1], dist).values())
            s["medians"][name][dist] = statistics.median(vals) if vals else float("nan")
        s["skipped"][name] = sum(1 for r in rows if (r["intervention"], r["commentary_mode"]) == key and r.get("skipped"))
    present = {r["intervention"] for r in rows}
    for dist in DISTANCES:
        para = _per_frame(rows, "PARAPHRASE", "held", dist)
        for mode in ("regen", "held"):
            cb = _per_frame(rows, "CAM_BLANK", mode, dist)
            for op in RHO_OPS:
                if op not in present or not para or not cb:
                    continue
                d_op = _per_frame(rows, op, "held", dist)
                try:
                    s[f"rho_{op}__{dist}__den_CAM_BLANK_{mode}"] = with_ci(
                        _ratio_dict(rho_op(d_op, para, cb)), rho_op_ci, d_op, para, cb)
                except ValueError:
                    pass
        held, reg = _per_frame(rows, "CAM_BLANK", "held", dist), _per_frame(rows, "CAM_BLANK", "regen", dist)
        if held and reg:
            s[f"ms__{dist}"] = with_ci(_ratio_dict(modality_share(held, reg)), modality_share_ci, held, reg)
    return s
