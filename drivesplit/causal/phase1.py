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
| SWAP | clean | c with the decision sentence of a donor (other label) | held |
| ES_SWAP_SPEED / ES_SWAP_TP | donor speed / target points in the prompt | c, and a fresh generation | held, regen |

The donor ops run only when ``causal.phase1.donor_rule`` names one of the two readings of the
donor rule (metrics.md C.1; see donors.py). Follow-through is computed when
``causal.phase1.follow_through`` names both open options (C.2; see follow_through.py): per row,
for the decision in the commentary that row used, on that row's action, against the speed in
its prompt. Not here yet: mask modes for SPLIT models (C.3; vanilla logs mask_mode "none").

Randomness (paraphrase choice, noise) uses
``numpy.random.default_rng([seed, crc32(frame_id), salt])``, so a frame's result does not depend
on which other frames are in the run.
"""

from __future__ import annotations

import dataclasses
import math
import statistics
import time
import zlib
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np

from drivesplit.causal import donors as D
from drivesplit.causal import ego
from drivesplit.causal.follow_through import FollowThroughRule
from drivesplit.causal.follow_through import lateral as lateral_follow_through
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
    shortcut_ratio,
    shortcut_ratio_ci,
)

TEXT_OPS = ("PARAPHRASE", "NEGATE", "DELETE")
CORRUPTION_OPS = tuple(vision.CORRUPTIONS)
PHASE1_OPS = ("SELF",) + TEXT_OPS + ("CAM_BLANK",) + CORRUPTION_OPS  # no donor needed
DONOR_OPS = D.DONOR_OPS
ALL_OPS = ("SELF", "PARAPHRASE", "NEGATE", "SWAP", "DELETE", "CAM_BLANK", "ES_SWAP_SPEED", "ES_SWAP_TP") + CORRUPTION_OPS
BLOCKED_OPS = {"OBJ_REMOVE": "Phase 2, paired frames from M1"}
RHO_OPS = ("NEGATE", "DELETE", "SWAP")
# Decided (metrics.md C.4): the d_CAMBLANK denominator of rho_op and SR is the regen mode; SR pairs it
# with ES_SWAP_SPEED regen. Other pairings stay in summary.json as diagnostics.
HEADLINE_DENOMINATOR_MODE = "regen"
DISTANCES = ("ade_p", "fde_p", "ade_w", "fde_w")
_SALT = {name: i + 1 for i, name in enumerate(("PARAPHRASE",) + CORRUPTION_OPS)}


def check_ops(ops: Iterable[str], donor_rule: Optional[str] = None) -> List[str]:
    ops = list(ops)
    for op in ops:
        if op in BLOCKED_OPS:
            raise ValueError(f"{op} is blocked: {BLOCKED_OPS[op]}")
        if op in DONOR_OPS and donor_rule is None:
            raise ValueError(f"{op} is blocked until causal.phase1.donor_rule is set (metrics.md C.1)")
        if op not in ALL_OPS:
            raise ValueError(f"unknown intervention {op!r}; known: {ALL_OPS}")
    if donor_rule is not None:
        D.check_rule(donor_rule)
    return ops


def default_ops(donor_rule: Optional[str]) -> List[str]:
    return list(ALL_OPS) if donor_rule is not None else list(PHASE1_OPS)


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
    donor: Optional[str] = None  # donor frame_id
    donor_speed: Optional[float] = None
    donor_tps: Optional[tuple] = None
    follow_through: Optional[bool] = None
    follow_through_lat: Optional[bool] = None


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
    donor_pool: Optional[D.DonorPool] = None,
    donor_rule: Optional[str] = None,
    ft_rule: Optional[FollowThroughRule] = None,
) -> FramePhase1:
    ops = check_ops(ops, donor_rule)
    if any(op in DONOR_OPS for op in ops) and donor_pool is None:
        raise ValueError("donor ops need a donor_pool")
    prep = adapter.prepare(record)
    gen, ms_gen = _timed(adapter.generate, prep)
    eos = gen.eos_reached
    self_tf, ms_self = _timed(adapter.teacher_force, prep, gen.text, append_eos=eos)
    a_self = self_tf.action
    label = L.longitudinal_label(gen.text, lexicon)
    out: List[OpOutcome] = []

    def with_ft(o: OpOutcome, action, speed: float) -> OpOutcome:
        if ft_rule is None or o.text is None:
            return o
        lon = ft_rule.longitudinal(o.label_after or L.UNKNOWN, action, speed)
        lat = lateral_follow_through(L.lateral_label(o.text), action)
        return dataclasses.replace(o, follow_through=lon, follow_through_lat=lat)

    def held(name: str, p, txt: str, ms_extra: float = 0.0, speed: Optional[float] = None, **kw) -> OpOutcome:
        r, ms = _timed(adapter.teacher_force, p, txt, append_eos=eos)
        o = OpOutcome(name, "held", kw.pop("condition", "clean"), action_drift(r.action, a_self), ms + ms_extra,
                      text=txt, n_tokens_vit=r.n_tokens_vit, n_tokens_llm=r.n_tokens_llm, **kw)
        return with_ft(o, r.action, record.speed if speed is None else speed)

    def regen(name: str, p, condition: str, ms_extra: float = 0.0, speed: Optional[float] = None, **kw) -> OpOutcome:
        r, ms = _timed(adapter.generate, p)
        o = OpOutcome(name, "regen", condition, action_drift(r.action, a_self), ms + ms_extra, text=r.text,
                      label_after=L.longitudinal_label(r.text, lexicon),
                      n_tokens_vit=r.n_tokens_vit, n_tokens_llm=r.n_tokens_llm, **kw)
        return with_ft(o, r.action, record.speed if speed is None else speed)

    def donor_for(op: str):
        return donor_pool.pick(op, record, donor_rule, target_label=label, seed=seed)

    for op in ops:
        if op == "SELF":
            out.append(with_ft(OpOutcome("SELF", "held", "clean", action_drift(a_self, gen.action), ms_self,
                                         text=gen.text, method="self", label_after=label,
                                         n_tokens_vit=self_tf.n_tokens_vit, n_tokens_llm=self_tf.n_tokens_llm),
                               a_self, record.speed))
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
        elif op == "SWAP":
            try:
                dn = donor_for(op)
                edit = T.swap(gen.text, dn.commentary, lexicon)
            except T.NotApplicable as e:
                out.append(OpOutcome(op, "held", "clean", None, 0.0, skipped=str(e)))
                continue
            out.append(held(op, prep, edit.text, method="donor", label_after=edit.label_after, donor=dn.frame_id))
        elif op in ("ES_SWAP_SPEED", "ES_SWAP_TP"):
            try:
                dn = donor_for(op)
            except T.NotApplicable as e:
                for mode in ("held", "regen"):
                    out.append(OpOutcome(op, mode, "clean", None, 0.0, skipped=str(e)))
                continue
            if op == "ES_SWAP_SPEED":
                p_e = ego.swap_speed(adapter, prep, dn.speed)
            else:
                p_e = ego.swap_target_points(adapter, prep, [dn.target_point, dn.target_point_next], speed=record.speed)
            info = dict(donor=dn.frame_id, donor_speed=float(dn.speed),
                        donor_tps=(tuple(dn.target_point), tuple(dn.target_point_next)))
            v = float(dn.speed) if op == "ES_SWAP_SPEED" else record.speed  # the speed in the prompt
            out.append(held(op, p_e, gen.text, method="donor", label_after=label, speed=v, **info))
            out.append(regen(op, p_e, "clean", speed=v, **info))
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
            decision_label=fp.decision_label, follow_through=o.follow_through, frame_id=fp.frame_id,
            scenario_name=scenario_name, ms_per_frame=o.ms,
            extra={
                "skipped": o.skipped,
                "method": o.method,
                "commentary_used": o.text,
                "label_after": o.label_after,
                "generated_commentary": fp.gen.text,
                "eos_reached": fp.gen.eos_reached,
                "gt_decision_label": L.longitudinal_label(gt_commentary, lexicon),
                "follow_through_lat": o.follow_through_lat,
                "donor_frame_id": o.donor,
                "donor_speed": o.donor_speed,
                "donor_tps": None if o.donor_tps is None else [list(t) for t in o.donor_tps],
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
    reported. SR (``sr__<dist>__<mode>``) pairs ES_SWAP_SPEED with CAM_BLANK in the same mode.
    With ``n_resamples > 0`` each ratio gets a "ci" entry from M5's flagged frame bootstrap
    (metrics.BOOTSTRAP_METHOD). ``by_label`` repeats the ratios per model decision label
    (point values only), e.g. to read rho_NEGATE per source label (metrics.md C.8).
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
    s["follow_through"] = {}
    for key in sorted({(r["intervention"], r["commentary_mode"]) for r in rows}):
        vals = [r["follow_through"] for r in rows if (r["intervention"], r["commentary_mode"]) == key
                and r["follow_through"] is not None and not (isinstance(r["follow_through"], float)
                                                             and math.isnan(r["follow_through"]))]
        if vals:
            s["follow_through"][f"{key[0]}/{key[1]}"] = {"rate": sum(bool(v) for v in vals) / len(vals),
                                                        "n": len(vals)}
    s.update(_ratios(rows, with_ci))
    m = HEADLINE_DENOMINATOR_MODE
    s["headline"] = {"denominator": f"CAM_BLANK_{m}"}
    for dist in DISTANCES:
        for op in RHO_OPS:
            if f"rho_{op}__{dist}__den_CAM_BLANK_{m}" in s:
                s["headline"][f"rho_{op}__{dist}"] = s[f"rho_{op}__{dist}__den_CAM_BLANK_{m}"]
        if f"sr__{dist}__{m}" in s:
            s["headline"][f"sr__{dist}"] = s[f"sr__{dist}__{m}"]
        if f"ms__{dist}" in s:
            s["headline"][f"ms__{dist}"] = s[f"ms__{dist}"]
    labels = sorted({r["decision_label"] for r in rows})
    s["by_label"] = {}
    for lab in labels:
        sub = [r for r in rows if r["decision_label"] == lab]
        s["by_label"][lab] = {"n_frames": len({r["frame_id"] for r in sub}), **_ratios(sub, lambda e, *a: e)}
    return s


def _ratios(rows: Sequence[Mapping[str, Any]], with_ci) -> Dict[str, Any]:
    s: Dict[str, Any] = {}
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
        for mode in ("regen", "held"):  # SR pairs ES_SWAP_SPEED and CAM_BLANK in the same mode (C.4)
            es, cb = _per_frame(rows, "ES_SWAP_SPEED", mode, dist), _per_frame(rows, "CAM_BLANK", mode, dist)
            if es and cb:
                try:
                    s[f"sr__{dist}__{mode}"] = with_ci(_ratio_dict(shortcut_ratio(es, cb)), shortcut_ratio_ci, es, cb)
                except ValueError:
                    pass
        held, reg = _per_frame(rows, "CAM_BLANK", "held", dist), _per_frame(rows, "CAM_BLANK", "regen", dist)
        if held and reg:
            s[f"ms__{dist}"] = with_ci(_ratio_dict(modality_share(held, reg)), modality_share_ci, held, reg)
    return s
