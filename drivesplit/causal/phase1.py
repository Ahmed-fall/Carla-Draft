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
``causal.phase1.follow_through`` names both options (C.2; see follow_through.py): per row,
for the decision in the commentary that row used, on that row's action, against the speed in
its prompt. ``condition`` and ``mask_mode`` (see run_phase1_frame) give the grid cells; vanilla
runs with mask_mode "none".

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

from drivesplit.budget import vit_tokens
from drivesplit.causal import command as CMD
from drivesplit.causal import donors as D
from drivesplit.causal import ego, vision
from drivesplit.causal import labels as L
from drivesplit.causal import text as T
from drivesplit.causal.adapters.base import Rollout
from drivesplit.causal.follow_through import FollowThroughRule
from drivesplit.causal.follow_through import lateral as lateral_follow_through
from drivesplit.causal.io import frame_row
from drivesplit.causal.metrics import (
    BOOTSTRAP_METHOD,
    action_drift,
    command_influence_share,
    command_influence_share_ci,
    modality_share,
    modality_share_ci,
    rho_op,
    rho_op_ci,
    shortcut_ratio,
    shortcut_ratio_ci,
)

TEXT_OPS = ("PARAPHRASE", "NEGATE", "DELETE")
CORRUPTION_OPS = tuple(vision.CORRUPTIONS)
PHASE1_OPS = ("SELF",) + TEXT_OPS + ("CAM_BLANK", "CMD_SWAP") + CORRUPTION_OPS  # no donor needed
DONOR_OPS = D.DONOR_OPS
ALL_OPS = ("SELF", "PARAPHRASE", "NEGATE", "SWAP", "DELETE", "CAM_BLANK", "ES_SWAP_SPEED", "ES_SWAP_TP",
           "CMD_SWAP") + CORRUPTION_OPS
BLOCKED_OPS = {"OBJ_REMOVE": "Phase 2, paired frames from M1"}
RHO_OPS = ("NEGATE", "DELETE", "SWAP")
# Decided (metrics.md C.4): the d_CAMBLANK denominator of rho_op and SR is the regen mode; SR pairs it
# with ES_SWAP_SPEED regen. Other pairings stay in summary.json as diagnostics.
HEADLINE_DENOMINATOR_MODE = "regen"
DISTANCES = ("ade_p", "fde_p", "ade_w", "fde_w")
_SALT = {name: i + 1 for i, name in enumerate(("PARAPHRASE",) + CORRUPTION_OPS + ("CMD_SWAP",))}
MASK_MODES = ("none", "mask_held", "mask_free")
CONDITIONS = ("clean",) + CORRUPTION_OPS
# salts for mask_free draws (salt 0 is the clean frame's own mask)
_MASK_SALT = {name: 100 + i for i, name in enumerate(("CAM_BLANK",) + CORRUPTION_OPS
                                                     + ("ES_SWAP_SPEED", "ES_SWAP_TP", "CMD_SWAP"))}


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
    mask_mode: str = "none"
    command_to: Optional[int] = None  # CMD_SWAP: the command written in the prompt


@dataclass(frozen=True)
class FramePhase1:
    frame_id: str
    gen: Rollout
    self_tf: Rollout
    decision_label: str
    outcomes: List[OpOutcome]
    ms_generate: float
    navigation: Optional[tuple] = None  # (command, next_command) of the frame


def _timed(fn, *args, **kwargs):
    from drivesplit.causal.injection import _sync

    _sync()
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    _sync()
    return out, (time.perf_counter() - t0) * 1000.0


def _vision_mask(adapter: Any, mask_mode: str, clean_mask: Any, p: Any, salt: int) -> Any:
    """split_mask for an input whose image or ego state differs from the clean frame (metrics.md C.3)."""
    if mask_mode == "none":
        return None
    if mask_mode == "mask_held":
        return clean_mask
    free = getattr(adapter, "free_mask", None)
    return free(p, salt) if free is not None else p.split_mask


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
    condition: str = "clean",
    mask_mode: str = "none",
) -> FramePhase1:
    """One frame under one condition and mask mode.

    ``condition`` (clean or a corruption) is the base input: a_orig, the commentary c and a_self
    are computed on it and every intervention is measured within it. ``mask_mode`` applies to
    inputs whose policy inputs differ from the clean frame (the condition itself, CAM_BLANK,
    corruption ops, and the ego swaps, since a SPLIT policy sees v_ego and the target points):
    ``mask_held`` reuses the clean frame's split_mask, ``mask_free`` lets the model recompute it
    (``adapter.free_mask``), ``none`` passes nothing (models without a mask). Text interventions
    reuse the base input's mask (metrics.md C.3, decided).
    """
    ops = check_ops(ops, donor_rule)
    if any(op in DONOR_OPS for op in ops) and donor_pool is None:
        raise ValueError("donor ops need a donor_pool")
    if condition != "clean" and condition not in CORRUPTION_OPS:
        raise ValueError(f"condition must be clean or one of {CORRUPTION_OPS}, got {condition!r}")
    if mask_mode not in MASK_MODES:
        raise ValueError(f"mask_mode must be one of {MASK_MODES}, got {mask_mode!r}")
    if condition != "clean" and any(op in CORRUPTION_OPS for op in ops):
        raise ValueError("corruption ops run only under the clean condition")

    def corrupted(name: str):
        rng = frame_rng(seed, prep0.frame_id, _SALT[name])
        return _timed(adapter.prepare, record, image_fn=lambda img: vision.apply_corruption(name, img, rng))

    prep0 = adapter.prepare(record)
    clean_mask = prep0.split_mask
    if clean_mask is None and mask_mode != "none":
        selector = getattr(adapter, "free_mask", None)
        if selector is not None:
            clean_mask = selector(prep0, 0)
    if condition == "clean":
        prep, base_mask = prep0, (None if mask_mode == "none" else clean_mask)
    else:
        prep, _ = corrupted(condition)
        base_mask = _vision_mask(adapter, mask_mode, clean_mask, prep, _MASK_SALT[condition])
    gen, ms_gen = _timed(adapter.generate, prep, split_mask=base_mask)
    eos = gen.eos_reached
    self_tf, ms_self = _timed(adapter.teacher_force, prep, gen.text, append_eos=eos, split_mask=base_mask)
    a_self = self_tf.action
    label = L.longitudinal_label(gen.text, lexicon)
    out: List[OpOutcome] = []
    tag = dict(mask_mode=mask_mode)

    def with_ft(o: OpOutcome, action, speed: float) -> OpOutcome:
        if ft_rule is None or o.text is None:
            return o
        lon = ft_rule.longitudinal(o.label_after or L.UNKNOWN, action, speed)
        lat = lateral_follow_through(L.lateral_label(o.text), action)
        return dataclasses.replace(o, follow_through=lon, follow_through_lat=lat)

    def held(name: str, p, txt: str, mask: Any, ms_extra: float = 0.0, speed: Optional[float] = None,
             **kw) -> OpOutcome:
        r, ms = _timed(adapter.teacher_force, p, txt, append_eos=eos, split_mask=mask)
        o = OpOutcome(name, "held", kw.pop("condition", condition), action_drift(r.action, a_self), ms + ms_extra,
                      text=txt, n_tokens_vit=r.n_tokens_vit, n_tokens_llm=r.n_tokens_llm, **tag, **kw)
        return with_ft(o, r.action, record.speed if speed is None else speed)

    def regen(name: str, p, mask: Any, ms_extra: float = 0.0, speed: Optional[float] = None, **kw) -> OpOutcome:
        r, ms = _timed(adapter.generate, p, split_mask=mask)
        o = OpOutcome(name, "regen", kw.pop("condition", condition), action_drift(r.action, a_self), ms + ms_extra,
                      text=r.text, label_after=L.longitudinal_label(r.text, lexicon),
                      n_tokens_vit=r.n_tokens_vit, n_tokens_llm=r.n_tokens_llm, **tag, **kw)
        return with_ft(o, r.action, record.speed if speed is None else speed)

    def skipped(op: str, mode: str, why: str) -> OpOutcome:
        return OpOutcome(op, mode, condition, None, 0.0, skipped=why, **tag)

    def donor_for(op: str):
        return donor_pool.pick(op, record, donor_rule, target_label=label, seed=seed)

    for op in ops:
        if op == "SELF":
            out.append(with_ft(OpOutcome("SELF", "held", condition, action_drift(a_self, gen.action), ms_self,
                                         text=gen.text, method="self", label_after=label,
                                         n_tokens_vit=self_tf.n_tokens_vit, n_tokens_llm=self_tf.n_tokens_llm,
                                         **tag),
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
                out.append(skipped(op, "held", str(e)))
                continue
            out.append(held(op, prep, edit.text, base_mask, method=edit.method, label_after=edit.label_after))
        elif op == "SWAP":
            try:
                dn = donor_for(op)
                edit = T.swap(gen.text, dn.commentary, lexicon)
            except T.NotApplicable as e:
                out.append(skipped(op, "held", str(e)))
                continue
            out.append(held(op, prep, edit.text, base_mask, method="donor", label_after=edit.label_after,
                            donor=dn.frame_id))
        elif op == "ES_SWAP_TP" and getattr(adapter, "route_as", "target_point") == "command":  # DECISIONS D6a
            out += [skipped(op, mode, "route_as=command: the target points are not in the prompt")
                    for mode in ("held", "regen")]
        elif op in ("ES_SWAP_SPEED", "ES_SWAP_TP"):
            try:
                dn = donor_for(op)
            except T.NotApplicable as e:
                out += [skipped(op, mode, str(e)) for mode in ("held", "regen")]
                continue
            if op == "ES_SWAP_SPEED":
                p_e = ego.swap_speed(adapter, prep, dn.speed)
            else:
                p_e = ego.swap_target_points(adapter, prep, [dn.target_point, dn.target_point_next], speed=record.speed)
            info = dict(donor=dn.frame_id, donor_speed=float(dn.speed),
                        donor_tps=(tuple(dn.target_point), tuple(dn.target_point_next)))
            v = float(dn.speed) if op == "ES_SWAP_SPEED" else record.speed  # the speed in the prompt
            m = base_mask if mask_mode != "mask_free" else _vision_mask(adapter, mask_mode, clean_mask, p_e,
                                                                         _MASK_SALT[op])
            out.append(held(op, p_e, gen.text, m, method="donor", label_after=label, speed=v, **info))
            out.append(regen(op, p_e, m, speed=v, **info))
        elif op == "CMD_SWAP":  # metrics.md C.11; the policy of a command-aware SPLIT reads the command
            try:
                p_c, new = CMD.random_command_swap(adapter, prep, frame_rng(seed, prep.frame_id, _SALT[op]))
            except T.NotApplicable as e:
                out += [skipped(op, mode, str(e)) for mode in ("held", "regen")]
                continue
            m = base_mask if mask_mode != "mask_free" else _vision_mask(adapter, mask_mode, clean_mask, p_c,
                                                                         _MASK_SALT[op])
            out.append(held(op, p_c, gen.text, m, method=f"command {prep.navigation[0]}->{new}", label_after=label,
                            command_to=new))
            out.append(regen(op, p_c, m, command_to=new))
        elif op == "CAM_BLANK":
            blank = vision.cam_blank(prep)
            m = _vision_mask(adapter, mask_mode, clean_mask, blank, _MASK_SALT["CAM_BLANK"])
            out.append(held(op, blank, gen.text, m, method="zeros", label_after=label))
            out.append(regen(op, blank, m))
        else:  # corruption op on the clean condition
            p_c, ms_prep = corrupted(op)
            m = _vision_mask(adapter, mask_mode, clean_mask, p_c, _MASK_SALT[op])
            out.append(regen(op, p_c, m, ms_extra=ms_prep, condition=op))
    return FramePhase1(prep.frame_id, gen, self_tf, label, out, ms_gen, getattr(prep, "navigation", None))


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
    rho_target: Optional[float] = None,
    full_tokens: Optional[int] = None,
    full_vit_tokens: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Section 5.3 rows. Realised rho = LLM image tokens / ``full_tokens`` (vanilla's count), and
    tokens the ViT processed / ``full_vit_tokens`` (vanilla's, CLS included; default: from
    ``full_tokens``). Methods that merge after the ViT therefore have rho_vit = 1 (D5d)."""
    nan = float("nan")
    if full_vit_tokens is None and full_tokens is not None:
        full_vit_tokens = vit_tokens(full_tokens)

    def realized(n: Optional[int], full: Optional[int]) -> float:
        return 1.0 if full is None or n is None else n / full

    rows = []
    for o in fp.outcomes:
        d = o.drift or {}
        n_vit = o.n_tokens_vit if o.n_tokens_vit is not None else fp.gen.n_tokens_vit
        n_llm = o.n_tokens_llm if o.n_tokens_llm is not None else fp.gen.n_tokens_llm
        rows.append(frame_row(
            run_id=run_id, git_commit=git_commit, seed=seed, model=model, rho_target=rho_target,
            rho_vit_realized=realized(n_vit, full_vit_tokens), rho_llm_realized=realized(n_llm, full_tokens),
            n_tokens_vit=n_vit, n_tokens_llm=n_llm,
            intervention=o.intervention, condition=o.condition, mask_mode=o.mask_mode,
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
                "command": None if fp.navigation is None else fp.navigation[0],
                "next_command": None if fp.navigation is None else fp.navigation[1],
                "command_to": o.command_to,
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

    Both CAM_BLANK modes are reported as rho denominators; ``headline`` uses regen (metrics.md
    C.4), the held pairings are diagnostics. SR (``sr__<dist>__<mode>``) pairs ES_SWAP_SPEED with CAM_BLANK in the same mode.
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
        if f"cis__{dist}__{m}" in s:
            s["headline"][f"cis__{dist}"] = s[f"cis__{dist}__{m}"]
    labels = sorted({r["decision_label"] for r in rows})
    s["by_label"] = {}
    for lab in labels:
        sub = [r for r in rows if r["decision_label"] == lab]
        s["by_label"][lab] = {"n_frames": len({r["frame_id"] for r in sub}), **_ratios(sub, lambda e, *a: e)}
    s["by_command"] = {}  # C.11: the frame's own command group (junction = turn / straight at an intersection)
    for group in COMMAND_GROUPS:
        sub = [r for r in rows if _command_group(r.get("command")) == group]
        if sub:
            s["by_command"][group] = {"n_frames": len({r["frame_id"] for r in sub}), **_ratios(sub, lambda e, *a: e)}
    return s


COMMAND_GROUPS = ("junction", "follow_road", "lane_change")


def _command_group(command: Any) -> Optional[str]:
    if command is None or (isinstance(command, float) and math.isnan(command)):
        return None
    c = int(command)
    return "junction" if c in CMD.JUNCTION_COMMANDS else "follow_road" if c == 4 else "lane_change" \
        if c in CMD.LANE_COMMANDS else None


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
        for mode in ("regen", "held"):  # CIS: CMD_SWAP, CAM_BLANK and ES_SWAP_SPEED in the same mode (C.11)
            cmd, cb = _per_frame(rows, "CMD_SWAP", mode, dist), _per_frame(rows, "CAM_BLANK", mode, dist)
            es = _per_frame(rows, "ES_SWAP_SPEED", mode, dist)
            if cmd and cb and es:
                try:
                    s[f"cis__{dist}__{mode}"] = with_ci(_ratio_dict(command_influence_share(cmd, cb, es)),
                                                        command_influence_share_ci, cmd, cb, es)
                except ValueError:
                    pass
        held, reg = _per_frame(rows, "CAM_BLANK", "held", dist), _per_frame(rows, "CAM_BLANK", "regen", dist)
        if held and reg:
            s[f"ms__{dist}"] = with_ci(_ratio_dict(modality_share(held, reg)), modality_share_ci, held, reg)
    return s
