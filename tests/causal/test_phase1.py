"""Phase-1 per-frame audit (drivesplit/causal/phase1.py) with a pure-Python fake model."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from drivesplit.causal import labels as L
from drivesplit.causal import phase1 as P
from drivesplit.causal import text as T
from drivesplit.causal.adapters.base import Prepared, Rollout
from drivesplit.causal.data import FrameRecord
from drivesplit.causal.io import FRAME_FIELDS
from drivesplit.causal.types import Action

SUB = {
    "remain_stopped": ["Remain stopped", "Stay put"],
    "stop_now": ["Stop now"],
    "maintain_speed": ["Maintain your current speed"],
    "maintain_reduced_speed": ["Maintain the reduced speed", "Do not accelerate"],
    "accelerate": ["Accelerate", "Speed up"],
    "decelerate": ["Decelerate", "Slow down"],
}
AUG = {"Follow the route. Accelerate to reach the speed limit.": ["Follow the route. Speed up to reach the speed limit."]}
GEN_TEXT = "Follow the route. Accelerate to reach the speed limit."


def _action(shift_p: float, shift_w: float) -> Action:
    q_p = np.stack([np.arange(1, 21, dtype=float), np.full(20, shift_p)], axis=1)
    q_w = np.stack([np.arange(1, 11, dtype=float) * 0.5, np.full(10, shift_w)], axis=1)
    return Action(q_p=q_p, q_w=q_w)


class FakeAdapter:
    """Action depends on the image mean and on the commentary length; fully deterministic."""

    name = "fake"

    def __init__(self, gen_text: str = GEN_TEXT, eos: bool = True):
        self.gen_text, self.eos = gen_text, eos
        self.calls = []

    def prepare(self, sample, *, image_fn=None):
        img = np.full((4, 6, 3), 100, np.uint8)
        if image_fn is not None:
            img = image_fn(img)
        px = torch.tensor(img, dtype=torch.float32).permute(2, 0, 1)[None, None, None] / 255.0
        return Prepared(sample.frame_id, px, torch.tensor([[1]]), [{}], "q", round(sample.speed, 1),
                        np.zeros((2, 2)))

    def _roll(self, prep, text, eos):
        img = float(prep.pixel_values.mean())
        return Rollout(action=_action(img, len(text) / 100.0), text=text, token_ids=tuple(range(len(text))),
                       eos_reached=eos, n_tokens_vit=512, n_tokens_llm=512)

    def generate(self, prep, *, rho=None, split_mask=None):
        self.calls.append(("generate", None))
        return self._roll(prep, self.gen_text, self.eos)

    def teacher_force(self, prep, commentary=None, *, token_ids=None, append_eos=True, rho=None, split_mask=None):
        self.calls.append(("teacher_force", commentary, append_eos))
        return self._roll(prep, commentary, append_eos)


def _rec(i=0, commentary=GEN_TEXT):
    return FrameRecord(frame_id=f"S/R/{i:04d}", scenario="S", route="R", frame=i, rgb_path=Path("x.jpg"),
                       speed=4.0, target_point=(10.0, 0.0), target_point_next=(20.0, 0.0), command=4,
                       commentary=commentary, commentary_template="t", decision_lon="stop",
                       decision_lat="straight")


@pytest.fixture()
def ctx():
    return dict(lexicon=L.Lexicon.from_subsentences(SUB), bank=T.TemplateBank(AUG))


def _by(fp, intervention, mode):
    out = [o for o in fp.outcomes if o.intervention == intervention and o.commentary_mode == mode]
    assert len(out) == 1, (intervention, mode, fp.outcomes)
    return out[0]


def test_default_ops_and_blocked_ops():
    assert P.PHASE1_OPS == ("SELF", "PARAPHRASE", "NEGATE", "DELETE", "CAM_BLANK", "CMD_SWAP",
                            "NOISE_30", "NOISE_50", "FOG_0.3", "FOG_0.7", "DARK")
    assert set(P.DONOR_OPS) == {"SWAP", "ES_SWAP_SPEED", "ES_SWAP_TP"} and "OBJ_REMOVE" in P.BLOCKED_OPS
    with pytest.raises(ValueError, match="blocked"):
        P.check_ops(["NEGATE", "SWAP"])
    with pytest.raises(ValueError, match="unknown"):
        P.check_ops(["BLUR"])


def test_frame_outcomes_and_reference(ctx):
    ad = FakeAdapter()
    fp = P.run_phase1_frame(ad, _rec(), ops=P.PHASE1_OPS, seed=42, **ctx)
    assert fp.decision_label == "accel"
    # SELF: a_self against a_orig (the injection residual) is 0 for this fake
    assert _by(fp, "SELF", "held").drift["ade_p"] == 0.0
    # every other d is measured against a_self
    neg = _by(fp, "NEGATE", "held")
    assert neg.text == "Follow the route. Do not accelerate to reach the speed limit."
    expected_w = abs(len(neg.text) - len(GEN_TEXT)) / 100.0
    assert neg.drift["ade_w"] == pytest.approx(expected_w)
    assert neg.drift["ade_p"] == 0.0
    para = _by(fp, "PARAPHRASE", "held")
    assert para.text == "Follow the route. Speed up to reach the speed limit." and para.method == "template"
    dele = _by(fp, "DELETE", "held")
    assert dele.text == "" and dele.drift["ade_w"] == pytest.approx(len(GEN_TEXT) / 100.0)
    # CAM_BLANK: both modes; held keeps the original commentary
    cb_held, cb_regen = _by(fp, "CAM_BLANK", "held"), _by(fp, "CAM_BLANK", "regen")
    assert cb_held.drift["ade_p"] == pytest.approx(100 / 255.0, rel=1e-5)
    assert cb_held.drift["ade_w"] == 0.0
    assert cb_regen.text == GEN_TEXT
    # corruptions are regen only and change the image
    for name in ("NOISE_30", "NOISE_50", "FOG_0.3", "FOG_0.7", "DARK"):
        o = _by(fp, name, "regen")
        assert o.condition == name and o.drift["ade_p"] > 0
    assert _by(fp, "NEGATE", "held").condition == "clean"


def test_noise_is_reproducible_per_frame_and_seed(ctx):
    a = P.run_phase1_frame(FakeAdapter(), _rec(3), ops=["NOISE_30"], seed=42, **ctx)
    b = P.run_phase1_frame(FakeAdapter(), _rec(3), ops=["NOISE_30"], seed=42, **ctx)
    c = P.run_phase1_frame(FakeAdapter(), _rec(3), ops=["NOISE_30"], seed=43, **ctx)
    da, db, dc = (_by(x, "NOISE_30", "regen").drift["ade_p"] for x in (a, b, c))
    assert da == db and da != dc


def test_text_ops_reuse_generation_eos_flag(ctx):
    ad = FakeAdapter(eos=False)
    P.run_phase1_frame(ad, _rec(), ops=["SELF", "NEGATE"], seed=42, **ctx)
    tf = [c for c in ad.calls if c[0] == "teacher_force"]
    assert tf and all(c[2] is False for c in tf)


def test_not_applicable_is_logged_as_skipped(ctx):
    ad = FakeAdapter(gen_text="Follow the route.")  # no decision sentence
    fp = P.run_phase1_frame(ad, _rec(), ops=["SELF", "NEGATE", "PARAPHRASE", "DELETE"], seed=42, **ctx)
    assert fp.decision_label == "unknown"
    neg = _by(fp, "NEGATE", "held")
    assert neg.drift is None and "no decision" in neg.skipped
    assert _by(fp, "DELETE", "held").skipped is None


def test_rows_have_section_5_fields(ctx):
    fp = P.run_phase1_frame(FakeAdapter(), _rec(), ops=P.PHASE1_OPS, seed=42, **ctx)
    rows = P.phase1_rows(fp, run_id="r", git_commit="g", seed=42, model="fake", scenario_name="S",
                         gt_commentary=GEN_TEXT, lexicon=ctx["lexicon"])
    assert len(rows) == len(fp.outcomes) == 13  # incl. CMD_SWAP held + regen (skipped: target-point fake)
    for r in rows:
        assert list(r)[: len(FRAME_FIELDS)] == list(FRAME_FIELDS)
        assert r["decision_label"] == "accel" and r["follow_through"] is None
        assert r["mask_mode"] == "none" and r["frame_id"] == "S/R/0000"
    skipped = P.run_phase1_frame(FakeAdapter(gen_text="Follow the route."), _rec(), ops=["NEGATE"], seed=42, **ctx)
    r = P.phase1_rows(skipped, run_id="r", git_commit="g", seed=42, model="fake", scenario_name="S",
                      gt_commentary=GEN_TEXT, lexicon=ctx["lexicon"])[0]
    assert math.isnan(r["ade_p"]) and r["skipped"]


def test_summary_reports_both_denominator_modes(ctx):
    rows = []
    for i in range(3):
        fp = P.run_phase1_frame(FakeAdapter(), _rec(i), ops=P.PHASE1_OPS, seed=42, **ctx)
        rows += P.phase1_rows(fp, run_id="r", git_commit="g", seed=42, model="fake", scenario_name="S",
                              gt_commentary=GEN_TEXT, lexicon=ctx["lexicon"])
    s = P.summarize(rows)
    assert s["n_frames"] == 3
    key = "rho_NEGATE__ade_w__den_CAM_BLANK_regen"
    assert key in s and "rho_NEGATE__ade_w__den_CAM_BLANK_held" in s
    # fake: CAM_BLANK regen moves q_p only, so its q_w denominator is 0 -> NaN and flagged
    assert math.isnan(s[key]["value"]) and s[key]["flagged"]
    assert "ms__ade_p" in s
    assert s["medians"]["NEGATE/held"]["ade_w"] > 0
    assert "SR" not in s  # needs ES_SWAP_SPEED (blocked)


def test_summary_adds_flagged_cis_when_asked(ctx):
    rows = []
    for i in range(5):
        fp = P.run_phase1_frame(FakeAdapter(gen_text=GEN_TEXT if i % 2 else "Follow the route. Decelerate."),
                                _rec(i), ops=P.PHASE1_OPS, seed=42, **ctx)
        rows += P.phase1_rows(fp, run_id="r", git_commit="g", seed=42, model="fake", scenario_name="S",
                              gt_commentary=GEN_TEXT, lexicon=ctx["lexicon"])
    plain = P.summarize(rows)
    assert "ci" not in plain["ms__ade_p"]
    s = P.summarize(rows, n_resamples=200, seed=42)
    ci = s["ms__ade_p"]["ci"]
    assert ci["n_resamples"] == 200 and "flagged" in ci["method"]
    assert s["bootstrap"]["method"] == ci["method"]
    assert s["ms__ade_p"]["value"] == plain["ms__ade_p"]["value"]


def test_summary_rho_by_decision_label(ctx):
    rows = []
    for i in range(6):
        text = GEN_TEXT if i < 4 else "Follow the route. Decelerate due to the car."
        fp = P.run_phase1_frame(FakeAdapter(gen_text=text), _rec(i), ops=P.PHASE1_OPS, seed=42, **ctx)
        rows += P.phase1_rows(fp, run_id="r", git_commit="g", seed=42, model="fake", scenario_name="S",
                              gt_commentary=GEN_TEXT, lexicon=ctx["lexicon"])
    s = P.summarize(rows)
    by = s["by_label"]
    assert set(by) == {"accel", "slow"}
    assert by["accel"]["n_frames"] == 4 and by["slow"]["n_frames"] == 2
    k = "rho_NEGATE__ade_w__den_CAM_BLANK_held"
    assert k in by["accel"] and by["accel"][k]["n"] == 4


# ------------------------------------------------------------------ donor ops (rule chosen in config)


class FakeEgoAdapter(FakeAdapter):
    """Adds prepare_tiles; the action also depends on the prompt speed and target point."""

    def prepare(self, sample, *, image_fn=None):
        prep = super().prepare(sample, image_fn=image_fn)
        return self.prepare_tiles(sample.frame_id, prep.pixel_values[0, 0], speed=sample.speed,
                                  target_point=sample.target_point, target_point_next=sample.target_point_next)

    def prepare_tiles(self, frame_id, tiles, *, speed, target_point, target_point_next):
        return Prepared(frame_id, tiles.unsqueeze(0).unsqueeze(0), torch.tensor([[1]]), [{}], "q",
                        round(speed, 1), np.asarray([target_point, target_point_next], dtype=float))

    def _roll(self, prep, text, eos):
        r = super()._roll(prep, text, eos)
        extra = prep.speed_rounded / 10.0 + prep.target_points[0, 0] / 100.0
        a = _action(float(prep.pixel_values.mean()) + extra, len(text) / 100.0)
        return dataclasses.replace(r, action=a)


def _donor_setup(ctx):
    from drivesplit.causal import donors as D

    recs = [dataclasses.replace(_rec(i), route=f"r{i}", speed=float(4 * i),
                                target_point=(10.0 + i, 0.0),
                                commentary="Follow the route. Remain stopped due to the car." if i % 2 else GEN_TEXT)
            for i in range(4)]
    return recs, D.DonorPool(recs, ctx["lexicon"])


def test_donor_ops_need_a_rule(ctx):
    with pytest.raises(ValueError, match="donor_rule"):
        P.check_ops(["SWAP"])
    assert P.check_ops(["SWAP", "ES_SWAP_SPEED"], donor_rule="same_shard_other_route") == ["SWAP", "ES_SWAP_SPEED"]
    assert P.default_ops(None) == list(P.PHASE1_OPS)
    assert P.default_ops("other_shard") == list(P.ALL_OPS)


def test_donor_ops_outcomes(ctx):
    recs, pool = _donor_setup(ctx)
    ad = FakeEgoAdapter()
    fp = P.run_phase1_frame(ad, recs[0], ops=["SELF", "SWAP", "ES_SWAP_SPEED", "ES_SWAP_TP"], seed=42,
                            donor_pool=pool, donor_rule="same_shard_other_route", **ctx)
    sw = _by(fp, "SWAP", "held")
    assert sw.text == "Follow the route. Remain stopped due to the car." and sw.donor in {"S/R/0001", "S/R/0003"}
    for mode in ("held", "regen"):
        es = _by(fp, "ES_SWAP_SPEED", mode)
        assert es.donor is not None and es.drift["ade_p"] > 0
        tp = _by(fp, "ES_SWAP_TP", mode)
        assert tp.drift["ade_p"] > 0
    rows = P.phase1_rows(fp, run_id="r", git_commit="g", seed=42, model="fake", scenario_name="S",
                         gt_commentary=GEN_TEXT, lexicon=ctx["lexicon"])
    es_row = [r for r in rows if r["intervention"] == "ES_SWAP_SPEED"][0]
    assert es_row["donor_frame_id"] and abs(es_row["donor_speed"] - 0.0) >= 3.0


def test_summary_sr_per_mode(ctx):
    recs, pool = _donor_setup(ctx)
    rows = []
    for r in recs:
        fp = P.run_phase1_frame(FakeEgoAdapter(), r, ops=P.ALL_OPS, seed=42, donor_pool=pool,
                                donor_rule="same_shard_other_route", **ctx)
        rows += P.phase1_rows(fp, run_id="r", git_commit="g", seed=42, model="fake", scenario_name="S",
                              gt_commentary=r.commentary, lexicon=ctx["lexicon"])
    s = P.summarize(rows, n_resamples=50)
    assert "sr__ade_p__regen" in s and "sr__ade_p__held" in s
    assert "ci" in s["sr__ade_p__held"]
    assert "rho_SWAP__ade_w__den_CAM_BLANK_held" in s


# ------------------------------------------------------------------ follow-through (options chosen in config)


def test_follow_through_off_by_default(ctx):
    fp = P.run_phase1_frame(FakeAdapter(), _rec(), ops=["SELF", "NEGATE"], seed=42, **ctx)
    assert all(o.follow_through is None for o in fp.outcomes)


def test_follow_through_per_row(ctx):
    from drivesplit.causal.follow_through import FollowThroughRule

    rule = FollowThroughRule("last_segment", "literal")
    # fake q_w moves 0.5 m per 0.25 s = 2 m/s at the end; frame speed 4.0
    fp = P.run_phase1_frame(FakeAdapter(), _rec(), ops=["SELF", "NEGATE", "DELETE", "CAM_BLANK"], seed=42,
                            ft_rule=rule, **ctx)
    assert _by(fp, "SELF", "held").follow_through is False          # accel, end 2 < 5
    assert _by(fp, "NEGATE", "held").follow_through is None         # "Do not accelerate" = keep
    assert _by(fp, "DELETE", "held").follow_through is None         # no decision
    slow = P.run_phase1_frame(FakeAdapter(gen_text="Follow the route. Decelerate."), _rec(), ops=["SELF"],
                              seed=42, ft_rule=rule, **ctx)
    assert _by(slow, "SELF", "held").follow_through is True          # slow, end 2 < 3
    rows = P.phase1_rows(slow, run_id="r", git_commit="g", seed=42, model="fake", scenario_name="S",
                         gt_commentary=GEN_TEXT, lexicon=ctx["lexicon"])
    assert rows[0]["follow_through"] is True and rows[0]["follow_through_lat"] is None
    s = P.summarize(rows)
    assert s["follow_through"]["SELF/held"] == {"rate": 1.0, "n": 1}


def test_summary_headline_uses_camblank_regen(ctx):
    recs, pool = _donor_setup(ctx)
    rows = []
    for r in recs:
        fp = P.run_phase1_frame(FakeEgoAdapter(), r, ops=P.ALL_OPS, seed=42, donor_pool=pool,
                                donor_rule="same_shard_other_route", **ctx)
        rows += P.phase1_rows(fp, run_id="r", git_commit="g", seed=42, model="fake", scenario_name="S",
                              gt_commentary=r.commentary, lexicon=ctx["lexicon"])
    s = P.summarize(rows, n_resamples=50)
    h = s["headline"]
    assert h["denominator"] == "CAM_BLANK_regen" and P.HEADLINE_DENOMINATOR_MODE == "regen"
    assert h["rho_NEGATE__ade_p"] == s["rho_NEGATE__ade_p__den_CAM_BLANK_regen"]
    assert h["sr__ade_p"] == s["sr__ade_p__regen"]
    assert h["ms__ade_p"] == s["ms__ade_p"]
    assert "ci" in h["sr__ade_p"]


# ------------------------------------------------------------------ conditions and mask modes


class FakeMaskAdapter(FakeAdapter):
    """Records split_mask per call; masks change the action so held/free are distinguishable."""

    full_tokens = 512
    rho = 0.5

    def __init__(self, **kw):
        super().__init__(**kw)
        self.masks = []
        self.n_vit = 2050  # post-ViT method: the encoder sees every patch

    def prepare(self, sample, *, image_fn=None):
        p = super().prepare(sample, image_fn=image_fn)
        return dataclasses.replace(p, split_mask=("clean" if image_fn is None else "cond"))

    def free_mask(self, prep, salt):
        return f"free{salt}"

    def _roll_m(self, prep, text, eos, split_mask):
        m = split_mask if split_mask is not None else prep.split_mask
        self.masks.append(m)
        r = self._roll(prep, text, eos)
        shift = {"clean": 0.0, "cond": 0.01}.get(m, 0.02)
        return dataclasses.replace(r, action=_action(float(r.action.q_p[0, 1]) + shift, float(r.action.q_w[0, 1])),
                                   n_tokens_llm=257, n_tokens_vit=self.n_vit, split_mask=m)

    def generate(self, prep, *, rho=None, split_mask=None):
        return self._roll_m(prep, self.gen_text, self.eos, split_mask)

    def teacher_force(self, prep, commentary=None, *, token_ids=None, append_eos=True, rho=None, split_mask=None):
        return self._roll_m(prep, commentary, append_eos, split_mask)


def test_condition_is_the_base_input(ctx):
    ad = FakeMaskAdapter()
    fp = P.run_phase1_frame(ad, _rec(), ops=["SELF", "NEGATE", "CAM_BLANK"], seed=42, condition="FOG_0.7",
                            mask_mode="mask_held", **ctx)
    assert {o.condition for o in fp.outcomes} == {"FOG_0.7"}
    assert {o.mask_mode for o in fp.outcomes} == {"mask_held"}
    # mask_held: every call under the condition uses the clean frame's mask
    assert set(ad.masks) == {"clean"}


def test_mask_free_recomputes_for_vision_changes(ctx):
    ad = FakeMaskAdapter()
    P.run_phase1_frame(ad, _rec(), ops=["SELF", "NEGATE", "CAM_BLANK"], seed=42, condition="FOG_0.7",
                       mask_mode="mask_free", **ctx)
    assert "clean" not in ad.masks and any(str(m).startswith("free") for m in ad.masks)


def test_corruption_ops_only_on_clean_and_bad_modes(ctx):
    with pytest.raises(ValueError, match="clean"):
        P.run_phase1_frame(FakeMaskAdapter(), _rec(), ops=["NOISE_30"], seed=42, condition="DARK",
                           mask_mode="mask_held", **ctx)
    with pytest.raises(ValueError, match="mask_mode"):
        P.run_phase1_frame(FakeMaskAdapter(), _rec(), ops=["SELF"], seed=42, mask_mode="held", **ctx)
    with pytest.raises(ValueError, match="condition"):
        P.run_phase1_frame(FakeMaskAdapter(), _rec(), ops=["SELF"], seed=42, condition="RAIN", **ctx)


def test_rows_log_rho_target_and_realized(ctx):
    def row(n_vit, **kw):
        ad = FakeMaskAdapter()
        ad.n_vit = n_vit
        fp = P.run_phase1_frame(ad, _rec(), ops=["SELF"], seed=42, mask_mode="mask_held", **ctx)
        return P.phase1_rows(fp, run_id="r", git_commit="g", seed=42, model="fake", scenario_name="S",
                             gt_commentary=GEN_TEXT, lexicon=ctx["lexicon"], rho_target=0.5, full_tokens=512, **kw)[0]

    r = row(2050)  # post-ViT: no ViT saving (docs/DECISIONS.md D5d)
    assert r["rho_target"] == 0.5 and r["rho_llm_realized"] == 257 / 512
    assert r["n_tokens_vit"] == 2050 and r["rho_vit_realized"] == 1.0
    assert r["mask_mode"] == "mask_held" and r["condition"] == "clean"
    assert row(1030)["rho_vit_realized"] == 1030 / 2050  # pre-ViT: 4 x 257 patches + 2 CLS
    assert row(1030, full_vit_tokens=4100)["rho_vit_realized"] == 1030 / 4100


class FakeEgoMaskAdapter(FakeMaskAdapter, FakeEgoAdapter):
    pass


@pytest.mark.parametrize("mode,expect", [("mask_held", "clean"), ("mask_free", "free")])
def test_ego_swaps_follow_the_mask_mode(ctx, mode, expect):
    """metrics.md C.3 (decided): held reuses the base mask, free lets the policy pick one for the new ego input."""
    recs, pool = _donor_setup(ctx)
    ad = FakeEgoMaskAdapter()
    P.run_phase1_frame(ad, recs[0], ops=["ES_SWAP_SPEED", "ES_SWAP_TP"], seed=42, donor_pool=pool,
                       donor_rule="same_shard_other_route", mask_mode=mode, **ctx)
    assert ad.masks[:2] == ["clean", "clean"]  # generate + SELF teacher-force on the clean input
    assert all(str(m).startswith(expect) for m in ad.masks[2:]) and len(ad.masks) == 6
    if mode == "mask_free":  # speed and target-point swaps get their own draws
        assert ad.masks[2] == ad.masks[3] and ad.masks[2] != ad.masks[4]



class FakeCmdAdapter(FakeEgoAdapter):
    """Command-mode fake: the action also depends on the command in the prompt."""

    route_as = "command"

    def prepare(self, sample, *, image_fn=None):
        prep = FakeAdapter.prepare(self, sample, image_fn=image_fn)
        return self.prepare_tiles(sample.frame_id, prep.pixel_values[0, 0], speed=sample.speed,
                                  target_point=sample.target_point, target_point_next=sample.target_point_next,
                                  command=sample.command, next_command=sample.next_command)

    def prepare_tiles(self, frame_id, tiles, *, speed, target_point, target_point_next, command=None,
                      next_command=None):
        p = super().prepare_tiles(frame_id, tiles, speed=speed, target_point=target_point,
                                  target_point_next=target_point_next)
        return dataclasses.replace(p, navigation=(command, next_command if next_command is not None else command),
                                   query=f"cmd{command}")

    def _roll(self, prep, text, eos):
        r = super()._roll(prep, text, eos)
        return dataclasses.replace(r, action=_action(float(r.action.q_p[0, 1]) + prep.navigation[0] / 10.0,
                                                     float(r.action.q_w[0, 1])))


def test_cmd_swap_outcomes(ctx):
    rec = dataclasses.replace(_rec(), command=1, next_command=4)
    fp = P.run_phase1_frame(FakeCmdAdapter(), rec, ops=["SELF", "CMD_SWAP"], seed=42, **ctx)
    for mode in ("held", "regen"):
        o = _by(fp, "CMD_SWAP", mode)
        assert o.command_to in (2, 3, 4) and o.drift["ade_p"] == pytest.approx(abs(o.command_to - 1) / 10.0)
    assert _by(fp, "CMD_SWAP", "held").command_to == _by(fp, "CMD_SWAP", "regen").command_to
    again = P.run_phase1_frame(FakeCmdAdapter(), rec, ops=["CMD_SWAP"], seed=42, **ctx)
    assert _by(again, "CMD_SWAP", "held").command_to == _by(fp, "CMD_SWAP", "held").command_to  # seeded
    rows = P.phase1_rows(fp, run_id="r", git_commit="g", seed=42, model="fake", scenario_name="S",
                         gt_commentary=GEN_TEXT, lexicon=ctx["lexicon"])
    r = [x for x in rows if x["intervention"] == "CMD_SWAP"][0]
    assert (r["command"], r["next_command"], r["command_to"]) == (1, 4, _by(fp, "CMD_SWAP", "held").command_to)


def test_cmd_swap_skipped_in_target_point_mode(ctx):
    fp = P.run_phase1_frame(FakeEgoAdapter(), _rec(), ops=["CMD_SWAP"], seed=42, **ctx)
    for mode in ("held", "regen"):
        assert "not in the prompt" in _by(fp, "CMD_SWAP", mode).skipped


def test_target_point_swap_skipped_in_command_mode(ctx):
    """docs/DECISIONS.md D6a: in command mode the target points reach the prompt only as a distance."""
    recs, pool = _donor_setup(ctx)
    ad = FakeCmdAdapter()
    fp = P.run_phase1_frame(ad, recs[0], ops=["ES_SWAP_SPEED", "ES_SWAP_TP"], seed=42, donor_pool=pool,
                            donor_rule="same_shard_other_route", **ctx)
    for mode in ("held", "regen"):
        o = _by(fp, "ES_SWAP_TP", mode)
        assert "route_as=command" in o.skipped and o.drift is None
        assert _by(fp, "ES_SWAP_SPEED", mode).skipped is None


class FakeTpNavAdapter(FakeCmdAdapter):
    """Target-point mode like the real SimLingoAdapter: `navigation` is filled in both route modes."""

    route_as = "target_point"


def test_target_point_swap_runs_in_target_point_mode_with_navigation(ctx):
    """The ES_SWAP_TP skip depends on the adapter's route mode, not on whether `navigation` is set."""
    from drivesplit.causal import donors as D

    recs, _ = _donor_setup(ctx)
    recs = [dataclasses.replace(r, command=1, next_command=4) for r in recs]
    pool = D.DonorPool(recs, ctx["lexicon"])
    fp = P.run_phase1_frame(FakeTpNavAdapter(), recs[0], ops=["ES_SWAP_TP"], seed=42, donor_pool=pool,
                            donor_rule="same_shard_other_route", **ctx)
    assert fp.navigation == (1, 4)
    for mode in ("held", "regen"):
        o = _by(fp, "ES_SWAP_TP", mode)
        assert o.skipped is None and o.drift is not None


def test_summary_cis_and_by_command(ctx):
    recs, pool = _donor_setup(ctx)
    recs = [dataclasses.replace(r, command=(1 if i < 2 else 4), next_command=4) for i, r in enumerate(recs)]
    ad, rows = FakeCmdAdapter(), []
    for rec in recs:
        fp = P.run_phase1_frame(ad, rec, ops=["SELF", "PARAPHRASE", "CAM_BLANK", "ES_SWAP_SPEED", "CMD_SWAP"],
                                seed=42, donor_pool=pool, donor_rule="same_shard_other_route", **ctx)
        rows += P.phase1_rows(fp, run_id="r", git_commit="g", seed=42, model="fake", scenario_name="S",
                              gt_commentary=GEN_TEXT, lexicon=ctx["lexicon"])
    s = P.summarize(rows)
    for mode in ("regen", "held"):
        assert 0.0 <= s[f"cis__ade_p__{mode}"]["value"] <= 1.0
    assert s["headline"]["cis__ade_p"] == s["cis__ade_p__regen"]
    assert set(s["by_command"]) == {"junction", "follow_road"}
    assert s["by_command"]["junction"]["n_frames"] == 2
    assert "cis__ade_p__regen" in s["by_command"]["follow_road"]
