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
    assert P.PHASE1_OPS == ("SELF", "PARAPHRASE", "NEGATE", "DELETE", "CAM_BLANK",
                            "NOISE_30", "NOISE_50", "FOG_0.3", "FOG_0.7", "DARK")
    assert {"SWAP", "ES_SWAP_SPEED", "ES_SWAP_TP"} <= set(P.BLOCKED_OPS)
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
    assert len(rows) == len(fp.outcomes) == 11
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
