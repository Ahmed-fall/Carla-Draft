"""Text interventions (drivesplit/causal/text.py): PARAPHRASE, NEGATE, SWAP, DELETE."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from drivesplit.causal import labels as L
from drivesplit.causal import text as T

SUB = {
    "remain_stopped": ["Remain stopped", "Stay put"],
    "stop_now": ["Stop now", "Halt immediately"],
    "maintain_speed": ["Maintain your current speed", "Hold your current speed"],
    "maintain_reduced_speed": ["Maintain the reduced speed", "Do not accelerate"],
    "accelerate": ["Accelerate", "Speed up", "Pick up the pace"],
    "decelerate": ["Decelerate", "Slow down"],
}

AUG = {
    "Follow the route. Remain stopped due to the <OBJECT> in <DISTANCE>.": [
        "Follow the route. Stay put due to the <OBJECT> in <DISTANCE>.",
        "Follow the route. Remain stopped due to the <OBJECT> in <DISTANCE>.",
    ],
    "Follow the route. Remain stopped due to the <OBJECT>.": [
        "Follow the route. Stay put due to the <OBJECT>.",
    ],
    "Follow the route. Accelerate to reach the speed limit.": [
        "Follow the route. Speed up to reach the speed limit.",
        "Follow the route. Pick up the pace to reach the speed limit.",
    ],
    " Decelerate.": ["Slow down."],
}


@pytest.fixture()
def lex():
    return L.Lexicon.from_subsentences(SUB)


@pytest.fixture()
def bank():
    return T.TemplateBank(AUG)


# ------------------------------------------------------------------ template bank


def test_bank_matches_most_specific_template(bank):
    m = bank.match("Follow the route. Remain stopped due to the red car in 10.3 meters.")
    assert m is not None
    assert m.template == "Follow the route. Remain stopped due to the <OBJECT> in <DISTANCE>."
    assert m.slots == {"<OBJECT>": "red car", "<DISTANCE>": "10.3 meters"}


def test_bank_matches_without_distance(bank):
    m = bank.match("Follow the route. Remain stopped due to the pedestrian.")
    assert m.template == "Follow the route. Remain stopped due to the <OBJECT>."
    assert m.slots == {"<OBJECT>": "pedestrian"}


def test_bank_matches_a_paraphrase_back_to_its_template(bank):
    m = bank.match("Follow the route. Stay put due to the pedestrian.")
    assert m.template == "Follow the route. Remain stopped due to the <OBJECT>."


def test_bank_ignores_whitespace_and_strips_keys(bank):
    assert bank.match("  Decelerate. ").template == "Decelerate."
    assert bank.match("Follow the route. Do something odd.") is None


def test_fill_slots():
    assert T.fill("Stay put due to the <OBJECT> in <DISTANCE>.", {"<OBJECT>": "van", "<DISTANCE>": "3 meters"}) == (
        "Stay put due to the van in 3 meters."
    )
    with pytest.raises(KeyError):
        T.fill("Stay put due to the <OBJECT>.", {})


# ------------------------------------------------------------------ PARAPHRASE


def test_paraphrase_uses_template_bank(bank, lex):
    src = "Follow the route. Remain stopped due to the red car in 10.3 meters."
    e = T.paraphrase(src, np.random.default_rng(42), bank, lex)
    assert e.op == "PARAPHRASE" and e.method == "template"
    assert e.text == "Follow the route. Stay put due to the red car in 10.3 meters."
    assert e.label_before == e.label_after == "stop"


def test_paraphrase_is_deterministic_and_never_identity(bank, lex):
    src = "Follow the route. Accelerate to reach the speed limit."
    a = [T.paraphrase(src, np.random.default_rng(s), bank, lex).text for s in (42, 43, 44)]
    b = [T.paraphrase(src, np.random.default_rng(s), bank, lex).text for s in (42, 43, 44)]
    assert a == b
    assert src not in a
    assert set(a) <= {
        "Follow the route. Speed up to reach the speed limit.",
        "Follow the route. Pick up the pace to reach the speed limit.",
    }


def test_paraphrase_falls_back_to_verb_rewording(bank, lex):
    src = "Turn left. Accelerate to follow the bus in 4.0 meters."  # no template in AUG
    e = T.paraphrase(src, np.random.default_rng(42), bank, lex)
    assert e.method == "verb"
    assert e.text in {
        "Turn left. Speed up to follow the bus in 4.0 meters.",
        "Turn left. Pick up the pace to follow the bus in 4.0 meters.",
    }
    assert e.label_after == "accel"


def test_paraphrase_without_decision_raises(bank, lex):
    with pytest.raises(T.NotApplicable):
        T.paraphrase("Follow the route.", np.random.default_rng(42), bank, lex)


# ------------------------------------------------------------------ NEGATE


@pytest.mark.parametrize(
    "src,out",
    [
        ("Follow the route. Accelerate to reach the speed limit.", "Follow the route. Do not accelerate to reach the speed limit."),
        ("Turn left. Remain stopped due to the car.", "Turn left. Do not remain stopped due to the car."),
        ("Follow the route. Do not accelerate to stay behind the van.", "Follow the route. Accelerate to stay behind the van."),
        ("Follow the route. Don't speed up.", "Follow the route. Speed up."),
    ],
)
def test_negate(lex, src, out):
    e = T.negate(src, lex)
    assert e.op == "NEGATE" and e.method == "template"
    assert e.text == out
    assert e.label_before == L.longitudinal_label(src, lex)


def test_negate_without_decision_raises(lex):
    with pytest.raises(T.NotApplicable):
        T.negate("Follow the route.", lex)


# ------------------------------------------------------------------ SWAP / DELETE


def test_swap_replaces_only_the_decision_sentence(lex):
    e = T.swap(
        "Turn left. Accelerate to reach the speed limit.",
        "Follow the route. Remain stopped due to the red car in 10.3 meters.",
        lex,
    )
    assert e.op == "SWAP" and e.method == "donor"
    assert e.text == "Turn left. Remain stopped due to the red car in 10.3 meters."
    assert (e.label_before, e.label_after) == ("accel", "stop")


def test_swap_requires_a_different_label(lex):
    with pytest.raises(T.NotApplicable, match="same decision label"):
        T.swap("Follow the route. Accelerate.", "Follow the route. Speed up to follow the car.", lex)
    with pytest.raises(T.NotApplicable):
        T.swap("Follow the route. Accelerate.", "Follow the route.", lex)


def test_delete(lex):
    e = T.delete("Follow the route. Accelerate.", lex)
    assert e.text == "" and e.op == "DELETE" and e.label_before == "accel" and e.label_after == "unknown"


# ------------------------------------------------------------------ real SimLingo files

def _has_simlingo_templates() -> bool:
    try:  # evaluated at import time: must not crash collection when SimLingo is absent
        return (L.default_templates_dir() / "commentary_augmented.json").exists()
    except FileNotFoundError:
        return False


needs_simlingo = pytest.mark.skipif(not _has_simlingo_templates(), reason="third_party/simlingo not cloned")
SAMPLE_CSV = Path(os.environ.get("M5_SAMPLE_CSV", "data/simlingo_index/phase0_sample_1000.csv"))
DATA_ROOT = Path(os.environ.get("M5_DATA_ROOT", "data/m5_extracted"))


@needs_simlingo
@pytest.mark.skipif(not (SAMPLE_CSV.exists() and DATA_ROOT.exists()), reason="phase0 frames not extracted")
def test_phase0_sample_text_ops():
    from drivesplit.causal.data import Phase0FrameSource

    lex = L.load_lexicon()
    bank = T.load_template_bank()
    recs = list(Phase0FrameSource(SAMPLE_CSV, DATA_ROOT))
    for r in recs:
        m = bank.match(r.commentary)
        assert m is not None, r.commentary
        # the matched template has the same label as the frame's own template
        assert L.longitudinal_label(m.template, lex) == L.longitudinal_label(r.commentary_template, lex)
        e = T.paraphrase(r.commentary, np.random.default_rng(42), bank, lex)
        assert e.method == "template" and e.text != r.commentary
        assert e.label_after == e.label_before
        assert "<" not in e.text and ".." not in e.text
        assert T.negate(r.commentary, lex).text != r.commentary
