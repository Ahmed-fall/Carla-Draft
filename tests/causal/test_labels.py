"""Decision labels from commentary text (drivesplit/causal/labels.py)."""

from __future__ import annotations

import csv
import gzip
import json
import os
from pathlib import Path
from typing import Optional

import pytest

from drivesplit.causal import labels as L

SMALL_LEXICON = {
    "remain_stopped": ["Remain stopped", "Stay put", "Maintain your position"],
    "stop_now": ["Stop now", "Apply the brakes now"],
    "decelerate": ["Decelerate", "Slow down", "Apply the brakes"],
    "accelerate": ["Accelerate", "Speed up", "Accelerate the car"],
    "maintain_speed": ["Maintain your current speed", "Keep your speed steady"],
    "maintain_reduced_speed": ["Maintain the reduced speed", "Do not accelerate"],
    "cleared_stop": ["You cleared the stop sign"],  # not a longitudinal key: ignored
}


@pytest.fixture()
def lex():
    return L.Lexicon.from_subsentences(SMALL_LEXICON)


def test_lexicon_maps_keys_to_labels(lex):
    assert lex.label_of("remain stopped") == "stop"
    assert lex.label_of("Stop now") == "stop"
    assert lex.label_of("decelerate") == "slow"
    assert lex.label_of("accelerate") == "accel"
    assert lex.label_of("Maintain your current speed") == "keep"
    assert lex.label_of("Maintain the reduced speed") == "keep"
    assert lex.label_of("You cleared the stop sign") is None


def test_lexicon_rejects_phrase_in_two_classes():
    with pytest.raises(ValueError, match="two labels"):
        L.Lexicon.from_subsentences({"accelerate": ["Go"], "decelerate": ["go"]})


def test_split_sentences_keeps_decimal_distances():
    text = "Follow the route. Accelerate to follow the car in 10.3 meters."
    assert L.split_sentences(text) == [
        "Follow the route.",
        "Accelerate to follow the car in 10.3 meters.",
    ]


@pytest.mark.parametrize(
    "text,label",
    [
        ("Follow the route. Remain stopped due to the red light.", "stop"),
        ("Follow the route. Stop now to stay behind the car.", "stop"),
        ("Turn left. Decelerate due to the pedestrian in 8.2 meters.", "slow"),
        ("Follow the route. Accelerate to reach the speed limit.", "accel"),
        ("Follow the route. Maintain the reduced speed to stay behind the van.", "keep"),
        ("Follow the route. Maintain your current speed.", "keep"),
        # M6's keyword labeller calls these "stop" because "stopped" appears later.
        (
            "Follow the route. Accelerate because the traffic light is green and the other "
            "vehicles are stopped at the junction and the junction is clear.",
            "accel",
        ),
        (
            "Follow the route. Maintain your current speed to drive through the junction because "
            "the other vehicles are stopped at the junction and the junction is clear.",
            "keep",
        ),
        (
            "Follow the route. Decelerate because the other vehicles are stopped at the junction "
            "and the junction is clear.",
            "slow",
        ),
        # Longest phrase wins: "Apply the brakes now" (stop) over "Apply the brakes" (slow).
        ("Follow the route. Apply the brakes now due to the car.", "stop"),
        ("Follow the route. Apply the brakes due to the car.", "slow"),
        # Word boundary: "Accelerate the car" and "Accelerate" both accel; "Speed upwards" is not "Speed up".
        ("Follow the route. Accelerate the car to follow the van.", "accel"),
        ("Follow the route. Speed upwards.", "unknown"),
        ("Follow the route. Do not accelerate to stay behind the van.", "keep"),
        ("Follow the route.", "unknown"),
        ("", "unknown"),
        ("  follow the route.  remain stopped.", "stop"),
    ],
)
def test_longitudinal_label(lex, text, label):
    assert L.longitudinal_label(text, lex) == label


def test_find_decision_returns_sentence_and_verb_span(lex):
    text = "Turn left. Speed up to follow the car in 10.3 meters."
    d = L.find_decision(text, lex)
    assert d is not None
    assert d.label == "accel"
    assert d.key == "accelerate"
    assert text[d.start:d.end] == "Speed up to follow the car in 10.3 meters."
    assert text[d.start:d.verb_end] == "Speed up"
    assert L.find_decision("Follow the route.", lex) is None


def test_navigation_sentence_is_not_the_decision(lex):
    # "Stay put" must only count at the start of a sentence, not inside the nav sentence.
    d = L.find_decision("Follow the route and stay put. Accelerate.", lex)
    assert d is not None and d.label == "accel"


@pytest.mark.parametrize(
    "text,lat",
    [
        ("Follow the route. Accelerate.", "straight"),
        ("Turn left. Accelerate.", "straight"),  # navigation command, not a decision
        ("Shift a bit to the right to make space for the traffic. Decelerate.", "right"),
        ("Shift a bit to the left to make space. Decelerate.", "left"),
    ],
)
def test_lateral_label(text, lat):
    assert L.lateral_label(text) == lat


def test_committed():
    assert L.is_committed("stop") and L.is_committed("slow") and L.is_committed("accel")
    assert not L.is_committed("keep") and not L.is_committed("unknown")


# ---------------------------------------------------------------- real SimLingo files


def _simlingo_templates_dir() -> Optional[Path]:
    from drivesplit.causal.adapters.simlingo_paths import simlingo_root

    try:
        return simlingo_root() / "data" / "augmented_templates"
    except FileNotFoundError:  # evaluated at import time: must not crash collection
        return None


_TEMPLATES = _simlingo_templates_dir()
needs_simlingo = pytest.mark.skipif(
    _TEMPLATES is None or not (_TEMPLATES / "commentary_subsentence.json").exists(),
    reason="third_party/simlingo not cloned",
)


@needs_simlingo
def test_real_lexicon_has_no_cross_label_phrases():
    lex = L.load_lexicon()
    assert set(lex.labels()) == {"stop", "slow", "accel", "keep"}
    assert len(lex) > 100


@needs_simlingo
def test_real_paraphrases_keep_the_template_label():
    """Every augmented paraphrase of a template has the template's label."""
    lex = L.load_lexicon()
    aug = json.loads((_TEMPLATES / "commentary_augmented.json").read_text("utf-8"))
    checked = 0
    for template, paras in aug.items():
        want = L.longitudinal_label(template, lex)
        if want == "unknown":
            continue
        for p in paras:
            assert L.longitudinal_label(p, lex) == want, (template, p)
            checked += 1
    assert checked > 10_000


SAMPLE_CSV = Path(os.environ.get("M5_SAMPLE_CSV", "data/simlingo_index/phase0_sample_1000.csv"))
DATA_ROOT = Path(os.environ.get("M5_DATA_ROOT", "data/m5_extracted"))


@needs_simlingo
@pytest.mark.skipif(not (SAMPLE_CSV.exists() and DATA_ROOT.exists()), reason="phase0 frames not extracted")
def test_phase0_sample_labels_all_known():
    from drivesplit.causal.data import Phase0FrameSource

    lex = L.load_lexicon()
    recs = list(Phase0FrameSource(SAMPLE_CSV, DATA_ROOT))
    got = [L.longitudinal_label(r.commentary, lex) for r in recs]
    assert "unknown" not in got
    # template and filled commentary agree
    assert got == [L.longitudinal_label(r.commentary_template, lex) for r in recs]
