"""Decision labels read from commentary text.

The longitudinal label comes from the leading verb phrase of the decision sentence, matched
against SimLingo's own sub-sentence variants (``data/augmented_templates/
commentary_subsentence.json``). The decision sentence is the first sentence that starts with
one of those phrases; the sentence before it ("Follow the route." / "Turn left.") is
navigation and carries no decision.

This replaces keyword matching on the whole sentence, which mislabels e.g. "Accelerate because
... the other vehicles are stopped ..." as stop.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional

LONGITUDINAL_LABELS = ("stop", "slow", "accel", "keep")
UNKNOWN = "unknown"
COMMITTED = frozenset({"stop", "slow", "accel", "left", "right"})

# commentary_subsentence.json key -> label. Other keys (cleared_stop, stay_behind, ...) are
# clause fillers, not decisions.
SUBSENTENCE_LABELS: Dict[str, str] = {
    "remain_stopped": "stop",
    "stop_now": "stop",
    "decelerate": "slow",
    "accelerate": "accel",
    "maintain_speed": "keep",
    "maintain_reduced_speed": "keep",
}

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_WORD_END = re.compile(r"[\s.,;:!?]|$")


def _norm(phrase: str) -> str:
    return " ".join(phrase.split()).lower()


def split_sentences(text: str) -> List[str]:
    """Split on sentence punctuation followed by whitespace ("10.3 meters" stays whole)."""
    text = text.strip()
    if not text:
        return []
    return [s for s in _SENTENCE_SPLIT.split(text) if s]


def _expand_chain(subsentences: Mapping[str, Iterable[str]], key: str) -> List[str]:
    """Variants of ``key`` plus what SimLingo's paraphrase merge turns them into.

    ``dataset_generation/get_augmentations/commentary_merge_augmented.py`` replaces each key's
    first variant in JSON order, and also its lower-case form. A variant written for an earlier
    key can therefore be rewritten by a later key: "Do not accelerate" (maintain_reduced_speed)
    becomes "Do not push the pedal down". The label stays that of ``key``.
    """
    keys = list(subsentences)
    phrases = list(subsentences.get(key, ()))
    if key not in keys:
        return phrases
    out = list(phrases)
    frontier = phrases
    for later in keys[keys.index(key) + 1:]:
        variants = list(subsentences[later])
        if not variants:
            continue
        head = variants[0]
        new = []
        for p in frontier:
            if head in p:
                new += [p.replace(head, v) for v in variants]
            elif head.lower() in p:
                new += [p.replace(head.lower(), v.lower()) for v in variants]
            else:
                new.append(p)
        frontier = new
        out += new
    return list(dict.fromkeys(out))


class Lexicon:
    """Decision phrases (lower-case) -> (label, subsentence key)."""

    def __init__(self, entries: Mapping[str, tuple], variants: Optional[Mapping[str, List[str]]] = None):
        self._entries = dict(entries)
        self._variants = {k: list(v) for k, v in (variants or {}).items()}
        # longest first so "apply the brakes now" wins over "apply the brakes"
        self._by_length = sorted(self._entries, key=len, reverse=True)

    @classmethod
    def from_subsentences(cls, subsentences: Mapping[str, Iterable[str]]) -> "Lexicon":
        entries: Dict[str, tuple] = {}
        variants: Dict[str, List[str]] = {}
        for key, label in SUBSENTENCE_LABELS.items():
            for phrase in _expand_chain(subsentences, key):
                p = _norm(phrase)
                if p in entries and entries[p][0] != label:
                    raise ValueError(f"phrase {phrase!r} maps to two labels: {entries[p][0]}, {label}")
                if p not in entries:
                    entries[p] = (label, key)
                    variants.setdefault(key, []).append(" ".join(phrase.split()))
        return cls(entries, variants)

    def __len__(self) -> int:
        return len(self._entries)

    def labels(self) -> set:
        return {lab for lab, _ in self._entries.values()}

    def variants(self, key: str) -> List[str]:
        """Phrases of a subsentence key as written in SimLingo (original case, JSON order)."""
        return list(self._variants.get(key, []))

    def label_of(self, phrase: str) -> Optional[str]:
        e = self._entries.get(_norm(phrase))
        return e[0] if e else None

    def match_prefix(self, sentence: str) -> Optional[tuple]:
        """Return (phrase, label, key, n_chars) for the longest phrase starting ``sentence``."""
        s = sentence.lower()
        for p in self._by_length:
            if s.startswith(p) and _WORD_END.match(s, len(p)):
                label, key = self._entries[p]
                return p, label, key, len(p)
        return None


def default_templates_dir() -> Path:
    from drivesplit.causal.adapters.simlingo_paths import simlingo_root

    return simlingo_root() / "data" / "augmented_templates"


def load_lexicon(path: Optional[Path] = None) -> Lexicon:
    path = Path(path) if path else default_templates_dir() / "commentary_subsentence.json"
    return Lexicon.from_subsentences(json.loads(path.read_text(encoding="utf-8")))


@dataclass(frozen=True)
class Decision:
    """The decision sentence in ``text``: ``text[start:end]``; verb phrase ``text[start:verb_end]``."""

    label: str
    key: str
    start: int
    end: int
    verb_end: int


def find_decision(text: str, lexicon: Lexicon) -> Optional[Decision]:
    pos = 0
    for sent in split_sentences(text):
        start = text.index(sent, pos)
        pos = start + len(sent)
        m = lexicon.match_prefix(sent)
        if m:
            _, label, key, n = m
            return Decision(label=label, key=key, start=start, end=pos, verb_end=start + n)
    return None


def longitudinal_label(text: str, lexicon: Lexicon) -> str:
    d = find_decision(text, lexicon)
    return d.label if d else UNKNOWN


_LATERAL = re.compile(r"\bto the (left|right)\b", re.IGNORECASE)


def lateral_label(text: str) -> str:
    """left/right only for an explicit lateral manoeuvre ("Shift a bit to the right ...").

    "Turn left." / "Turn right." come from the navigation command and are not decisions.
    No local frame has a lateral manoeuvre, so this rule is untested on real data.
    """
    for sent in split_sentences(text):
        if sent.lower().startswith("turn "):
            continue
        m = _LATERAL.search(sent)
        if m:
            return m.group(1).lower()
    return "straight"


def is_committed(label: str) -> bool:
    return label in COMMITTED
