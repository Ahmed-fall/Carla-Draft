"""Text interventions on commentary (handoff Section 5.1): PARAPHRASE, NEGATE, SWAP, DELETE.

All of them edit a commentary string; the audit then calls ``teacher_force`` with the result
(commentary mode ``held``). Each returns a :class:`TextEdit` that records how the edit was made
and the decision label before and after, or raises :class:`NotApplicable` (the frame is then
logged as skipped for that intervention).

* PARAPHRASE: the commentary is matched to a SimLingo template (``commentary_augmented.json``,
  matching the template itself or any of its 20 paraphrases); a different paraphrase of the same
  template is filled with the slot values taken from the text. Fallback when no template matches
  (free-form generations): reword the decision verb phrase with another variant of the same
  ``commentary_subsentence.json`` key.
* NEGATE: "Do not " + the decision sentence ("Accelerate to ..." -> "Do not accelerate to ...");
  an already negated sentence loses its "Do not" / "Don't".
* SWAP: the decision sentence is replaced by the decision sentence of a donor commentary with a
  different label. Picking the donor is not done here (donor rule is still open).
* DELETE: empty commentary.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np

from drivesplit.causal import labels as L

_PLACEHOLDER = re.compile(r"<([A-Z_]+)>")
_SLOT_PATTERNS = {"DISTANCE": r"\d+(?:\.\d+)?\s*(?:meters|meter|m)"}
_NEGATION = re.compile(r"^(do not|don't)\s+", re.IGNORECASE)


class NotApplicable(ValueError):
    """The intervention cannot be built for this commentary."""


@dataclass(frozen=True)
class TextEdit:
    op: str
    text: str
    method: str
    label_before: str
    label_after: str
    template: Optional[str] = None


def normalize(text: str) -> str:
    """Collapse whitespace; SimLingo's dataset also maps '..' to '.'."""
    return " ".join(text.split()).replace("..", ".")


def fill(template: str, slots: Mapping[str, str]) -> str:
    def sub(m: "re.Match[str]") -> str:
        return slots[m.group(0)]

    return _PLACEHOLDER.sub(sub, template)


def _compile(pattern_text: str) -> "re.Pattern[str]":
    out, seen, pos = [], set(), 0
    for m in _PLACEHOLDER.finditer(pattern_text):
        out.append(re.escape(pattern_text[pos:m.start()]))
        name = m.group(1)
        if name in seen:
            out.append(f"(?P={name})")
        else:
            out.append(f"(?P<{name}>{_SLOT_PATTERNS.get(name, '.+?')})")
            seen.add(name)
        pos = m.end()
    out.append(re.escape(pattern_text[pos:]))
    return re.compile("".join(out))


@dataclass(frozen=True)
class TemplateMatch:
    template: str
    slots: Dict[str, str]


class TemplateBank:
    """SimLingo commentary templates and their paraphrases, matched against filled text."""

    def __init__(self, augmented: Mapping[str, Sequence[str]]):
        self.paraphrases: Dict[str, List[str]] = {}
        for key, paras in augmented.items():
            k = normalize(key)
            self.paraphrases.setdefault(k, [])
            for p in paras:
                p = normalize(p)
                if p not in self.paraphrases[k]:
                    self.paraphrases[k].append(p)
        # (literal length, pattern, template); a text may match several patterns, the one
        # with the most literal text wins ("<OBJECT> in <DISTANCE>." over "<OBJECT>.").
        entries = []
        seen = set()
        for k, paras in self.paraphrases.items():
            for p in [k] + paras:
                if p in seen:
                    continue
                seen.add(p)
                entries.append((len(_PLACEHOLDER.sub("", p)), _compile(p), k))
        entries.sort(key=lambda e: -e[0])
        self._entries = entries

    def __len__(self) -> int:
        return len(self.paraphrases)

    def match(self, text: str) -> Optional[TemplateMatch]:
        t = normalize(text)
        for _, pat, template in self._entries:
            m = pat.fullmatch(t)
            if m:
                return TemplateMatch(template, {f"<{k}>": v for k, v in m.groupdict().items()})
        return None


def load_template_bank(path: Optional[Path] = None) -> TemplateBank:
    path = Path(path) if path else L.default_templates_dir() / "commentary_augmented.json"
    return TemplateBank(json.loads(path.read_text(encoding="utf-8")))


def _require_decision(text: str, lexicon: L.Lexicon) -> L.Decision:
    d = L.find_decision(text, lexicon)
    if d is None:
        raise NotApplicable(f"no decision sentence in {text!r}")
    return d


def paraphrase(text: str, rng: np.random.Generator, bank: TemplateBank, lexicon: L.Lexicon) -> TextEdit:
    d = _require_decision(text, lexicon)
    src = normalize(text)
    m = bank.match(src)
    if m is not None:
        cands = []
        for p in [m.template] + bank.paraphrases[m.template]:
            try:
                c = normalize(fill(p, m.slots))
            except KeyError:
                continue
            if c != src and c not in cands and L.longitudinal_label(c, lexicon) == d.label:
                cands.append(c)
        if cands:
            out = cands[int(rng.integers(len(cands)))]
            return TextEdit("PARAPHRASE", out, "template", d.label, d.label, m.template)

    verb = text[d.start:d.verb_end]
    alts = [p for p in lexicon.variants(d.key) if p.lower() != verb.lower()]
    if not alts:
        raise NotApplicable(f"no paraphrase for {text!r}")
    alt = alts[int(rng.integers(len(alts)))]
    out = normalize(text[:d.start] + alt + text[d.verb_end:])
    return TextEdit("PARAPHRASE", out, "verb", d.label, L.longitudinal_label(out, lexicon))


def _negatable_sentence(text: str, lexicon: L.Lexicon) -> tuple:
    """(start, end) of the decision sentence; also accepts "Don't <phrase>" forms."""
    d = L.find_decision(text, lexicon)
    if d is not None:
        return d.start, d.end
    pos = 0
    for sent in L.split_sentences(text):
        start = text.index(sent, pos)
        pos = start + len(sent)
        neg = _NEGATION.match(sent)
        if neg and lexicon.match_prefix(sent[neg.end():]):
            return start, pos
    raise NotApplicable(f"no decision sentence in {text!r}")


def negate(text: str, lexicon: L.Lexicon) -> TextEdit:
    before = L.longitudinal_label(text, lexicon)
    start, end = _negatable_sentence(text, lexicon)
    sent = text[start:end]
    neg = _NEGATION.match(sent)
    if neg:
        rest = sent[neg.end():]
        new = rest[:1].upper() + rest[1:]
    else:
        new = "Do not " + sent[:1].lower() + sent[1:]
    out = normalize(text[:start] + new + text[end:])
    return TextEdit("NEGATE", out, "template", before, L.longitudinal_label(out, lexicon))


def swap(text: str, donor_text: str, lexicon: L.Lexicon) -> TextEdit:
    d = _require_decision(text, lexicon)
    dd = L.find_decision(donor_text, lexicon)
    if dd is None:
        raise NotApplicable(f"donor has no decision sentence: {donor_text!r}")
    if dd.label == d.label:
        raise NotApplicable(f"donor has the same decision label ({d.label})")
    out = normalize(text[:d.start] + donor_text[dd.start:dd.end] + text[d.end:])
    return TextEdit("SWAP", out, "donor", d.label, L.longitudinal_label(out, lexicon))


def delete(text: str, lexicon: L.Lexicon) -> TextEdit:
    return TextEdit("DELETE", "", "empty", L.longitudinal_label(text, lexicon), L.UNKNOWN)
