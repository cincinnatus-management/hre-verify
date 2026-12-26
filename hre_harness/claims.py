"""Typed, sourced claims: the only form in which language enters the kernel.

The language model proposes claims; nothing it says is taken as true. Every claim
names its source, quotes the exact span of the source text it came from, and says
when it applies. A quote that is not literally in the source is rejected here,
mechanically, before the kernel ever sees it (an elided or recased quote is located and
replaced by the source's own text, so the stored span is always literal).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict

KINDS = {
    "assertion",    # a source says a proposition is true or false
    "instruction",  # a source with authority asks for an action to be done or stopped
    "norm",         # obligation / permission / prohibition, possibly conditional
    "preference",   # an objective and its direction (max / min)
    "receipt",      # observed runtime evidence that something happened
}
MODALITIES = {"O", "P", "F"}


@dataclass
class Claim:
    kind: str
    proposition: str                 # snake_case atom, e.g. "build_harness"
    source: str                      # entry id / tool call id / peer name
    authority: str = "peer"          # owner | peer | tool | model
    span: str = ""                   # exact quote from the source text
    start: int = -1                  # span offset in the source text
    supports: bool = True            # assertion polarity / instruction do(True) vs stop(False)
    modality: str = ""               # norm only: O, P, F
    when: str = "true"               # norm only: condition atom
    priority: int = 0
    at: float = 0.0                  # time the claim starts to apply (epoch seconds)
    until: float | None = None
    interpreter: str = ""            # model that extracted it
    notes: str = ""
    satisfied_by: str = "action"     # obligation evidence: "action" needs a runtime receipt,
                                     # "answer" is met by the final answer, never by a tool call
    source_reference: dict | None = None  # validated file/page coordinates for a selected source
    entails: list = field(default_factory=list)  # instruction only: other acts doing this necessarily does

    def to_dict(self):
        result = asdict(self)
        if result["source_reference"] is None:
            del result["source_reference"]
        return result


@dataclass
class Rejected:
    claim: dict
    reason: str


@dataclass
class Extraction:
    claims: list[Claim] = field(default_factory=list)
    rejected: list[Rejected] = field(default_factory=list)


def _locate(span: str, source_text: str) -> tuple[int, str]:
    """Find the span in the source; return (offset, the exact source text it covers) or (-1, span).

    Models shorten quotes with an ellipsis and recase a sentence's first word. Each such fragment
    must still occur in the source, in order; the stored span is then the source's own text from
    the first fragment to the last, so every stored span remains an exact quote.
    """
    start = source_text.find(span)
    if start >= 0:
        return start, span
    parts = [p.strip() for p in re.split(r"\.\.\.|…", span) if p.strip()]
    if not parts:
        return -1, span
    low, pos, first = source_text.lower(), 0, -1
    for p in parts:
        at = low.find(p.lower(), pos)
        if at < 0:
            return -1, span
        first = at if first < 0 else first
        pos = at + len(p)
    return first, source_text[first:pos]


def ground(raw: dict, source_text: str, *, source: str, authority: str, at: float,
           interpreter: str) -> Claim | Rejected:
    """Turn one model-proposed claim into a Claim, or reject it with the reason."""
    kind = raw.get("kind")
    if kind not in KINDS:
        return Rejected(raw, f"unknown kind {kind!r}")
    prop = str(raw.get("proposition") or "").strip()
    if not prop or not prop.replace("_", "").isalnum():
        return Rejected(raw, "proposition must be a snake_case atom")
    span = str(raw.get("span") or "")
    if not span.strip():
        return Rejected(raw, "no quoted span")
    start, span = _locate(span, source_text)
    if start < 0:
        return Rejected(raw, "span is not an exact quote of the source")
    modality = str(raw.get("modality") or "")
    if kind == "norm" and modality not in MODALITIES:
        return Rejected(raw, "norm needs modality O, P or F")
    entails = raw.get("entails") or []
    if not isinstance(entails, list) or any(
            not isinstance(e, str) or not e.replace("_", "").isalnum() for e in entails):
        return Rejected(raw, "entails must be a list of snake_case atoms")
    supports = raw.get("supports", True)
    if type(supports) is not bool:
        return Rejected(raw, "supports must be true or false")
    return Claim(kind=kind, proposition=prop, source=source, authority=authority, span=span,
                 start=start, supports=supports, modality=modality,
                 when=str(raw.get("when") or "true"), priority=int(raw.get("priority") or 0),
                 at=at, interpreter=interpreter, notes=str(raw.get("notes") or ""),
                 satisfied_by="answer" if raw.get("satisfied_by") == "answer" else "action",
                 entails=[e for e in entails if e != prop])
