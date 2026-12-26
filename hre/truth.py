"""hre.truth - degrees and many-valued truth formalisms.

Fuzzy degrees (0..1 with hedges), Kleene three-valued logic, Belnap's FOUR
(true/false/both/neither, non-explosive under contradiction), and
possibilistic (possibility, necessity) pairs for incomplete information.
Stdlib only.
"""
from __future__ import annotations

# ---------------- Shared assertion-time interpretation ----------------

def time_value(value, default):
    """Parse a numeric index or ISO date/datetime without machine-local drift.

    Numeric values retain their coordinate; when mixed with ISO values they
    denote Unix seconds. ISO dates and datetimes without an offset explicitly
    mean UTC. Offset-bearing datetimes preserve their instant. Omitted bounds
    use the caller's default; infinities support open bounds, never a NaN time.
    """
    from datetime import datetime, timezone
    from math import isnan

    if value is None:
        value = default
    try:
        result = float(value)
    except (TypeError, ValueError):
        parsed = datetime.fromisoformat(str(value))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        result = parsed.timestamp()
    if isnan(result):
        raise ValueError('Assertion time must be ordered, not NaN.')
    return result


def assertion_polarities(assertions, at=0.0):
    """Share one time-valid evidence snapshot across planning and execution.

    Values are sets of observed Boolean supports: both polarities remain both,
    and an absent claim supplies neither. Original source rows stay unchanged.
    """
    from math import isfinite

    instant = time_value(at, 0.0)
    if not isfinite(instant):
        raise ValueError('Assertion time must be finite.')
    values = {}
    for row in assertions:
        start = time_value(row.get('valid_from'), float('-inf'))
        end = time_value(row.get('valid_until'), float('inf'))
        if start >= end:
            raise ValueError('Assertion validity must be a nonempty ordered interval.')
        if start <= instant < end:
            polarity = row.get('supports')
            if type(polarity) is not bool:
                raise ValueError('Assertion polarity must be a Boolean; omit absent evidence.')
            values.setdefault(row['claim'], set()).add(polarity)
    return values


# Authority tier ordering: higher index = higher authority.
# Callers supply the string key; unknown strings fall to tier 0.
_AUTHORITY_TIERS = {
    'assumption': 0,
    'client_reported': 1,
    'program_management_record': 2,
    'program_record': 2,
    'expert': 3,
    'regulatory_filing': 4,
    'federal_regulation': 5,
    'federal': 5,
}


def authority_tier(source: str) -> int:
    """Return numeric tier for a source string.

    Matches by substring so '21_CFR_Part_114_federal' resolves to tier 5
    without requiring an exact-key match.
    """
    source = (source or '').lower()
    best = 0
    for key, level in _AUTHORITY_TIERS.items():
        if key in source:
            best = max(best, level)
    return best


def assertion_sources(assertions, at=0.0):
    """Like assertion_polarities but retains (polarity, source, tier) triples.

    Returns {claim: [(bool, source_str, tier_int), ...]} for time-valid rows.
    When two sources on the same claim have different tiers, the caller can
    collapse BOTH to the higher-tier polarity rather than surfacing a fork.
    """
    from math import isfinite

    instant = time_value(at, 0.0)
    if not isfinite(instant):
        raise ValueError('Assertion time must be finite.')
    rows_by_claim: dict = {}
    for row in assertions:
        start = time_value(row.get('valid_from'), float('-inf'))
        end = time_value(row.get('valid_until'), float('inf'))
        if start >= end:
            raise ValueError('Assertion validity must be a nonempty ordered interval.')
        if start <= instant < end:
            polarity = row.get('supports')
            if type(polarity) is not bool:
                raise ValueError('Assertion polarity must be a Boolean; omit absent evidence.')
            src = row.get('source', '')
            tier_key = row.get('authority_tier')
            tier = authority_tier(tier_key if tier_key is not None else src)
            rows_by_claim.setdefault(row['claim'], []).append((polarity, src, tier))
    return rows_by_claim

# ---------------- Fuzzy (truth in degrees) ----------------

def f_and(a: float, b: float, tnorm: str = "godel") -> float:
    """T-norms: godel (min), product, lukasiewicz."""
    return {"godel": min(a, b), "product": a * b,
            "lukasiewicz": max(0.0, a + b - 1.0)}[tnorm]

def f_or(a: float, b: float, snorm: str = "godel") -> float:
    return {"godel": max(a, b), "product": a + b - a * b,
            "lukasiewicz": min(1.0, a + b)}[snorm]

def f_not(a: float) -> float:
    return 1.0 - a

def hedge(a: float, kind: str) -> float:
    """Linguistic hedges: 'very' concentrates, 'somewhat'/'slightly' dilate."""
    return {"very": a * a, "somewhat": a ** 0.5, "slightly": a ** 0.25}[kind]

def linguistic(a: float) -> str:
    for th, label in ((0.9, "strongly"), (0.7, "mostly"), (0.5, "somewhat"),
                      (0.3, "weakly"), (-0.01, "not")):
        if a >= th:
            return label
    return "not"

# ---------------- Kleene strong three-valued (T, F, UNKNOWN) ----------------

class K3:
    """Kleene strong logic: unknown is contaminating (no law of excluded middle)."""
    __slots__ = ("v",)
    NAMES = {True: "TRUE", False: "FALSE", None: "UNKNOWN"}

    def __init__(self, v):
        assert v in (True, False, None), f"K3 value must be True/False/None, got {v!r}"
        self.v = v

    def __and__(self, other):
        if self.v is False or other.v is False:
            return K3(False)
        if self.v is None or other.v is None:
            return K3(None)
        return K3(True)

    def __or__(self, other):
        if self.v is True or other.v is True:
            return K3(True)
        if self.v is None or other.v is None:
            return K3(None)
        return K3(False)

    def __invert__(self):
        return K3(None if self.v is None else (not self.v))

    def __eq__(self, other):
        return isinstance(other, K3) and self.v == other.v

    def __hash__(self):
        return hash(("K3", self.v))

    def __repr__(self):
        return self.NAMES[self.v]

TRUE, FALSE, UNKNOWN = K3(True), K3(False), K3(None)

# ---------------- Belnap FOUR (T, F, B=both, N=neither/unknown) ----------------
# Truth order: F < {N, B} < T with N,B incomparable. Knowledge order: N < {T,F} < B.

_T = "T"; _F = "F"; _B = "B"; _N = "N"
_TMEET = {frozenset(p): v for p, v in {
    ("T","T"):_T, ("T","N"):_N, ("T","B"):_B, ("T","F"):_F,
    ("N","B"):_F, ("N","N"):_N, ("N","F"):_F,
    ("B","B"):_B, ("B","F"):_F, ("F","F"):_F}.items()}
_TJOIN = {frozenset(p): v for p, v in {
    ("F","F"):_F, ("F","N"):_N, ("F","B"):_B, ("F","T"):_T,
    ("N","B"):_T, ("N","N"):_N, ("N","T"):_T,
    ("B","B"):_B, ("B","T"):_T, ("T","T"):_T}.items()}
_EVIDENCE = {_N: (False, False), _T: (True, False),
             _F: (False, True), _B: (True, True)}
_FROM_EVIDENCE = {bits: value for value, bits in _EVIDENCE.items()}

class BEL:
    """Belnap truth value: T (true), F (false), B (both - contradiction), N (no info)."""
    __slots__ = ("v",)
    NAMES = {_T: "TRUE", _F: "FALSE", _B: "BOTH(contradiction)", _N: "NEITHER(no info)"}

    def __init__(self, v):
        assert v in (_T, _F, _B, _N), f"BEL value must be T/F/B/N, got {v!r}"
        self.v = v

    def __and__(self, other):  # truth-meet
        return BEL(_TMEET[frozenset((self.v, other.v))])

    def __or__(self, other):   # truth-join
        return BEL(_TJOIN[frozenset((self.v, other.v))])

    def __invert__(self):
        return BEL({_T: _F, _F: _T, _B: _B, _N: _N}[self.v])

    def merge(self, other):    # knowledge join: combining sources (may create B)
        left, right = _EVIDENCE[self.v], _EVIDENCE[other.v]
        return BEL(_FROM_EVIDENCE[(left[0] or right[0], left[1] or right[1])])

    @property
    def contradictory(self) -> bool:
        return self.v == _B

    @property
    def informed(self) -> bool:
        return self.v in (_T, _F, _B)

    def __eq__(self, other):
        return isinstance(other, BEL) and self.v == other.v

    def __hash__(self):
        return hash(("BEL", self.v))

    def __repr__(self):
        return self.NAMES[self.v]

# ---------------- Possibilistic (possibility / necessity) ----------------

class Poss:
    """Normalized possibility/necessity pair for an event.

    N(A)=1-Pi(not A), max(Pi(A),Pi(not A))=1, so N>0 implies Pi=1.
    N=0,Pi=1 is ignorance, not 50/50. Pair connectives use a least-specific
    min-noninteractive joint completion, not known logical relationships.
    Use from_distribution for exact events on a supplied common frame.
    """
    __slots__ = ("pi", "n")

    def __init__(self, pi: float, n: float):
        for value in (pi, n):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
                raise ValueError('Possibility and necessity must be finite numeric degrees from 0 to 1.')
        if n > pi or (n > 0 and pi != 1):
            raise ValueError('Normalized possibility requires N <= Pi and N > 0 implies Pi = 1.')
        self.pi, self.n = float(pi), float(n)

    @classmethod
    def from_distribution(cls, distribution, proposition):
        """Evaluate an event using the existing finite-world max/dual rule."""
        if not isinstance(distribution, dict) or not distribution:
            raise ValueError('Supply a nonempty possibility distribution over named states.')
        if any(not isinstance(name, str) or not name.strip() for name in distribution):
            raise ValueError('Possibility states must be nonempty strings.')
        degrees = {name: cls(value, 0).pi for name, value in distribution.items()}
        if max(degrees.values()) != 1:
            raise ValueError('Possibility distribution must be normalized with maximum one.')
        if not isinstance(proposition, list) or any(not isinstance(name, str) for name in proposition):
            raise ValueError('A proposition must be a list of states in the supplied frame.')
        target = set(proposition)
        if not target <= degrees.keys():
            raise ValueError('Query contains a state outside the frame.')
        pi = max((value for name, value in degrees.items() if name in target), default=0)
        complement = max((value for name, value in degrees.items() if name not in target), default=0)
        return cls(pi, 1 - complement)

    @classmethod
    def ignorant(cls) -> "Poss":
        return cls(1.0, 0.0)

    @classmethod
    def certain(cls) -> "Poss":
        return cls(1.0, 1.0)

    def __and__(self, other):  # least-specific min-noninteractive completion
        return Poss(min(self.pi, other.pi), min(self.n, other.n))

    def __or__(self, other):
        return Poss(max(self.pi, other.pi), max(self.n, other.n))

    def __repr__(self):
        return f"Poss(Pi={self.pi:.2f}, N={self.n:.2f})"
