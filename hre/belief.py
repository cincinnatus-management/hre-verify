"""hre.belief - probabilistic and evidential belief.

Bayes: discrete factors with CPTs, exact enumeration on small nets, belief
updating as evidence arrives. Dempster-Shafer: mass functions over the power
set, belief/plausibility intervals, Dempster's rule of combination with
conflict normalization - ignorance is explicit, never collapsed to 50/50.
Stdlib only.
"""
from __future__ import annotations
from fractions import Fraction
from itertools import product as _iproduct
from math import exp, isfinite, log, log1p

# ---------------- Probability helpers ----------------

def _validate_weights(dist):
    if not isinstance(dist, dict) or not dist or any(isinstance(v, bool) or not isinstance(v, (int, float))
                       or not isfinite(v) or v < 0 for v in dist.values()):
        raise ValueError("distribution needs finite nonnegative numeric weights")


def normalize(dist: dict) -> dict:
    _validate_weights(dist)
    scale = max(dist.values())
    if scale <= 0:
        raise ValueError("cannot normalize a zero distribution")
    scaled = {k: v / scale for k, v in dist.items()}
    z = sum(scaled.values())
    return {k: v / z for k, v in scaled.items()}


def _log_weights(dist):
    _validate_weights(dist)
    return {key: log(value) if value else float('-inf') for key, value in dist.items()}


def _logaddexp(left, right):
    if left == float('-inf'):
        return right
    if right == float('-inf'):
        return left
    upper, lower = max(left, right), min(left, right)
    return upper + log1p(exp(lower - upper))


def _log_total(weights):
    total = float('-inf')
    for weight in weights:
        total = _logaddexp(total, weight)
    if total == float('-inf'):
        raise ValueError('Evidence has zero probability under the supplied model.')
    return total


def _normalize_log_weights(weights):
    # Scale before exponentiating; retain genuine zeros and never clamp rare
    # positive joint mass to an arbitrary minimum or a uniform distribution.
    peak = max(weights.values())
    if peak == float('-inf'):
        raise ValueError('Evidence has zero probability under the supplied model.')
    return normalize({key: exp(value - peak) for key, value in weights.items()})


def update_beliefs(prior, likelihoods, evidence):
    """Bayesian updating under explicitly conditionally independent reports.

    Keep all intermediate weights in log space: an unlikely hypothesis may
    regain support after later evidence. Only the final distribution is float.
    """
    weights = _log_weights(prior)
    if not isinstance(likelihoods, dict) or not isinstance(evidence, list):
        raise ValueError('Supply named likelihood mappings and a list of evidence names.')
    for name, likelihood in likelihoods.items():
        if not isinstance(likelihood, dict) or set(likelihood) != set(prior):
            raise ValueError(f'Likelihood {name!r} must cover exactly the prior hypotheses.')
        if any(isinstance(p, bool) or not isinstance(p, (int, float))
               or not isfinite(p) or not 0 <= p <= 1 for p in likelihood.values()):
            raise ValueError(f'Likelihood {name!r} must contain probabilities from 0 to 1.')
    for name in evidence:
        if not isinstance(name, str) or name not in likelihoods:
            raise ValueError(f'Evidence {name!r} requires an explicit likelihood mapping.')
        increments = _log_weights(likelihoods[name])
        weights = {hypothesis: value + increments[hypothesis] for hypothesis, value in weights.items()}
    return _normalize_log_weights(weights)

# ---------------- Bayesian factor (CPT) ----------------

class Factor:
    """P(child | parents) as a dict: {parent_value_tuple_or_(): {child_value: p}}.
    Deterministic shortcuts allowed; rows are normalized on use."""
    def __init__(self, child: str, parents: tuple, table: dict):
        self.child = child
        self.parents = tuple(parents)
        self.table = table

    def row(self, pvals) -> dict:
        key = pvals if len(self.parents) > 1 else (pvals[0] if self.parents else ())
        if len(self.parents) == 1:
            key = pvals[0]
        elif not self.parents:
            key = ()
        else:
            key = tuple(pvals)
        return normalize(self.table[key])

    def log_row(self, pvals) -> dict:
        """Normalized CPT weights without underflowing before inference."""
        key = tuple(pvals) if len(self.parents) > 1 else (pvals[0] if self.parents else ())
        weights = _log_weights(self.table[key])
        total = _log_total(weights.values())
        return {value: weight - total for value, weight in weights.items()}

    def __repr__(self):
        return f"P({self.child} | {self.parents})"


class BayesNet:
    """Small discrete net; enumeration inference (fine for demo-scale models)."""

    def __init__(self, domains: dict, factors: list):
        self.domains = domains                      # {var: [values]}
        self.factors = factors                      # [Factor]
        validate_model(domains, factors)
        self.children: dict[str, list] = {}
        for f in factors:
            self.children.setdefault(f.child, []).append(f)

    def posterior(self, query: str, evidence: dict) -> dict:
        """Enumerate all worlds consistent with evidence; return P(query|evidence)."""
        return enumerate_posterior(self.domains, self.factors, query, evidence)


def validate_model(domains, factors, exempt=()):
    """Validate a finite DAG and its complete CPTs, including deterministic rows."""
    if not isinstance(domains, dict) or not domains:
        raise ValueError("model needs named finite domains")
    for name, values in domains.items():
        if not isinstance(name, str) or not values or len(set(values)) != len(values):
            raise ValueError("each model variable needs a nonempty unique domain")
    by_child = {}
    for f in factors:
        if f.child not in domains or f.child in by_child:
            raise ValueError("each modeled variable needs exactly one factor")
        if len(set(f.parents)) != len(f.parents) or any(p not in domains or p == f.child for p in f.parents):
            raise ValueError("factor parents must be distinct other model variables")
        by_child[f.child] = f
        for parents in _iproduct(*(domains[p] for p in f.parents)):
            row = f.row(parents)
            if set(row) != set(domains[f.child]):
                raise ValueError("every CPT row must cover exactly the child domain")
    missing = set(domains) - set(by_child) - set(exempt)
    if missing:
        raise ValueError("missing model factor(s): " + ", ".join(sorted(missing)))
    pending = {f.child: set(f.parents) for f in factors}
    resolved = set(domains) - set(by_child)
    while pending:
        ready = {child for child, parents in pending.items() if parents <= resolved}
        if not ready:
            raise ValueError("model factors must form an acyclic graph")
        resolved.update(ready)
        pending = {child: parents for child, parents in pending.items() if child not in ready}


def enumerate_posterior(domains, factors, query, evidence, intervened=()):
    """Exact ancestor-reduced inference; pinned queries and zero support preserved.

    A normalized node outside the ancestors of query/evidence can be summed
    out leaf-first to one. Keep every evidence ancestor, even in a disconnected
    component: impossible evidence still makes conditioning undefined. Validate
    the full authored model before removing any inference-only nuisance nodes.
    """
    validate_model(domains, factors, exempt=intervened)
    if query not in domains or any(v not in domains or value not in domains[v]
                                   for v, value in evidence.items()):
        raise ValueError("query/evidence must belong to the declared model domains")
    if any(v not in evidence for v in intervened):
        raise ValueError("each intervention needs a pinned value")
    by_child = {factor.child: factor for factor in factors}
    relevant = {query} | set(evidence)
    frontier = list(relevant)
    while frontier:
        factor = by_child.get(frontier.pop())
        if factor is not None:
            for parent in factor.parents:
                if parent not in relevant:
                    relevant.add(parent)
                    frontier.append(parent)
    active_factors = [factor for factor in factors if factor.child in relevant]
    hidden = [v for v in domains if v in relevant and v not in evidence]
    acc = {value: float('-inf') for value in domains[query]}
    for combo in _iproduct(*(domains[v] for v in hidden)):
        world = dict(evidence)
        world.update(zip(hidden, combo))
        weight = 0.0
        for f in active_factors:
            weight += f.log_row(tuple(world[p] for p in f.parents))[world[f.child]]
        acc[world[query]] = _logaddexp(acc[world[query]], weight)
    return _normalize_log_weights(acc)

# ---------------- Dempster-Shafer ----------------

class MassFunction:
    """mass: {frozenset(hypotheses): weight}, weights >= 0, sum = 1.
    A singleton {h} is certainty about h; the full set is ignorance.
    Retain exact parsed-decimal masses internally; m is a float projection.
    Input sums within the existing 1e-9 tolerance are normalized exactly."""
    def __init__(self, mass: dict):
        if not isinstance(mass, dict) or not mass:
            raise ValueError("mass function needs nonempty focal sets and weights")
        m = {}
        for key, weight in mass.items():
            focal = frozenset(key)
            if isinstance(weight, bool) or not isinstance(weight, (int, float, Fraction)) or not isfinite(weight) or weight < 0:
                raise ValueError("mass weights must be finite and nonnegative")
            if not focal and weight:
                raise ValueError("normalized Dempster-Shafer mass on the empty set must be zero")
            if weight:
                exact = weight if isinstance(weight, Fraction) else Fraction(str(weight))
                m[focal] = m.get(focal, Fraction(0)) + exact
        z = sum(m.values())
        if abs(z - 1) > Fraction('1e-9'):
            raise ValueError(f"mass must sum to 1, got {z}")
        self._mass = {key: value / z for key, value in m.items()}
        self.m = {key: float(value) for key, value in self._mass.items()}
        self.combination_survival = Fraction(1)

    def belief(self, h) -> float:
        """bel(H) = sum of mass committed to subsets of H (lower bound)."""
        H = frozenset(h)
        return float(sum(w for s, w in self._mass.items() if s <= H))

    def plausibility(self, h) -> float:
        """pl(H) = 1 - bel(not H) (upper bound). [bel, pl] is the uncertainty interval."""
        H = frozenset(h)
        return float(sum(w for s, w in self._mass.items() if s & H))

    def interval(self, h):
        return (self.belief(h), self.plausibility(h))

    @classmethod
    def vacuous(cls, frame) -> "MassFunction":
        """All mass on the full frame: maximal ignorance."""
        return cls({frozenset(frame): 1.0})

    def combine(self, other: "MassFunction") -> tuple["MassFunction", float]:
        """Dempster's rule: orthogonal sum with conflict normalization.
        Conflict K measures how much the sources disagree; it is reported so
        'the sources fight' is visible, not hidden in the numbers. The returned
        K is a float projection; the result's combination_survival is exact."""
        acc: dict[frozenset, Fraction] = {}
        for s1, w1 in self._mass.items():
            for s2, w2 in other._mass.items():
                inter = s1 & s2
                if inter:
                    acc[inter] = acc.get(inter, Fraction(0)) + w1 * w2
        survival = sum(acc.values(), Fraction(0))
        if not survival:
            raise ValueError("total conflict: sources are irreconcilable")
        combined = MassFunction({key: value / survival for key, value in acc.items()})
        combined.combination_survival = survival
        return combined, float(1 - survival)

    def __repr__(self):
        return "Mass(" + ", ".join(
            f"{{{','.join(sorted(s)) or '∅'}}}:{w:.3f}" for s, w in sorted(
                self.m.items(), key=lambda kv: -kv[1])) + ")"
