"""Exploration: when an answer can be many things, search the space of possibilities mechanically.

A request is open when its answer is a design, a plan or a set of options rather than a true/false
or a pick among supplied alternatives. Exploring it means four computable steps, none of which is a
model's judgement:

  1. the space: every combination of the dimensions' values (a morphological box), enumerated
     exactly, or sampled evenly when it is too large to enumerate;
  2. feasibility: combinations that break a supplied rule are removed and counted;
  3. diversity: from the feasible combinations, pick the k most different from one another
     (greedy max-min selection under normalized Hamming distance), each with its novelty, the
     distance to its nearest other pick;
  4. coverage: quality-diversity elites over two descriptor dimensions (one best candidate per
     cell of the grid, MAP-Elites style), and the share of feasible cells the picks reach.

Quality is used only when objectives with supplied per-value scores are given; otherwise the
selection is by diversity alone and says so. Dimensions and values may be proposed by a translator;
the result keeps them labelled as proposals, and numbers are never invented here.
"""
from __future__ import annotations

import itertools
import math

MAX_ENUMERATED = 50_000


def _space(dimensions: dict) -> tuple[list[dict], int, bool]:
    names = sorted(dimensions)
    sizes = [len(dimensions[n]) for n in names]
    total = math.prod(sizes)
    if total <= MAX_ENUMERATED:
        return [dict(zip(names, combo)) for combo in itertools.product(*(dimensions[n] for n in names))], total, True
    # Even, deterministic sample: walk the index space with a stride coprime to its size.
    stride = next(s for s in range(int(total / MAX_ENUMERATED) | 1, total) if math.gcd(s, total) == 1)
    picks = []
    for i in range(MAX_ENUMERATED):
        index, combo = (i * stride) % total, []
        for size, name in zip(reversed(sizes), reversed(names)):
            index, j = divmod(index, size)
            combo.append((name, dimensions[name][j]))
        picks.append(dict(reversed(combo)))
    return picks, total, False


def _matches(candidate: dict, pattern: dict) -> bool:
    return all(candidate.get(k) in (v if isinstance(v, list) else [v]) for k, v in pattern.items())


def _distance(a: dict, b: dict) -> float:
    keys = set(a) | set(b)
    return sum(a.get(k) != b.get(k) for k in keys) / len(keys) if keys else 0.0


def _quality(candidate: dict, objectives: dict) -> float | None:
    """Sum of supplied per-value scores, oriented so higher is better; None when none apply."""
    total, used = 0.0, False
    for spec in objectives.values():
        sign = -1.0 if spec.get("direction") == "min" else 1.0
        for dim, scores in (spec.get("scores") or {}).items():
            if candidate.get(dim) in scores:
                total += sign * float(scores[candidate[dim]])
                used = True
    return total if used else None


def exploration(dimensions, constraints=None, objectives=None, k=5, descriptors=None, include=None):
    """Explore the possibilities an open request admits.
    dimensions: {dimension: [values]} (at least two dimensions, at least two values each).
    constraints: [{"forbid": {dim: value or [values]}} | {"require": {dim: value or [values]}}];
      a candidate matching every key of a forbid pattern is removed; one failing a require is removed.
    objectives: {name: {"direction": "max"|"min", "scores": {dim: {value: number}}}}; optional,
      and only with supplied numbers.
    k: how many distinct candidates to select. descriptors: two dimensions for the coverage grid
      (default: the two with the most values). include: candidates the person already named,
      always kept and counted as picks.
    Returns the selected candidates with novelty and quality, the space size, how many were
    removed by rules, pairwise diversity, coverage of the descriptor grid and its elites."""
    if not isinstance(dimensions, dict) or len(dimensions) < 2 or any(
            not isinstance(v, list) or len(set(map(str, v))) < 2 for v in dimensions.values()):
        raise ValueError("exploration needs at least two dimensions, each with at least two distinct values")
    k = max(2, int(k))
    constraints, objectives = constraints or [], objectives or {}
    space, size, exact = _space({d: list(dict.fromkeys(v)) for d, v in dimensions.items()})
    feasible = []
    removed = 0
    for c in space:
        if any("forbid" in r and _matches(c, r["forbid"]) for r in constraints) or any(
                "require" in r and not _matches(c, r["require"]) for r in constraints):
            removed += 1
            continue
        feasible.append(c)
    if not feasible:
        return {"space_size": size, "enumerated": exact, "removed_by_rules": removed, "feasible": 0,
                "selected": [], "diversity": None, "coverage": None, "elites": [],
                "finding": "Every combination breaks a supplied rule: the rules leave no possibility."}

    scored = [(c, _quality(c, objectives)) for c in feasible]
    has_quality = any(q is not None for _, q in scored)
    # Seed: named candidates first, then the best by quality (or the first feasible one).
    picks = [dict(c) for c in (include or []) if isinstance(c, dict)]
    if not picks:
        picks.append(max(scored, key=lambda cq: (cq[1] if cq[1] is not None else -math.inf))[0] if has_quality
                     else feasible[0])
    pool = [c for c in feasible if c not in picks]
    while len(picks) < k and pool:
        # Farthest point from everything picked so far; quality breaks ties.
        best = max(pool, key=lambda c: (min(_distance(c, p) for p in picks),
                                        _quality(c, objectives) if has_quality and _quality(c, objectives) is not None else 0))
        picks.append(best)
        pool.remove(best)

    selected = []
    for i, c in enumerate(picks):
        others = [p for j, p in enumerate(picks) if j != i]
        selected.append({"candidate": c,
                         "novelty": round(min((_distance(c, o) for o in others), default=1.0), 4),
                         "quality": _quality(c, objectives)})
    pair = [_distance(a, b) for a, b in itertools.combinations(picks, 2)]
    desc = descriptors if descriptors and len(descriptors) == 2 and all(d in dimensions for d in descriptors) \
        else sorted(dimensions, key=lambda d: (-len(dimensions[d]), d))[:2]
    cells_total = len(dimensions[desc[0]]) * len(dimensions[desc[1]])
    feasible_cells, elites = {}, {}
    for c, q in scored:
        cell = (c[desc[0]], c[desc[1]])
        feasible_cells[cell] = True
        if cell not in elites or (q is not None and (elites[cell][1] is None or q > elites[cell][1])):
            elites[cell] = (c, q)
    reached = {(c[desc[0]], c[desc[1]]) for c in picks}
    return {
        "space_size": size, "enumerated": exact, "removed_by_rules": removed, "feasible": len(feasible),
        "selected": selected,
        "diversity": {"min_pairwise": round(min(pair), 4) if pair else None,
                      "mean_pairwise": round(sum(pair) / len(pair), 4) if pair else None,
                      "measure": "share of dimensions on which two candidates differ (normalized Hamming)"},
        "coverage": {"descriptors": desc, "cells": cells_total, "feasible_cells": len(feasible_cells),
                     "cells_reached_by_selection": len(reached),
                     "share_of_feasible_cells": round(len(reached) / len(feasible_cells), 4)},
        "elites": [{"cell": list(cell), "candidate": c, "quality": q} for cell, (c, q) in sorted(elites.items(), key=lambda x: str(x[0]))][:60],
        "selection": "greedy max-min diversity" + (" seeded and tie-broken by supplied quality" if has_quality
                                                    else "; no supplied scores, so diversity alone"),
        "finding": f"{len(feasible)} of {size} combinations satisfy the rules; the {len(picks)} selected differ "
                   f"on at least {round(min(pair) * 100) if pair else 0}% of dimensions from one another.",
    }


HANDLERS = {"exploration": exploration}
