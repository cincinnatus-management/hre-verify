"""hre.operators - JSON operators for the remaining reasoning families.

Each function is one entry in HANDLERS, named exactly after its family in
hre.decision.FAMILIES, so the shared workbench host can merge every operator
module with one dict update. Contracts are JSON-in / JSON-out; underlying
formalisms live in hre.truth, hre.belief and hre.explanation. No LLM, no
invented evidence: every input arrives explicitly from the caller.
"""
from __future__ import annotations
import ast
from fractions import Fraction as _Fraction
import json
from math import isfinite, log as _log
from hre.truth import K3, BEL, Poss, f_and, f_or, f_not, hedge, linguistic
from hre.truth import assertion_polarities as _assertion_polarities, assertion_sources as _assertion_sources
from hre.belief import MassFunction, normalize
from hre.explanation import (AbductionEngine, CausalDAG, ModelBasedDiagnoser,
                             Sign, qualitative_influence)

# ---------------- truth: Belnap status of time-indexed assertions ----------------

def truth(assertions, at=0.0, queries=None):
    """assertions: [{claim, supports: bool, valid_from?, valid_until?}], at: time
    (number or ISO date string). Optional queries name claims whose missing
    support is returned explicitly as NEITHER(no info), without asserting false.
    Existing time-valid assertions remain visible, including contradictions.
    """
    if queries is None:
        queries = []
    if not isinstance(queries, list) or any(not isinstance(q, str) or not q.strip() for q in queries):
        raise ValueError('Truth queries must be a list of nonempty claim strings.')
    if len(set(queries)) != len(queries):
        raise ValueError('Truth queries must name distinct claims.')
    values_by_claim = _assertion_polarities(assertions, at)
    for claim in queries:
        values_by_claim.setdefault(claim, set())
    return {claim: ('NEITHER(no info)' if not values else
                    'BOTH(contradiction)' if len(values) == 2 else
                    'TRUE' if True in values else 'FALSE')
            for claim, values in values_by_claim.items()}

# ---------------- fuzzy: graded membership with hedges ----------------

def _choice(value, choices, label):
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f'{label} must be one of {", ".join(choices)}; received {value!r}.')
    return value


def _degree(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ValueError(f'{label} must be a finite numeric degree from 0 to 1; received {value!r}.')
    return float(value)


_NORM_NAMES = {'min': 'godel', 'minimum': 'godel', 'max': 'godel', 'maximum': 'godel',
               'gödel': 'godel', 'goedel': 'godel', 'zadeh': 'godel', 'standard': 'godel',
               'prod': 'product', 'algebraic': 'product', 'algebraic_product': 'product',
               'probabilistic': 'product', 'probabilistic_sum': 'product',
               'łukasiewicz': 'lukasiewicz', 'bounded': 'lukasiewicz', 'bounded_sum': 'lukasiewicz'}


def fuzzy(items, operation="and", tnorm="godel", snorm="godel", hedges=None):
    """items: [{name, degree: 0..1}]. operation 'and'|'or'; optional hedges
    [{name, kind: very|somewhat|slightly}] applied before combining.
    tnorm/snorm: 'godel' (min/max), 'product' (algebraic), 'lukasiewicz' (bounded);
    the usual synonyms (min, minimum, zadeh, algebraic, bounded) name the same operators."""
    if isinstance(tnorm, str):
        tnorm = _NORM_NAMES.get(tnorm.strip().lower(), tnorm.strip().lower())
    if isinstance(snorm, str):
        snorm = _NORM_NAMES.get(snorm.strip().lower(), snorm.strip().lower())
    _choice(operation, ('and', 'or'), 'Fuzzy operation')
    _choice(tnorm, ('godel', 'product', 'lukasiewicz'), 'Fuzzy tnorm')
    _choice(snorm, ('godel', 'product', 'lukasiewicz'), 'Fuzzy snorm')
    if not isinstance(items, list) or not items:
        raise ValueError('Fuzzy items must be a nonempty list of named degrees.')
    degs = {}
    for it in items:
        if not isinstance(it, dict) or not isinstance(it.get('name'), str) or not it['name'].strip():
            raise ValueError('Each fuzzy item requires a nonempty name and degree.')
        name = it['name']
        if name in degs:
            raise ValueError(f'Fuzzy item name {name!r} is repeated; give distinct inputs distinct names.')
        degs[name] = _degree(it.get('degree'), f'Fuzzy degree for {name!r}')
    if hedges is None:
        hedges = []
    if not isinstance(hedges, list):
        raise ValueError('Fuzzy hedges must be a list of named hedge choices.')
    h = {}
    for item in hedges:
        if not isinstance(item, dict) or not isinstance(item.get('name'), str) or item['name'] not in degs:
            raise ValueError('Each fuzzy hedge must name an existing fuzzy item.')
        name = item['name']
        if name in h:
            raise ValueError(f'Fuzzy hedge for {name!r} is repeated; supply one hedge per item.')
        h[name] = _choice(item.get('kind'), ('very', 'somewhat', 'slightly'), 'Fuzzy hedge kind')
        degs[name] = hedge(degs[name], h[name])
    vals = list(degs.values())
    combined = vals[0]
    for v in vals[1:]:
        combined = f_and(combined, v, tnorm) if operation == "and" else f_or(combined, v, snorm)
    return {"degrees": degs, "hedged": h,
            "combined": round(combined, 4), "linguistic": linguistic(combined),
            "operation": operation, "tnorm": tnorm if operation == "and" else snorm}

# ---------------- bayes: single-event updating ----------------

def bayes(prior, likelihoods, evidence):
    """prior {h: weight}; likelihoods {evidence_name: {h: p}}; evidence [names].
    Reports are assumed conditionally independent given each hypothesis.
    Each likelihood must use EVERY SAME hypothesis key as prior. A likelihood
    keyed by another report's states is a dependency CPT, represented instead
    by bayesian_network's node factors. Preserve a supplied dependency graph
    with bayesian_network even if one observation allows a simpler calculation.
    """
    from hre.belief import update_beliefs
    return {"posterior": update_beliefs(prior, likelihoods, evidence),
            "applied": list(evidence)}

# ---------------- bayesian_network: exact conditional inference ----------------

def bayesian_network(domains, factors, query, evidence=None):
    """Exact conditional inference in a supplied discrete Bayesian network
    (domains, CPT factors); P(query | evidence) by enumeration.

    domains maps each variable to its list of possible state strings. Each
    factor is {child: variable_name, parents: [variable_names], table: {...}}.
    The table maps parent-state keys to distributions over the child's states.
    For a root (parents=[]), use the table key "". For one parent use its
    state string; for multiple parents join states with | in parents order.
    Example: domains={"A":["on","off"],"B":["on","off"]}, factors=[
      {"child":"A","parents":[],"table":{"":{"on":0.3,"off":0.7}}},
      {"child":"B","parents":["A"],"table":{
        "on":{"on":0.9,"off":0.1},"off":{"on":0.2,"off":0.8}}}].
    query="A" and evidence={"B":"on"} ask P(A|B=on). Supply each node's
    complete conditional distribution from the person's dependency model;
    copying a report is a deterministic child, not an independent observation.
    This call belongs under data.bayesian_network with envelope intent assess.
    """
    from hre.belief import BayesNet
    fs = _factor_specs(factors, domains)
    net = BayesNet(domains, fs)
    return {"posterior": net.posterior(query, evidence or {}),
            "query": query, "evidence": evidence or {}}

# ---------------- many_valued: Kleene / Belnap expression evaluation ----------------

def _mv_eval(node, logic):
    leaves = {'true': K3(True), 'false': K3(False), 'unknown': K3(None)} if logic == 'kleene' else {
        'true': BEL('T'), 'false': BEL('F'), 'both': BEL('B'),
        'neither': BEL('N'), 'unknown': BEL('N')}
    if isinstance(node, str):
        _choice(node, tuple(leaves), f'{logic} truth value')
        return leaves[node]
    if not isinstance(node, list) or not node:
        raise ValueError('Many-valued expressions require a named truth value or a nonempty connective list.')
    op = node[0]
    _choice(op, ('and', 'or', 'not'), 'Many-valued connective')
    arity = 1 if op == 'not' else 2
    if len(node) != arity + 1:
        raise ValueError(f'Many-valued {op!r} requires exactly {arity} operand(s); received {len(node) - 1}.')
    if op == "not":
        return ~_mv_eval(node[1], logic)
    a, b = _mv_eval(node[1], logic), _mv_eval(node[2], logic)
    return (a & b) if op == "and" else (a | b)

def _mv_name(v, logic):
    return repr(v)

def many_valued(expression, logic="kleene"):
    """expression: nested ['and'|'or'|'not', a, b?]; leaves are
    'true'|'false'|'unknown' (kleene) or additionally 'both'|'neither' (belnap).
    Contradictions do not explode: Belnap AND(both, false) = false."""
    _choice(logic, ('kleene', 'belnap'), 'Many-valued logic')
    return {"value": _mv_name(_mv_eval(expression, logic), logic), "logic": logic}

# ---------------- dempster_shafer: intervals + combination ----------------

def _mass_key(k):
    """'h' -> ('h',); '(a,b)' or ['a','b'] -> ('a','b'). Keeps scalar hypotheses
    distinct from the full frame and never explodes strings into characters."""
    if isinstance(k, str):
        s = k.strip()
        if s.startswith("(") and s.endswith(")"):
            return tuple(x.strip() for x in s[1:-1].split(",") if x.strip())
        return (s,)
    return tuple(k)


def dempster_shafer(frame, sources, hypotheses):
    """frame: [h1, h2, ...]; sources: [{mass, ...}] where each key is a single
    hypothesis, '(a,b)' a set, or the frame itself for ignorance; values are
    weights. Sources must use the declared frame. conflict_K is cumulative
    unnormalized conjunctive conflict; each normalized step is also reported.
    Independence is a caller-supplied modeling assumption, not inferred here."""
    if (not isinstance(frame, list) or not frame or
            any(not isinstance(atom, str) or not atom.strip() for atom in frame)):
        raise ValueError('Dempster-Shafer frame requires a nonempty list of named atoms.')
    universe = frozenset(frame)
    if len(universe) != len(frame):
        raise ValueError('Dempster-Shafer frame atoms must be unique.')
    if (not isinstance(hypotheses, list) or
            any(not isinstance(atom, str) or atom not in universe for atom in hypotheses)):
        raise ValueError('Dempster-Shafer hypotheses must name atoms in the declared frame.')
    if not isinstance(sources, list) or not sources:
        raise ValueError('Dempster-Shafer requires at least one source mass mapping.')
    ms = []
    for index, source in enumerate(sources):
        if not isinstance(source, dict) or not source:
            raise ValueError(f'Dempster-Shafer source {index} requires a nonempty mass mapping.')
        masses = {}
        for key, weight in source.items():
            focal = frozenset(_mass_key(key))
            if not focal <= universe:
                raise ValueError(f'Dempster-Shafer source {index} focal set {key!r} is outside the declared frame.')
            if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not isfinite(weight) or weight < 0:
                raise ValueError('Dempster-Shafer mass weights must be finite nonnegative numbers.')
            # Equivalent set spellings denote the same focal set, not competing
            # dictionary keys; preserve their total mass rather than overwrite.
            masses[focal] = masses.get(focal, _Fraction(0)) + _Fraction(str(weight))
        ms.append(MassFunction(masses))
    combined, surviving_mass, steps = ms[0], _Fraction(1), []
    total_conflict = False
    for index, mass in enumerate(ms[1:], 1):
        try:
            combined, step_conflict = combined.combine(mass)
        except ValueError as exc:
            if 'total conflict' not in str(exc):
                raise
            # Total conflict is a finding about the sources, not an engine
            # failure: the disagreement itself is the result the receipt must
            # carry (owner DS requirement: "don't know" is separate from
            # refuted; irreconcilable sources are a third, explicit outcome).
            # Stop combining; nothing after the irreconcilable pair can
            # restore agreement. (Defect: ValueError crashed the step and the
            # CLI before this change.)
            total_conflict = True
            surviving_mass = _Fraction(0)
            steps.append({'source_index': index, 'conditional_conflict_K': 1.0,
                          'cumulative_conflict_K': 1.0,
                          'positive_surviving_mass': False})
            break
        surviving_mass *= combined.combination_survival
        steps.append({'source_index': index, 'conditional_conflict_K': round(step_conflict, 4),
                      'cumulative_conflict_K': round(float(1 - surviving_mass), 4),
                      'positive_surviving_mass': bool(surviving_mass)})
    if total_conflict:
        # No combined mass exists: no hypothesis is supported or refuted.
        # Undetermined is distinct from both ignorance (mass on the frame)
        # and from belief 0 (refuted); downstream consumers read the flag.
        return {"intervals": {h: {"belief": None, "plausibility": None,
                                  "status": "undetermined_total_conflict"}
                              for h in hypotheses},
                "conflict_K": 1.0,
                "conflict_steps": steps,
                "positive_surviving_mass": False,
                "total_conflict": True,
                "uncombined_source_count": len(ms) - 1 - len(steps),
                "last_step_conflict_K": steps[-1]['conditional_conflict_K'] if steps else 0.0,
                "ignorance_mass": 0.0,
                "frame": list(frame),
                "combined_mass": {},
                "numerical_semantics": "Exact parsed-decimal mass combination. Sources are irreconcilable: zero surviving mass after conjunctive combination. The intervals are undetermined (not refuted, not ignorant); the reported conflict IS the finding.",
                }
    return {"intervals": {h: {"belief": round(combined.belief([h]), 4),
                              "plausibility": round(combined.plausibility([h]), 4)}
                          for h in hypotheses},
            "total_conflict": False,
            "conflict_K": round(float(1 - surviving_mass), 4),
        "conflict_steps": steps,
        "positive_surviving_mass": bool(surviving_mass),
        "log_surviving_mass": _log(surviving_mass.numerator) - _log(surviving_mass.denominator),
        "numerical_semantics": "Exact parsed-decimal mass combination; accepted source sums are normalized within 1e-9 tolerance. Float/4-decimal displays may round positive mass to zero or conflict to one; positive_surviving_mass distinguishes this from total conflict.",
        "last_step_conflict_K": steps[-1]['conditional_conflict_K'] if steps else 0.0,
        "ignorance_mass": round(combined.m.get(universe, 0.0), 4),
        "frame": list(frame),
        "combined_mass": {(",".join(sorted(s)) or "empty"): round(w, 4)
                          for s, w in combined.m.items()}}

# ---------------- possibility: possibility/necessity pairs ----------------

def possibility(pairs=None, operation="and", *, distribution=None, proposition=None):
    """Exact event measures on a normalized distribution, or labeled pair completion.

    distribution/proposition reuse the existing finite-world contract. Pair
    min/max aggregation is a least-specific min-noninteractive completion, not
    evidence that named propositions are logically compatible or independent.
    """
    _choice(operation, ('and', 'or'), 'Possibility operation')
    if distribution is not None or proposition is not None:
        if pairs is not None or operation != 'and':
            raise ValueError('Use distribution/proposition or pair aggregation, not a mixture.')
        result = Poss.from_distribution(distribution, proposition)
        return {"possibility": result.pi, "necessity": result.n,
                "ignorance_explicit": result.n < result.pi,
                "semantics": "Exact event measures on the supplied normalized possibility distribution, not additive probability."}
    if not isinstance(pairs, list) or not pairs:
        raise ValueError('Possibility pairs must be a nonempty list of pi/n degrees.')
    ps = []
    for pair in pairs:
        if not isinstance(pair, dict):
            raise ValueError('Each possibility pair requires numeric pi and n degrees.')
        pi = _degree(pair.get('pi'), 'Possibility pi')
        n = _degree(pair.get('n'), 'Necessity n')
        ps.append(Poss(pi, n))
    acc = ps[0]
    for p in ps[1:]:
        acc = (acc & p) if operation == "and" else (acc | p)
    return {"combined": repr(acc), "operation": operation,
            "possibility": acc.pi, "necessity": acc.n,
            "ignorance_explicit": acc.n < acc.pi,
            "joint_assumption": "min_noninteractive" if len(ps) > 1 else None,
            "semantics": ("Least-specific min-noninteractive joint completion of supplied marginals; use a shared distribution for logical dependencies."
                          if len(ps) > 1 else "A supplied normalized possibility/necessity pair, not additive probability.")}

# ---------------- revision: shared literal and finite-model engines ----------------

def revision(beliefs, add=None, entrenchment=1.0, *, atoms=None, incoming=None, syntax='json', queries=None):
    """Signed-literal base revision or finite propositional Dalal revision.

    atoms/beliefs/incoming uses the shared model-distance reasoner. The legacy
    beliefs/add contract uses explicit literal replacement; its entrenchment
    values are retained metadata, not a ranked contraction policy or full AGM.
    syntax='propositional' uses hre.revision's documented formula-string grammar
    with beliefs as a list and incoming as one formula; atoms may be inferred.
    For this syntax, supply the new information as the incoming string and
    omit add entirely (its default None selects no legacy literal addition).
    Supply only arguments needed for the chosen representation. Entrenchment
    does not affect formula-world distance; it belongs to the legacy contract.
    The explicit syntax preserves existing JSON atom identifiers and contracts.

    For conditional entailment without changing beliefs, use syntax='json',
    atoms=[atom names], beliefs=[JSON formulas], and queries={query_name: JSON formula}.
    At the request level, set intent='assess'. Do not pass intent to revision;
    leave incoming and add absent.
    JSON formulas are atom strings, {not:formula}, {and:[formulas]}, or
    {or:[formulas]}; encode A implies B as {or:[{not:A},B]}.
    Conditional query antecedents belong inside their query formula, while
    beliefs contains only original supplied premises. Every original-theory
    model is checked; outputs distinguish ENTAILED/REFUTED/UNDETERMINED.
    """
    if queries is not None:
        if syntax != 'json' or add is not None or incoming is not None:
            raise ValueError('Theory queries use JSON formulas with incoming and add absent.')
        if not isinstance(queries, dict) or not queries or any(not isinstance(k, str) or not k for k in queries):
            raise ValueError('Theory queries require a nonempty query-name to JSON-formula mapping.')
        if not isinstance(atoms, list) or not atoms:
            raise ValueError('Theory queries require an explicit nonempty atoms list.')
        from hre.revision import _json_theory_queries
        return _json_theory_queries(atoms, beliefs, queries)
    if syntax == 'propositional':
        if add is not None:
            raise ValueError('Propositional formula revision uses incoming, separately from literal add.')
        from hre.revision import belief_revision
        result = belief_revision(beliefs=beliefs, incoming=incoming, atoms=atoms)
        if result['status'] == 'invalid_input':
            raise ValueError('Invalid propositional revision input: ' + json.dumps(result))
        return result
    if syntax != 'json':
        raise ValueError("Revision syntax must be json or propositional.")
    from hre.deliberation import BeliefBase, revise_models
    if atoms is not None or incoming is not None:
        if atoms is None or incoming is None or add is not None:
            raise ValueError('Finite-model revision requires atoms and incoming, separately from literal add.')
        return revise_models(atoms, beliefs, incoming)
    if not isinstance(beliefs, dict) or not isinstance(add, dict):
        raise ValueError('Literal revision requires a belief mapping and an add object.')
    base = BeliefBase()
    base.beliefs = {sentence: float(value) for sentence, value in beliefs.items()}
    base.revise(add['sentence'], float(add.get('entrenchment', entrenchment)))
    return {'beliefs': base.beliefs,
            'retracted': [sentence for sentence in beliefs if sentence not in base.beliefs],
            'semantics': 'Explicit signed-literal replacement; unrelated assertions retained. Entrenchment is metadata, not an optimization policy.'}

# ---------------- deontic: conditional norms ----------------

def deontic(norms, facts):
    """Evaluate conditional obligations/permissions/prohibitions against
    stated facts; norm conflicts stay explicit."""
    from hre.deliberation import DeonticStore
    store = DeonticStore()
    for n in norms:
        when = n.get("when", "true")
        if not isinstance(when, str) or not when.strip():
            raise ValueError('deontic norm "when" must be a single nonempty condition atom '
                             f'string ("true" when unconditional); received {when!r} in norm '
                             f'{n.get("act")!r}. A list is not accepted: it previously passed '
                             'the wire check silently and the norm never activated '
                             '(silent-empty, D1 failure shape).')
        store.add(n["modality"], n["act"], when,
                  n.get("unless"), int(n.get("priority", 0)))
    out, modalities, active = {}, {}, []
    for (modality, act), n in store.evaluate(set(facts)).items():
        label = {"O": "OBLIGATED", "P": "PERMITTED", "F": "FORBIDDEN"}[modality]
        modalities.setdefault(act, []).append(label)
        active.append(dict(n))
    conflicts = []
    for act, labels in modalities.items():
        conflict = 'FORBIDDEN' in labels and any(x in labels for x in ('OBLIGATED', 'PERMITTED'))
        out[act] = ('CONFLICT' if conflict else
                    'OBLIGATED' if 'OBLIGATED' in labels else labels[0])
        if conflict:
            conflicts.append(act)
    return {"status": out, "modalities": modalities, "active_norms": active,
            "conflicts": conflicts, "facts": facts,
            "semantics": "Conditional defeasible norms; higher priority defeats incompatible modalities; tied conflicts remain explicit. No implicit authority to act."}

# ---------------- temporal: event-calculus fluents ----------------

def temporal(events, queries):
    """Event-calculus fluents: holds(fluent, t) from start/stop events,
    with exact half-open holding intervals computed from event boundaries.

    events contains [integer_tick, "start"|"stop", fluent] triples; queries
    contains [fluent, integer_tick] pairs. Whole numbers and integer text are
    accepted losslessly; fractional, Boolean and ISO-date inputs require an
    explicit conversion to the caller's chosen discrete clock. A simultaneous
    stop wins over start. Intervals cover [0, largest supplied tick + 1), while
    holds queries can use negative ticks. Empty inputs return empty results.
    """
    from hre.deliberation import TemporalStore
    ts = TemporalStore()
    for t, kind, fluent in events:
        ts.event(t, kind, fluent)
    parsed = [(fluent, t, ts.tick(t)) for fluent, t in queries]
    tmax = max([t for t, _, _ in ts.events] + [t for _, _, t in parsed], default=0)
    return {"holds": {f"{fluent}@{raw}": ts.holds(fluent, t) for fluent, raw, t in parsed},
            "intervals": {fluent: ts.timeline(fluent, tmax) for fluent in {q[0] for q in parsed}}}

# ---------------- abduction: ranked explanations ----------------

def abduction(observations, hypotheses, explains, coverage_penalty=0.7, excludes=None):
    """Rank competing explanations of observed outcomes: prior x
    likelihood x simplicity (coverage_penalty discounts unexplained
    observations). Returns hypotheses, best first.
    hypotheses: {name: prior weight}, or a list of names when no priors were supplied.
    observations: {observation: {hypothesis: likelihood in [0,1]}} for every hypothesis,
    or a list of observation names when no likelihoods were supplied.
    explains: {hypothesis: [observations it explains]}.
    excludes: {hypothesis: [observations that rule it out]}: evidence the text says contradicts a
    hypothesis (its likelihood under that hypothesis is 0). When every hypothesis is ruled out,
    nothing supplied explains the observations.
    With lists, priors are equal and likelihoods do not discriminate, so the ranking rests
    on coverage alone; the result says so."""
    coverage_only = []
    # A mapping whose every value is null names the entries and supplies no numbers: the same
    # statement as the list form (translators sometimes write "no prior given" as null).
    if isinstance(hypotheses, dict) and hypotheses and all(v is None for v in hypotheses.values()):
        hypotheses = list(hypotheses)
    if isinstance(observations, dict) and observations and all(
            v is None or (isinstance(v, dict) and all(x is None for x in v.values()))
            for v in observations.values()):
        observations = list(observations)
    if not hypotheses:
        hypotheses = list(explains)          # the hypotheses explains already names
    if isinstance(hypotheses, list):
        from hre.static_family_gate import ABDUCTION_HYP_MSG
        bad_h = [x for x in hypotheses if not isinstance(x, str)]
        if bad_h:
            raise ValueError(ABDUCTION_HYP_MSG)
        hypotheses = {name: 1 for name in hypotheses}
        coverage_only.append("No priors were supplied: every hypothesis is weighted equally.")
    if isinstance(observations, list):
        from hre.static_family_gate import ABDUCTION_OBS_MSG
        bad = [x for x in observations if not isinstance(x, str)]
        if bad:
            raise ValueError(ABDUCTION_OBS_MSG)
        observations = {name: {h: 1 for h in hypotheses} for name in observations}
        coverage_only.append("No likelihoods were supplied: the ranking rests on which observations "
                             "each hypothesis explains (coverage) alone.")
    excludes = {h: list(obs) for h, obs in (excludes or {}).items()}
    observations = dict(observations)    # the caller's dict stays as supplied
    for h, obs in excludes.items():
        if h not in hypotheses or set(obs) - set(observations):
            raise ValueError("excludes must name known hypotheses and observations")
        for o in obs:
            observations[o] = {**observations[o], h: 0}
    eng = AbductionEngine(observations, hypotheses,
                          {k: set(v) for k, v in explains.items()}, coverage_penalty)
    from math import log
    exact_ranked = eng.rank_exact()
    ranked = [{"hypothesis": n, "score": round(float(s), 5), "explains": cov,
               "log_score": log(s.numerator) - log(s.denominator) if s else None,
               "supported": bool(s)}
              for n, s, cov in exact_ranked]
    winners = [n for n, s, _ in exact_ranked if s and s == exact_ranked[0][1]]
    return {"ranked": ranked, "best": winners[0] if len(winners) == 1 else None,
            "tied_best": winners if len(winners) > 1 else [],
            "ranking_status": 'ranked' if winners else 'no_supported_explanation',
            **({"excluded": excludes} if excludes else {}),
            "assumptions": [*(coverage_only or ["Likelihoods and priors explicitly supplied by the human modeler."]),
                            "Observations conditionally independent given each hypothesis.",
                            "Scores are heuristic rankings, not calibrated posterior probabilities.",
                            "Ranking and ties use exact rational products of the decimal representations of parsed numeric inputs. score and log_score are display projections, not comparison keys. Null log_score means zero support, not numerical underflow."],
            "coverage_penalty": coverage_penalty}

# ---------------- causal: observation vs intervention vs counterfactual ----------------

def _factor_specs(factors, domains=None):
    """Decode JSON CPT keys once for Bayesian and causal inference alike.

    JSON object keys are always strings, so an HTTP round trip turns both the
    parent-tuple keys and the child-value keys into strings. Parent-tuple keys
    are parsed below; child-value keys are realigned to the declared domain
    values, so the wire shape and the in-process shape behave identically."""
    fs = []
    from hre.belief import Factor
    for f in factors:
        child = f["child"]
        child_domain = (domains or {}).get(child)

        def decode_row(row, child=child, child_domain=child_domain):
            if not isinstance(row, dict) or child_domain is None:
                return row
            decoded = {}
            for key, value in row.items():
                if isinstance(key, str):
                    matches = [d for d in child_domain if str(d) == key]
                    if len(matches) > 1:
                        raise ValueError(f'CPT child keys for {child!r} are ambiguous under string conversion.')
                    if len(matches) == 1:
                        key = matches[0]
                decoded[key] = value
            return decoded

        parents = tuple(f['parents'])
        table = {}
        for key, row in f['table'].items():
            parsed = ast.literal_eval(key) if isinstance(key, str) and key.startswith('(') else key
            if not parents:
                if parsed not in ((), ''):
                    raise ValueError('A root factor uses the empty tuple key ().')
                parsed = ()
            elif len(parents) == 1:
                if isinstance(parsed, (tuple, list)):
                    if len(parsed) != 1:
                        raise ValueError('Single-parent CPT row requires one parent value.')
                    parsed = parsed[0]
            else:
                if not isinstance(parsed, (tuple, list)) or len(parsed) != len(parents):
                    raise ValueError('CPT row key must match the ordered parent values.')
                parsed = tuple(parsed)
            if parsed in table:
                raise ValueError('Duplicate normalized CPT parent assignment.')
            table[parsed] = decode_row(row)
        fs.append(Factor(child, parents, table))
    return fs


def causal(domains, factors, query, evidence=None, intervention=None,
           counterfactual=None):
    """Observational, interventional (do-operator graph surgery) or
    counterfactual (abduce latent root, intervene, predict) query on a
    supplied structural causal model."""
    dag = CausalDAG(domains, _factor_specs(factors, domains))
    out = {"query": query,
           "assumptions": ["Supplied DAG and mechanisms are asserted causal assumptions, not inferred from correlation.",
                           "Intervention removes targeted factors while keeping downstream mechanisms.",
                           "Counterfactuals share one explicit joint exogenous state and deterministic endogenous mechanisms."]}
    if counterfactual:
        out["counterfactual"] = dag.counterfactual(
            query, counterfactual["latent"], counterfactual["latent_vals"],
            counterfactual["factual"], intervention or {})
    elif intervention:
        out["do"] = dag.do(query, intervention, evidence or {})
    else:
        out["observe"] = dag.observe(query, evidence or {})
    return out

# ---------------- model_based: consistency-based diagnosis ----------------

def model_based(components, healthy, priors_ok, observed, system):
    """components: mapping of component name to its distinct modes with the
    healthy mode FIRST, e.g. {updater: [true, stale_after_batch]} - not a list
    of descriptors. priors_ok: mapping of component name to that component's
    numeric healthy probability from the human text (0..1, not a boolean).
    healthy: the healthy mode value used in components. system: {kind:
    'series'|'parallel', ...} - a real structure model, not a symptom table.
    series fails if ANY component is faulty; parallel fails only if ALL are.
    Diagnosis enumerates fault sets and keeps consistent ones. Every numeric
    probability must come from the text; never invent one."""
    if not components or system.get('kind') not in ('series', 'parallel'):
        raise ValueError('Supply components and an explicit series or parallel mechanism.')
    def sysmodel(state):
        faulty = [c for c, m in state.items() if m != healthy]
        if system["kind"] == "series":
            out = {"output": "failed" if faulty else "ok"}
        else:
            out = {"output": "failed" if len(faulty) == len(components) else "ok"}
        return out
    d = ModelBasedDiagnoser(components, healthy, priors_ok, sysmodel, observed)
    max_faults = system.get('max_faults', len(components))
    d.diagnose(max_faults=max_faults)
    cands = [{"faulty": c['faulty'], "state": c['state'], "predicted": c['predicted'],
              "consistent": c['consistent'], "prior": c['joint_prior'],
              "prior_supported": c['prior_supported'], "log_prior": c['log_joint_prior']}
             for c in d.last_candidates]
    return {"system": system["kind"], "observed": observed, "candidates": cands,
            "candidate_count": len(cands), "max_faults": max_faults,
            "consistent": [c["faulty"] for c in cands if c["consistent"]],
            "assumptions": ["Partial observations constrain only named output fields.",
                            "Independent component health; healthy and fault priors both contribute.",
                            "If multiple fault modes exist, they split the component fault prior equally.",
                            "Candidates rank by consistency, fault count, then exact products of parsed decimal priors.",
                            "prior and log_prior are display projections; prior_supported distinguishes positive underflow from zero.",
                            "Structural consistency does not imply positive prior support or calibrated probability.",
                            "Series/parallel are explicit workflow mechanism models, not evidence about actual hardware."]}

# ---------------- qualitative: sign algebra ----------------

def qualitative(chain=None, disturbance="+", checks=None):
    """Sign-algebra propagation of directional change through monotonic
    relations; undecidable combinations return unknown, not a guess."""
    out = {"disturbance": disturbance}
    if chain:
        s = qualitative_influence([(k, l) for k, l in chain], Sign(disturbance))
        out["propagated"] = repr(s)
        out["path"] = [l for _, l in chain]
    if checks:
        results = {}
        for c in checks:
            a, op, b = Sign(c["a"]), c["op"], Sign(c["b"])
            if op not in ('+', '*'):
                raise ValueError('Qualitative checks support + or * only.')
            results[c.get("label", f"{c['a']}{op}{c['b']}")] = repr(a + b if op == "+" else a * b)
        out["checks"] = results
    return out

# ---------------- pareto: multi-objective nondominated set ----------------

def _validate_pareto_inputs(alternatives, directions):
    """Validate supplied measurements without computing dominance.

    The planner and direct operator share this contract so missing evidence
    has the same meaning before selection and during execution.
    """
    if not isinstance(directions, dict) or not directions:
        raise ValueError('Pareto requires at least one named objective with direction max or min.')
    for objective, direction in directions.items():
        if not isinstance(objective, str) or not objective.strip():
            raise ValueError('Pareto objective names must be nonempty strings.')
        if direction not in ('max', 'min'):
            raise ValueError(f'Pareto direction for {objective!r} must be max or min; received {direction!r}.')
    if not isinstance(alternatives, list):
        raise ValueError('Pareto alternatives must be a list of named objective measurements.')
    names = set()
    for alternative in alternatives:
        if not isinstance(alternative, dict):
            raise ValueError('Each Pareto alternative must contain a name and objectives.')
        name = alternative.get('name')
        if not isinstance(name, str) or not name.strip():
            raise ValueError('Pareto alternative names must be nonempty strings.')
        if name in names:
            raise ValueError(f'Pareto alternative name {name!r} is repeated; distinct choices require distinct names.')
        names.add(name)
        objectives = alternative.get('objectives')
        if not isinstance(objectives, dict):
            raise ValueError(f'Pareto alternative {name!r} requires objective measurements.')
        for objective in directions:
            value = objectives.get(objective)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or (isinstance(value, float) and not isfinite(value)):
                raise ValueError(f'Pareto alternative {name!r} needs a finite numeric measurement for {objective!r}; missing or unknown values cannot determine dominance.')


def pareto(alternatives, directions):
    """alternatives: [{name, objectives: {k: v}}]; directions {k: max|min}.
    Returns the nondominated front - genuine trade-offs, the person chooses.
    Missing measurements or directions need supplied evidence, not an
    invented ordering. Names identify distinct alternatives in the result.
    """
    _validate_pareto_inputs(alternatives, directions)

    def dominance_witness(a, b):
        comparisons = {}
        strictly = False
        for k, d in directions.items():
            av, bv = a["objectives"][k], b["objectives"][k]
            if d == "max":
                if av < bv:
                    return None
                if av > bv:
                    strictly = True
            else:
                if av > bv:
                    return None
                if av < bv:
                    strictly = True
            comparisons[k] = {"direction": d, "dominator_value": av,
                              "candidate_value": bv,
                              "relation": "equal" if av == bv else "strictly_better"}
        if strictly:
            return {"dominator": a["name"], "comparisons": comparisons}
        return None

    front, witnesses = [], {}
    for a in alternatives:
        rows = []
        for b in alternatives:
            if b is not a:
                witness = dominance_witness(b, a)
                if witness is not None:
                    rows.append(witness)
        witnesses[a["name"]] = sorted(rows, key=lambda row: row["dominator"])
        if not rows:
            front.append(a["name"])
    return {"nondominated": sorted(front),
            "dominated": sorted(a["name"] for a in alternatives if a["name"] not in front),
            "dominance_witnesses": witnesses,
            "note": "No single best answer; the chooser picks among trade-offs."}

HANDLERS = {name: fn for name, fn in list(globals().items())
            if callable(fn) and not name.startswith("_")
            and getattr(fn, '__module__', None) == __name__}

# ---------------- defeasible: family adapter over the deliberation core ----------------

from hre.deliberation_api import defeasible


HANDLERS["defeasible"] = defeasible

# ---------------- exploration: open requests searched, not answered yes/no ----------------

from hre.exploration import exploration  # noqa: E402

HANDLERS["exploration"] = exploration
