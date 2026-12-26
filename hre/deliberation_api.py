"""JSON adapters for the shared workbench's real deliberation operators.

The operator implementation remains in hre.deliberation. These adapters neither
invent human evidence nor use an LLM. HANDLERS can be merged by the shared host.
"""
from __future__ import annotations

from .deliberation import ArgumentationFramework, DefeasibleKB, Rule


def argumentation(attacks, arguments=None):
    """Compute Dung grounded and all preferred extensions from outgoing attacks.

    attacks is a JSON OBJECT mapping each source identifier to a LIST of its
    target identifiers: {"p": ["q"], "q": [], "r": []} encodes p attacking q
    and isolated r. arguments is an optional list of ALL argument identifiers;
    include isolated arguments there or as keys with empty target lists.
    A list of pairs or a list of records is a different representation.

    A human question asking for these extensions uses envelope intent "assess"
    and data.argumentation={"attacks": {"p": ["q"]},
    "arguments": ["p", "q", "r"]}. "argumentation" names the data family.
    Preserve the supplied direction and identifiers, including isolated nodes.
    The engine computes grounded (least fixed point) and preferred (all maximal
    admissible sets) from this graph; no extra preference scores or definitions
    are input prerequisites. Encode only the graph, leaving extension answers
    to this operator rather than calculating them in narrative assumptions.
    """
    if not isinstance(attacks, dict):
        raise ValueError('attacks must map source arguments to target lists.')
    outgoing = {}
    for source, targets in attacks.items():
        if not isinstance(source, str) or not isinstance(targets, list) or any(not isinstance(x, str) for x in targets):
            raise ValueError('Argument identifiers are strings and each target collection is a list.')
        outgoing[source] = targets
    for argument in arguments or []:
        if not isinstance(argument, str):
            raise ValueError('Argument identifiers must be strings.')
        outgoing.setdefault(argument, [])
    framework = ArgumentationFramework(outgoing)
    accepted = framework.grounded_extension()
    rejected = {target for source in accepted for target in framework.attacks[source]}
    return {
        'arguments': sorted(framework.args),
        'grounded': sorted(accepted),
        'rejected': sorted(rejected),
        'undecided': sorted(framework.args - accepted - rejected),
        'preferred': sorted([sorted(x) for x in framework.preferred_extensions()]),
        'semantics': 'Dung grounded least fixed point and exact inclusion-maximal admissible extensions; attacks are outgoing.',
    }


def _literal(value):
    if isinstance(value, str) and value:
        return value
    if isinstance(value, dict) and set(value) == {'not'}:
        inner = _literal(value['not'])
        return inner[1] if isinstance(inner, tuple) else ('not', inner)
    raise ValueError('A literal is a nonempty claim string or a one-key {not: claim} object.')


def _json_literal(value):
    return {'not': _json_literal(value[1])} if isinstance(value, tuple) else value


def _validate_facts(facts, caller):
    if isinstance(facts, dict):
        raise ValueError(
            f'{caller}: a single dict is not a facts list; pass facts, rules and '
            'assertions as separate keyword arguments. Got dict keys: '
            f'{sorted(facts)[:6]}.')
    return facts


def _parse_rules(rules, caller):
    parsed = []
    for rule in rules:
        missing = [key for key in ('name', 'conclusion') if key not in rule]
        legacy = [key for key in ('if', 'then', 'default', 'unless') if key in rule]
        if missing or legacy:
            raise ValueError(
                f'{caller} rules use name/premises/conclusion/kind/exceptions/priority; '
                f'got missing={missing} legacy_keys={legacy} for rule: {str(rule)[:120]}')
        parsed.append(Rule(
            rule['name'], [_literal(p) for p in rule.get('premises', [])],
            _literal(rule['conclusion']), kind=rule.get('kind', 'defeasible'),
            priority=rule.get('priority', 0),
            exceptions=[_literal(p) for p in rule.get('exceptions', [])],
        ))
    return parsed


def defeasible_arguments(facts, rules, previous=None):
    """Ground human rule inputs, resolve attacks and recompute accepted conclusions."""
    _validate_facts(facts, 'defeasible_arguments')
    known = {_literal(fact) for fact in facts}
    parsed = _parse_rules(rules, 'defeasible_arguments')
    statuses = DefeasibleKB(parsed).derive(known)
    accepted = known | {p for p, state in statuses.items() if state in ('definitively', 'defeasibly')}
    previous = {_literal(p) for p in previous or []}
    return {
        'accepted': [_json_literal(x) for x in sorted(accepted, key=repr)],
        'withdrawn': [_json_literal(x) for x in sorted(previous - accepted, key=repr)],
        'conclusions': [{'claim': _json_literal(p), 'status': state} for p, state in statuses.items()],
        'semantics': 'Finite grounded proof argumentation; defeat propagates to dependent proofs; defeaters block without asserting conclusions.',
        'input_scope': 'Explicit human assertions and ground rules, not extracted natural-language meaning.',
    }


def defeasible(facts=None, rules=(), previous=None, *, assertions=None, at=0.0,
               assertion_conflicts='withhold'):
    """Derive from explicit facts plus the same time-valid source snapshot as truth.

    assertions is a list of source records: {claim: string, supports: bool,
    source?: string, valid_from?: number or ISO date, valid_until?: number or
    ISO date}. Put attributed reports here, not in facts. facts contains only
    premise literals: a nonempty claim string or {"not": claim} for explicit
    negation. A string such as "not approved" is a different positive atom,
    not the negation of "approved". Rules use {name, premises: [literal],
    conclusion: literal, kind?: "strict" or "defeasible", exceptions?: [literal],
    priority?: number}; preserve identical claim identifiers across reports
    and rules. at is a number or ISO date, not a numeric string. To expose
    truth status as well as proof, also pass the same reports to data.truth
    with queries naming both reported and unreported claims.

    Minimal call shape (replace these illustrative atoms and sources with the
    supplied ones): {"facts": [], "assertions": [{"claim": "p", "supports":
    true, "source": "X"}, {"claim": "p", "supports": false, "source": "Y"}],
    "assertion_conflicts": "preserve", "rules": [{"name": "r", "premises":
    [{"not": "p"}], "conclusion": "q", "kind": "strict"}]}. For withholding
    conflicting reports the same call has assertion_conflicts="withhold".
    Keep facts empty when the only premises come from attributed reports.

    Positive-only support supplies a claim; negative-only support supplies its
    explicit negation. Missing or inactive assertions supply neither.

    assertion_conflicts selects the treatment of time-valid BOTH support:
    'withhold' (the existing default) keeps both reports in the source snapshot
    while supplying neither as a proof premise; 'preserve' supplies both signed
    premises for paraconsistent reasoning through the existing ground rules.
    Contradictory premises alone entail no arbitrary unrelated proposition.
    This policy applies to assertions; explicit facts remain supplied premises.
    The receipt discloses the selected policy, admitted assertion facts and
    withheld conflicts. Selection changes inference, not the source reports or
    their factual validity; neither policy is an authorization decision.
    """
    from .truth import assertion_polarities

    _validate_facts(facts, 'defeasible')
    if assertion_conflicts not in ('withhold', 'preserve'):
        raise ValueError('assertion_conflicts must be withhold or preserve.')
    source_rows = [] if assertions is None else assertions
    polarities = assertion_polarities(source_rows, at)
    assertion_facts, withheld = [], []
    for claim, supports in polarities.items():
        if len(supports) == 2 and assertion_conflicts == 'withhold':
            withheld.append(claim)
            continue
        if True in supports:
            assertion_facts.append(claim)
        if False in supports:
            assertion_facts.append({'not': claim})
    result = defeasible_arguments(list(facts or []) + assertion_facts, rules, previous)
    result['source_snapshot'] = {
        'at': at, 'assertions': source_rows,
        'polarities': {claim: sorted(supports) for claim, supports in polarities.items()},
        'assertion_conflicts': assertion_conflicts,
        'assertion_facts': assertion_facts,
        'withheld_conflicts': sorted(withheld),
    }
    return result


# The shared workbench owns its epistemic `defeasible` input contract; the
# packaged host opts into the ground-rule adapter through operators.HANDLERS.
HANDLERS = {'argumentation': argumentation, 'defeasible_arguments': defeasible_arguments}
