"""hre.deliberation - reasoning that changes its mind.

Defeasible (non-monotonic) rules with strict/defeasible/defeater kinds and
priorities; signed-literal and finite propositional Dalal revision; Dung argumentation
frameworks with grounded and preferred semantics; deontic obligations /
permissions / prohibitions with exceptions; temporal facts and a small
event-calculus-style fluents engine. Stdlib only.
"""
from __future__ import annotations
from itertools import combinations as _combinations, product as _product

# ---------------- Defeasible (non-monotonic) rules ----------------

class Rule:
    """kind: 'strict' (never defeated) | 'defeasible' (default, can lose)
    | 'defeater' (blocks others, yields nothing itself).
    priority: higher wins ties. exceptions: predicates that block it."""
    def __init__(self, name, premises, conclusion, kind="defeasible", priority=0, exceptions=()):
        self.name, self.premises = name, tuple(premises)
        self.conclusion, self.kind = conclusion, kind
        self.priority, self.exceptions = priority, tuple(exceptions)

    def __repr__(self):
        arrow = {"strict": "->", "defeasible": "=>", "defeater": "~>"}[self.kind]
        exc = f" unless {','.join(self.exceptions)}" if self.exceptions else ""
        return f"{self.name}: {','.join(self.premises)} {arrow} {self.conclusion}{exc}"


class DefeasibleKB:
    """Finite, grounded proof argumentation with defeasible dependencies.

    Each rule application keeps its supporting arguments. Attacking a default
    also attacks every proof depending on it. Defeaters can attack an argument
    but never supply a premise. Unsupported cycles cannot support themselves.
    """

    def __init__(self, rules):
        self.rules = list(rules)

    def derive(self, facts: set) -> dict:
        def opposite(literal):
            return literal[1] if (isinstance(literal, tuple)
                                  and len(literal) == 2 and literal[0] == "not") else ("not", literal)

        arguments, by_literal, applications = [], {}, set()

        def add(literal, rule_index=None, parents=()):
            identity = len(arguments)
            ancestry = set()
            used_rules = set()
            for parent in parents:
                ancestry.update(arguments[parent]["ancestry"])
                used_rules.update(arguments[parent]["used_rules"])
            ancestry.add(identity)
            rule = None if rule_index is None else self.rules[rule_index]
            if rule_index is not None:
                used_rules.add(rule_index)
            arguments.append({
                "literal": literal, "rule": rule, "ancestry": ancestry,
                "used_rules": used_rules,
                "firm": rule is None or (rule.kind == "strict"
                          and all(arguments[p]["firm"] for p in parents)),
            })
            if rule is None or rule.kind != "defeater":
                by_literal.setdefault(literal, []).append(identity)

        for fact in sorted(facts, key=repr):
            add(fact)
        while True:
            previous = len(arguments)
            for index, rule in enumerate(self.rules):
                if rule.kind not in ("strict", "defeasible", "defeater"):
                    raise ValueError(f"Unknown rule kind: {rule.kind}")
                supports = [tuple(by_literal.get(p, ())) for p in rule.premises]
                for parents in _product(*supports):
                    key = (index, parents)
                    if key in applications or any(index in arguments[p]["used_rules"] for p in parents):
                        continue
                    applications.add(key)
                    add(rule.conclusion, index, parents)
            if len(arguments) == previous:
                break

        attacks = {i: [] for i in range(len(arguments))}
        for source, argument in enumerate(arguments):
            for target, proof in enumerate(arguments):
                for step in proof["ancestry"]:
                    vulnerable = arguments[step]
                    rule = vulnerable["rule"]
                    if rule is None:
                        continue
                    asserted = argument["rule"] is None or argument["rule"].kind != "defeater"
                    exception = asserted and argument["literal"] in rule.exceptions
                    opposing = argument["literal"] == opposite(vulnerable["literal"])
                    stronger = argument["firm"] or (
                        argument["rule"] is not None
                        and argument["rule"].priority >= rule.priority)
                    if exception or (opposing and not vulnerable["firm"] and stronger):
                        attacks[source].append(target)
                        break
        accepted = ArgumentationFramework(attacks).grounded_extension()
        defeated = {target for source in accepted for target in attacks[source]}
        statuses = {}
        for literal, proofs in sorted(by_literal.items(), key=lambda item: repr(item[0])):
            if literal in facts:
                continue
            successful = set(proofs) & accepted
            if successful:
                statuses[literal] = ("definitively" if any(arguments[p]["firm"] for p in successful)
                                     else "defeasibly")
            else:
                statuses[literal] = "defeated" if set(proofs) <= defeated else "unknown"
        return statuses

# ---------------- Belief revision: literals and finite propositional models ----------------

class BeliefBase:
    """Explicit signed-literal revision, preserving unrelated assertions.

    This bounded fragment is not a full AGM implementation over compound
    formulas or a logically closed theory. Entrenchment is retained metadata.
    """
    def __init__(self):
        self.beliefs: dict[str, float] = {}

    def expand(self, sentence: str, entrenchment: float):
        self.beliefs[sentence] = max(self.beliefs.get(sentence, 0.0), entrenchment)

    def contract(self, sentence: str):
        """Remove an explicitly asserted literal; no inference closure is implied."""
        self.beliefs.pop(sentence, None)

    def revise(self, sentence: str, entrenchment: float):
        complement = sentence[4:] if sentence.startswith("not ") else f"not {sentence}"
        self.contract(complement)
        self.expand(sentence, entrenchment)

    def __repr__(self):
        return "{" + ", ".join(f"{s}<{e:.2f}>" for s, e in
                               sorted(self.beliefs.items(), key=lambda kv: -kv[1])) + "}"

def evaluate_formula(expression, assignment):
    """JSON formulas: atom string, {not: expr}, {and: [...]}, {or: [...]} only."""
    if isinstance(expression, str):
        return assignment[expression]
    if not isinstance(expression, dict) or len(expression) != 1:
        raise ValueError('Invalid finite propositional formula.')
    op, args = next(iter(expression.items()))
    if op == 'not':
        return not evaluate_formula(args, assignment)
    if op not in ('and', 'or') or not isinstance(args, list):
        raise ValueError('Only not/and/or formulas are supported.')
    values = [evaluate_formula(a, assignment) for a in args]
    return all(values) if op == 'and' else any(values)


def revise_models(atoms, beliefs, incoming):
    """Dalal revision of a consistent finite propositional theory.

    Keep incoming models nearest in Hamming distance to any old model. The
    returned model set defines the deductively closed revised theory; reported
    literals are only a readable projection, not the whole theory.
    """
    from collections import deque
    if not atoms or len(atoms) > 12 or len(set(atoms)) != len(atoms):
        raise ValueError('Supply 1..12 distinct propositional atoms.')
    worlds = list(_product((False, True), repeat=len(atoms)))
    old = [w for w in worlds if all(evaluate_formula(b, dict(zip(atoms, w))) for b in beliefs)]
    new = [w for w in worlds if evaluate_formula(incoming, dict(zip(atoms, w)))]
    if not old or not new:
        raise ValueError('This bounded revision requires consistent old beliefs and satisfiable incoming information.')
    # Multi-source hypercube traversal bounds this at n * 2**n rather than
    # comparing every old/new world pair (which grows as 4**n).
    distance = {w: 0 for w in old}
    queue = deque(old)
    while queue:
        world = queue.popleft()
        for i in range(len(atoms)):
            neighbor = world[:i] + (not world[i],) + world[i + 1:]
            if neighbor not in distance:
                distance[neighbor] = distance[world] + 1
                queue.append(neighbor)
    distance = {w: distance[w] for w in new}
    best = min(distance.values())
    retained = [w for w in new if distance[w] == best]
    literals = {atom: next(iter(values)) for i, atom in enumerate(atoms)
                if len(values := {w[i] for w in retained}) == 1}
    return {'method': 'Finite propositional Dalal model-distance revision',
            'minimum_change_distance': best, 'entailed_literals': literals,
            'models': [dict(zip(atoms, w)) for w in retained],
            'previous_models': len(old), 'incoming_models': len(new),
            'note': 'Model set denotes the revised theory; this is not full natural-language belief revision.'}


# ---------------- Dung argumentation frameworks ----------------

class ArgumentationFramework:
    """Dung semantics with attacks[a] listing the arguments attacked BY a."""

    def __init__(self, attacks: dict[str, list[str]]):
        self.args = set(attacks) | {b for targets in attacks.values() for b in targets}
        self.attacks = {a: set(attacks.get(a, ())) for a in self.args}
        self.attackers = {a: {b for b in self.args if a in self.attacks[b]} for a in self.args}

    def is_conflict_free(self, s: frozenset) -> bool:
        return not any(b in s for a in s for b in self.attacks.get(a, []))

    def defends(self, s: frozenset, a: str) -> bool:
        counterattacked = {target for source in s for target in self.attacks[source]}
        return self.attackers[a] <= counterattacked

    def grounded_extension(self) -> frozenset:
        accepted = frozenset()
        while True:
            following = frozenset(a for a in self.args if self.defends(accepted, a))
            if following == accepted:
                return accepted
            accepted = following

    def preferred_extensions(self) -> list[frozenset]:
        """All inclusion-maximal admissible sets, factored by independent disputes.

        Weakly connected attack components share neither attacks nor defenses.
        A global admissible set is maximal exactly when every component's set
        is maximal. Enumerate locally and combine the preferred extensions,
        preserving every alternative rather than selecting one. Connected
        components and the number of returned alternatives can still be
        exponential; this removes unrelated arguments from the same search.
        """
        remaining = set(self.args)
        components = []
        while remaining:
            start = min(remaining)
            remaining.remove(start)
            component, pending = {start}, [start]
            while pending:
                a = pending.pop()
                neighbors = (self.attacks[a] | self.attackers[a]) & remaining
                remaining.difference_update(neighbors)
                component.update(neighbors)
                pending.extend(neighbors)
            components.append(sorted(component))

        preferred = [frozenset()]
        for args in components:
            admissible = []
            for r in range(len(args) + 1):
                for s in _combinations(args, r):
                    fs = frozenset(s)
                    if (self.is_conflict_free(fs)
                            and all(self.defends(fs, a) for a in fs)):
                        admissible.append(fs)
            local = [s for s in admissible
                     if not any(s < other for other in admissible)]
            preferred = [prior | extension
                         for prior in preferred for extension in local]
        return sorted(preferred, key=lambda s: (len(s), tuple(sorted(s))))

# ---------------- Deontic (obligation / permission / prohibition) ----------------

class DeonticStore:
    """Conditional defeasible norms; incompatible equal-priority norms coexist.

    A surviving strictly higher priority defeats an incompatible norm for the same act.
    Obligation and permission are compatible; prohibition opposes either one.
    The reserved condition ``true`` makes a norm unconditional.
    """
    def __init__(self):
        self.norms: list[dict] = []   # {modality, act, when, unless, priority}

    def add(self, modality: str, act: str, when: str = "true", unless: str = None, priority: int = 0):
        if modality not in ("O", "P", "F"):
            raise ValueError("Norm modality must be O, P or F.")
        # Input guard (silent for a hand-built DeonticStore, loud TypeError only via
        # hand-built DeonticStore, loud TypeError only via decision.run set(facts)). The
        # declared contract (contracts/harness.schema.json norm "when": string) was not
        # enforced here, and evaluate() tests n["when"] in facts, which can never be True
        # for a list/dict - so a mistyped condition silently deactivated the norm and the
        # caller received active_norms [] with no error. Same class for a falsy "" unless,
        # which evaluate() would treat as absent.
        # when=None is rejected too: the replay path (loop.py Claim(**body) sites) can
        # pass when=None explicitly and evaluate() then drops the norm as inapplicable
        # (GLM finding 2026-10-30: an unconditional owner instruction silently loses its
        # obligation on session reload). Only "unless" may be None.
        for label, value in (("when", when), ("unless", unless)):
            if label == "when" and value is None:
                raise ValueError(
                    "Norm condition 'when' must be a nonempty fact-name string ('true' "
                    "when unconditional); received None. A None condition can never match "
                    "a fact and would silently deactivate the norm.")
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError(
                    f"Norm condition {label!r} must be a nonempty fact-name string "
                    f"(or None for unless); received {value!r}. A non-string condition "
                    f"can never match a fact and would silently deactivate the norm.")
        self.norms.append({"modality": modality, "act": act, "when": when,
                           "unless": unless, "priority": priority})

    def evaluate(self, facts: set) -> dict:
        applicable = [n for n in self.norms
                      if (n["when"] == "true" or n["when"] in facts)
                      and not (n["unless"] and n["unless"] in facts)]
        out = {}
        for n in sorted(applicable, key=lambda x: (-x["priority"], x["act"], x["modality"])):
            defeated = any(other["act"] == n["act"]
                           and other["priority"] > n["priority"]
                           and other["modality"] != n["modality"]
                           and "F" in (other["modality"], n["modality"])
                           for other in out.values())
            if not defeated:
                key = (n["modality"], n["act"])
                out.setdefault(key, n)
        return out

# ---------------- Temporal facts + event calculus (fluents) ----------------

class TemporalStore:
    """Fluents started/stopped by events over a discrete timeline.
    holds(fluent, t) is true iff initiated and not yet terminated.
    At a shared tick, stop wins over start regardless of input order.
    """

    def __init__(self):
        self.events: list[tuple[int, str, str]] = []   # (time, 'start'|'stop', fluent)

    @staticmethod
    def tick(value) -> int:
        """Preserve discrete time exactly; accept whole numbers or integer text."""
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
        if isinstance(value, str):
            try:
                return int(value)
            except ValueError:
                raise ValueError('Temporal time must be an integer tick; fractional or Boolean times change the supplied schedule.') from None
        raise ValueError('Temporal time must be an integer tick; fractional or Boolean times change the supplied schedule.')

    def event(self, t: int, kind: str, fluent: str):
        if kind not in ("start", "stop"):
            raise ValueError('Temporal event kind must be start or stop.')
        self.events.append((self.tick(t), kind, fluent))
        self.events.sort()

    def holds(self, fluent: str, t: int) -> bool:
        t = self.tick(t)
        state = False
        for et, kind, f in self.events:
            if et > t:
                break
            if f == fluent:
                state = (kind == "start")
        return state

    def timeline(self, fluent: str, tmax: int) -> list[tuple[int, int]]:
        """Exact holding intervals within [0, tmax + 1), swept by event boundaries.

        Negative events determine the state at zero. Work depends on supplied
        events, not the magnitude of the discrete clock or the empty gaps.
        """
        tmax = self.tick(tmax)
        if tmax < 0:
            return []
        spans, cur = [], None
        for t, kind, f in self.events:
            if t > tmax:
                break
            if f != fluent:
                continue
            if kind == 'start' and cur is None:
                cur = max(0, t)
            elif kind == 'stop' and cur is not None:
                if t > cur:
                    spans.append((cur, t))
                cur = None
        if cur is not None:
            spans.append((cur, tmax + 1))
        return spans
