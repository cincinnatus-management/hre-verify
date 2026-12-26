"""Finite propositional AGM-style belief revision for explicit human formulas.

Grammar (operators are case-sensitive lower-case words):
    formula      := implication
    implication  := disjunction ["->" implication]       # right associative
    disjunction  := conjunction { ("|" | "or") conjunction }
    conjunction  := unary { ("&" | "and") unary }
    unary        := ("!" | "not") unary | primary
    primary      := IDENT | "(" formula ")"
    IDENT        := [a-zA-Z_][a-zA-Z0-9_]*

``not``, ``and``, and ``or`` are reserved lower-case operator words. There are
no truth constants, quantifiers, modal operators, commas, function terms, or
implicit conjunction. The module interprets supplied symbols propositionally;
it never extracts a formula or factual meaning from natural-language text.

For a consistent old theory K and satisfiable incoming formula phi, revision is
exactly: Th(min_{w |= phi} min_{v |= K} Hamming(w, v)).  The finite model set is
therefore the logically closed belief state; the returned formula catalogue is
an inspectable finite projection of that closure, not an enumeration of all
syntactically equivalent formulas. Stdlib only.
"""
from __future__ import annotations

from itertools import product
import re

_IDENTIFIER = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*\Z")
_RESERVED = {"not", "and", "or"}
GRAMMAR = (
    "formula := implication; implication := disjunction ['->' implication]; "
    "disjunction := conjunction {('|' | 'or') conjunction}; "
    "conjunction := unary {('&' | 'and') unary}; "
    "unary := ('!' | 'not') unary | primary; primary := IDENT | '(' formula ')'; "
    "IDENT := [a-zA-Z_][a-zA-Z0-9_]*; 'not', 'and', 'or' are reserved."
)


class _FormulaError(ValueError):
    pass


def _tokens(text):
    """Lex only the documented grammar; a character cannot be silently skipped."""
    if not isinstance(text, str):
        raise _FormulaError("Formula must be a string.")
    out, index = [], 0
    while index < len(text):
        char = text[index]
        if char.isspace():
            index += 1
        elif text.startswith("->", index):
            out.append(("->", "->")); index += 2
        elif char in "!&|()":
            out.append((char, char)); index += 1
        elif char.isascii() and (char.isalpha() or char == "_"):
            end = index + 1
            while end < len(text) and text[end].isascii() and (text[end].isalnum() or text[end] == "_"):
                end += 1
            word = text[index:end]
            out.append((word if word in _RESERVED else "IDENT", word))
            index = end
        else:
            raise _FormulaError("Unexpected character %r at position %d." % (char, index))
    if not out:
        raise _FormulaError("Formula cannot be empty.")
    out.append(("EOF", ""))
    return out


class _Parser:
    def __init__(self, text):
        self.items = _tokens(text)
        self.pos = 0

    def _kind(self):
        return self.items[self.pos][0]

    def _take(self, expected=None):
        item = self.items[self.pos]
        if expected is not None and item[0] != expected:
            raise _FormulaError("Expected %s, found %r." % (expected, item[1] or "end of formula"))
        self.pos += 1
        return item

    def parse(self):
        result = self._implication()
        if self._kind() != "EOF":
            raise _FormulaError("Unexpected token %r." % self.items[self.pos][1])
        return result

    def _implication(self):
        left = self._disjunction()
        if self._kind() == "->":
            self._take("->")
            return ("imp", left, self._implication())
        return left

    def _disjunction(self):
        value = self._conjunction()
        while self._kind() in ("|", "or"):
            self._take()
            value = ("or", value, self._conjunction())
        return value

    def _conjunction(self):
        value = self._unary()
        while self._kind() in ("&", "and"):
            self._take()
            value = ("and", value, self._unary())
        return value

    def _unary(self):
        if self._kind() in ("!", "not"):
            self._take()
            return ("not", self._unary())
        if self._kind() == "IDENT":
            return ("atom", self._take("IDENT")[1])
        if self._kind() == "(":
            self._take("(")
            value = self._implication()
            self._take(")")
            return value
        raise _FormulaError("Expected an atom, '!', 'not', or '(', found %r." % self.items[self.pos][1])


def _parse(text):
    return _Parser(text).parse()


def _formula_atoms(tree):
    kind = tree[0]
    if kind == "constant":
        return set()
    if kind == "atom":
        return {tree[1]}
    if kind == "not":
        return _formula_atoms(tree[1])
    return _formula_atoms(tree[1]) | _formula_atoms(tree[2])


def _holds(tree, world):
    kind = tree[0]
    if kind == "constant":
        return tree[1]
    if kind == "atom":
        return world[tree[1]]
    if kind == "not":
        return not _holds(tree[1], world)
    if kind == "and":
        return _holds(tree[1], world) and _holds(tree[2], world)
    if kind == "or":
        return _holds(tree[1], world) or _holds(tree[2], world)
    if kind == "imp":
        return (not _holds(tree[1], world)) or _holds(tree[2], world)
    raise AssertionError("Unknown parsed formula node: %r" % (kind,))


def _validate_atoms(atoms):
    if atoms is None:
        return [], None
    if not isinstance(atoms, list):
        return [], "atoms must be a JSON list of distinct atom identifiers."
    errors, seen = [], set()
    for atom in atoms:
        if not isinstance(atom, str) or not _IDENTIFIER.fullmatch(atom):
            errors.append("%r is not an IDENT." % (atom,))
        elif atom in _RESERVED:
            errors.append("%r is a reserved operator word." % atom)
        elif atom in seen:
            errors.append("%r occurs more than once." % atom)
        else:
            seen.add(atom)
    return sorted(seen), "; ".join(errors) if errors else None


def _validation_row(source, index, formula):
    row = {"source": source, "index": index, "formula": formula, "valid": False, "atoms": []}
    try:
        tree = _parse(formula)
    except _FormulaError as exc:
        row["error"] = str(exc)
        return row, None
    row["valid"] = True
    row["atoms"] = sorted(_formula_atoms(tree))
    return row, tree


def _worlds(atom_names):
    return [dict(zip(atom_names, values)) for values in product((False, True), repeat=len(atom_names))]


def _json_models(models, atom_names):
    return [{atom: bool(world[atom]) for atom in atom_names} for world in models]


def _distance(left, right, atom_names):
    return sum(left[atom] != right[atom] for atom in atom_names)


def _minimum_change(reference, candidates, atom_names):
    distances = [min(_distance(candidate, prior, atom_names) for prior in reference)
                 for candidate in candidates]
    minimum = min(distances)
    return [candidate for candidate, distance in zip(candidates, distances) if distance == minimum], minimum


def _entailed(tree, models):
    return bool(models) and all(_holds(tree, model) for model in models)


def _json_tree(expression):
    """Compile JSON formulas to the shared evaluator, preserving opaque atoms."""
    if isinstance(expression, str):
        return ("atom", expression)
    if not isinstance(expression, dict) or len(expression) != 1:
        raise ValueError('Invalid finite propositional formula.')
    op, args = next(iter(expression.items()))
    if op == 'not':
        return ('not', _json_tree(args))
    if op not in ('and', 'or') or not isinstance(args, list):
        raise ValueError('Only not/and/or formulas are supported.')
    if not args:
        return ('constant', op == 'and')
    tree = _json_tree(args[0])
    for expression in args[1:]:
        tree = (op, tree, _json_tree(expression))
    return tree


def _json_theory_queries(atoms, beliefs, queries):
    """Evaluate unchanged JSON theories using the formula engine's valuations.

    Queries require no revision or Hamming-distance search. Enumeration has
    the same exponential cost as the existing propositional-language path.
    Original atom strings and formulas remain unchanged in the public result.
    """
    if (not isinstance(atoms, list) or not atoms
            or any(not isinstance(atom, str) or not atom for atom in atoms)
            or len(set(atoms)) != len(atoms)):
        raise ValueError('Supply distinct nonempty propositional atom strings.')
    if not isinstance(beliefs, list):
        raise ValueError('Theory beliefs must be a JSON list of formulas.')
    parsed_beliefs = [_json_tree(formula) for formula in beliefs]
    parsed_queries = {name: _json_tree(formula) for name, formula in queries.items()}
    used = set().union(*(_formula_atoms(tree) for tree in
                         [*parsed_beliefs, *parsed_queries.values()]))
    if used - set(atoms):
        raise ValueError('Formula atoms missing from declared atoms: ' +
                         ', '.join(sorted(used - set(atoms))))
    models = [world for world in _worlds(atoms)
              if all(_holds(tree, world) for tree in parsed_beliefs)]
    if not models:
        raise ValueError('Theory queries require a consistent original theory.')
    answers = {}
    for name, tree in parsed_queries.items():
        count = sum(_holds(tree, world) for world in models)
        answers[name] = {'formula': queries[name], 'true_models': count,
                         'false_models': len(models) - count,
                         'status': ('ENTAILED' if count == len(models) else
                                    'REFUTED' if count == 0 else 'UNDETERMINED')}
    literals = {atom: next(iter(values)) for atom in atoms
                if len(values := {world[atom] for world in models}) == 1}
    return {'method': 'Finite propositional unchanged-theory entailment',
            'minimum_change_distance': 0, 'entailed_literals': literals,
            'models': models, 'previous_models': len(models),
            'incoming_models': 2 ** len(atoms), 'query_answers': answers,
            'belief_change_performed': False,
            'note': 'Conditional queries evaluated over original-theory models; query antecedents are not asserted facts.'}


def _invalid_result(validation, structural_error, atoms):
    return {
        "status": "invalid_input",
        "grammar": GRAMMAR,
        "accepted_incoming": False,
        "acceptance_reason": "No semantic revision ran because the formula contract was invalid.",
        "atoms": atoms,
        "old_models": [],
        "new_models": [],
        "minimal_distance": None,
        "retained_explicit_formulas": [],
        "withdrawn_explicit_formulas": [],
        "entailed_formulas": {"in_new": [], "not_entailed_in_new": []},
        "formula_entailment": [],
        "parse_validation": validation,
        "assumptions": _assumptions() + [structural_error],
        "logical_scope": _logical_scope(),
    }


def _assumptions():
    return [
        "Each supplied identifier is an uninterpreted Boolean proposition; input strings are not natural-language statements.",
        "The finite language is the inferred formula atoms, plus atoms explicitly supplied in atoms when present.",
        "A belief state denotes all valuations satisfying the conjunction of its explicit belief formulas (logical closure is semantic).",
        "Distance is unweighted Hamming distance over the finite language: each changed atom costs one.",
        "All equally nearest incoming worlds are retained; no priorities, probabilities, or source reliabilities are inferred.",
        "For an inconsistent incoming formula, this operator rejects it and preserves the prior semantic state because no valuation can satisfy Success and Consistency together.",
        "For an inconsistent old base, there is no faithful old-model anchor; the operator uses every valuation in the declared finite language as a neutral reference for a consistent incoming formula.",
    ]


def _logical_scope():
    return {
        "revision_rule": "For consistent old models M(K) and satisfiable incoming phi: M(K * phi) = argmin_{w satisfies phi} min_{v in M(K)} Hamming(w, v).",
        "supported_fragment": [
            "finite classical propositional formulas in the documented grammar",
            "one-shot semantic revision of a logically closed theory represented by all of its models",
            "AGM Success and Consistency when the incoming formula is satisfiable",
            "AGM Extensionality because selection depends only on model sets",
            "AGM Vacuity when old beliefs and incoming formula are jointly satisfiable",
            "faithfulness: every old model has rank zero and every non-old valuation has a positive rank",
        ],
        "not_claimed": [
            "prioritized, weighted, source-sensitive, or probabilistic revision",
            "AGM contraction or iterated-revision postulates",
            "first-order, modal, temporal, paraconsistent, or natural-language semantics",
            "enumeration of every syntactic member of the infinite semantic closure",
        ],
        "scale": "Exact exhaustive enumeration: the reported valuation_count is 2 raised to the number of atoms; intended for small interactive languages.",
    }


def belief_revision(beliefs, incoming, atoms=None):
    """Revise a finite propositional belief theory by an explicit formula.

    Returns only JSON-serializable values. Invalid syntax and unsupported input
    shapes are returned as ``status: invalid_input`` with per-formula validation
    instead of producing a partial semantic result.
    """
    validation = []
    atom_names, atom_error = _validate_atoms(atoms)
    structural_errors = []
    if atom_error:
        structural_errors.append(atom_error)
    if not isinstance(beliefs, list):
        structural_errors.append("beliefs must be a JSON list of formula strings.")
        belief_items = []
    else:
        belief_items = beliefs
    parsed_beliefs = []
    for index, formula in enumerate(belief_items):
        row, tree = _validation_row("belief", index, formula)
        validation.append(row)
        if tree is not None:
            parsed_beliefs.append(tree)
    incoming_row, parsed_incoming = _validation_row("incoming", None, incoming)
    validation.append(incoming_row)
    if parsed_incoming is None:
        structural_errors.append("incoming must be one valid, nonempty formula string.")
    if any(not row["valid"] for row in validation):
        structural_errors.append("All formulas must satisfy the documented grammar before revision.")

    parsed_atoms = set().union(*(_formula_atoms(tree) for tree in parsed_beliefs),
                               _formula_atoms(parsed_incoming) if parsed_incoming else set())
    if atoms is not None and not atom_error:
        outside = sorted(parsed_atoms - set(atom_names))
        if outside:
            structural_errors.append("Formula atom(s) missing from declared atoms: " + ", ".join(outside) + ".")
    else:
        atom_names = sorted(parsed_atoms)
    if structural_errors:
        return _invalid_result(validation, " ".join(structural_errors), atom_names)

    all_worlds = _worlds(atom_names)
    old_models = [world for world in all_worlds if all(_holds(tree, world) for tree in parsed_beliefs)]
    incoming_models = [world for world in all_worlds if _holds(parsed_incoming, world)]
    old_consistent = bool(old_models)
    incoming_consistent = bool(incoming_models)

    if not incoming_consistent:
        new_models = old_models
        minimum_distance = 0 if old_models else None
        accepted, reason = False, "Incoming formula is unsatisfiable in the finite language; prior semantic state is preserved."
        policy = "inconsistent incoming: reject, preserving old models rather than fabricating a world that accepts a contradiction"
    else:
        reference = old_models if old_models else all_worlds
        new_models, minimum_distance = _minimum_change(reference, incoming_models, atom_names)
        accepted = True
        if old_models:
            reason = "Incoming formula is accepted by selecting its Hamming-nearest valuations to the old model set."
            policy = "consistent old theory: faithful Hamming preorder induced by its model set"
        else:
            reason = "Incoming formula is accepted from an inconsistent old base using the documented neutral-reference policy."
            policy = "inconsistent old theory: all valuations are neutral reference models; old_models remains empty"

    entries = []
    for index, (formula, tree) in enumerate(zip(belief_items, parsed_beliefs)):
        old_entailed = _entailed(tree, old_models)
        new_entailed = _entailed(tree, new_models)
        entries.append({"source": "belief", "index": index, "formula": formula,
                        "entailed_by_old_theory": old_entailed,
                        "entailed_by_new_theory": new_entailed,
                        "status": "retained" if new_entailed else "withdrawn"})
    entries.append({"source": "incoming", "index": None, "formula": incoming,
                    "entailed_by_old_theory": _entailed(parsed_incoming, old_models),
                    "entailed_by_new_theory": _entailed(parsed_incoming, new_models),
                    "status": "accepted" if accepted else "rejected"})
    retained = [entry["formula"] for entry in entries if entry["source"] == "belief" and entry["status"] == "retained"]
    withdrawn = [entry["formula"] for entry in entries if entry["source"] == "belief" and entry["status"] == "withdrawn"]
    return {
        "status": "revised" if accepted else "incoming_rejected_inconsistent",
        "grammar": GRAMMAR,
        "accepted_incoming": accepted,
        "acceptance_reason": reason,
        "revision_policy": policy,
        "atoms": atom_names,
        "valuation_count": len(all_worlds),
        "old_models": _json_models(old_models, atom_names),
        "new_models": _json_models(new_models, atom_names),
        "minimal_distance": minimum_distance,
        "retained_explicit_formulas": retained,
        "withdrawn_explicit_formulas": withdrawn,
        "entailed_formulas": {
            "in_new": [entry["formula"] for entry in entries if entry["entailed_by_new_theory"]],
            "not_entailed_in_new": [entry["formula"] for entry in entries if not entry["entailed_by_new_theory"]],
        },
        "formula_entailment": entries,
        "parse_validation": validation,
        "assumptions": _assumptions(),
        "logical_scope": _logical_scope(),
    }


HANDLERS = {"belief_revision": belief_revision}
