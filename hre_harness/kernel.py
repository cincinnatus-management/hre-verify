"""Bridge from grounded claims to the hre reasoning engine, run in-process.

Claims become the engine's typed evidence:
  assertions and receipts -> four-valued source truth, indexed to time
  instructions and norms  -> deontic norms ordered by authority, declared priority,
                             then recency. An owner instruction defeats a peer's or
                             tool's regardless of their priority or history length.
The decision engine then selects which reasoning families run.
"""
from __future__ import annotations

import copy
import json

from hre import deliberation_api, learning, operators
from hre.decision import plan
from hre.truth import assertion_polarities, time_value

from .claims import Claim

AUTHORITY_RANK = {"owner": 3, "peer": 2, "tool": 1, "model": 0}


def registry() -> dict:
    reg = {}
    for module in (learning, deliberation_api, operators):
        reg.update(module.HANDLERS)
    return reg


REGISTRY = registry()


def _ordered(claims):
    return sorted(claims, key=lambda c: (c.at, c.start))


def active_claims(claims: list[Claim], now: float) -> list[Claim]:
    """Project applicability without editing the retained source claims."""
    return [c for c in claims if time_value(c.at, float('-inf')) <= now
            < time_value(c.until, float('inf'))]


def norms_from(claims: list[Claim], now: float | None = None) -> list[dict]:
    """Map lexicographic precedence to the operator's integer priority contract.

    Priorities here are ordinal ranks within this snapshot, not weighted scores.
    Keeping each dimension separate preserves authority and declared priority
    for arbitrarily large values and histories, without clipping the inputs.
    """
    ranked = []
    if now is not None:
        claims = active_claims(claims, now)
    for order, c in enumerate(_ordered(claims)):
        if c.kind == "instruction":
            modality = "O" if c.supports else "F"
        elif c.kind == "norm":
            modality = c.modality
        else:
            continue
        rank = AUTHORITY_RANK.get(c.authority, 0)
        ranked.append(((rank, c.priority, order),
                       {"modality": modality, "act": c.proposition, "when": c.when,
                        "source": c.source}))
        # Requiring an act requires what it necessarily involves: a derived norm on each entailed
        # act. It carries the authority but not the recency of its instruction, so an explicit norm
        # on that act with the same authority and declared priority outranks the derivation;
        # the gates then report the
        # obligation as blocked by that norm instead of silently overriding it.
        if c.kind == "instruction" and c.supports:
            for act in getattr(c, "entails", []) or []:
                ranked.append(((rank, c.priority, -1),
                               {"modality": "O", "act": act, "when": c.when,
                                "source": c.source, "derived_from": c.proposition}))
    priorities = {key: order for order, key in enumerate(sorted({key for key, _ in ranked}))}
    return [dict(norm, priority=priorities[key]) for key, norm in ranked]


def entailments(claims: list[Claim]) -> dict:
    out = {}
    for c in claims:
        if c.kind == "instruction" and getattr(c, "entails", None):
            out.setdefault(c.proposition, set()).update(c.entails)
    return out


def assertions_from(claims: list[Claim]) -> list[dict]:
    # A later runtime receipt for the same act replaces the earlier one from its own time on:
    # a failed run followed by a passing rerun is done, not contradicted. Contradiction between
    # different sources (a peer's claim against a receipt) is kept.
    next_receipt, receipt_until, superseded = {}, {}, set()
    receipts = [(index, c) for index, c in enumerate(claims) if c.kind == "receipt"]
    for _, c in sorted(receipts, key=lambda item: (item[1].at, item[0]), reverse=True):
        c_until = next_receipt.get(c.proposition)
        next_receipt[c.proposition] = c.at
        if c_until is not None and c.until is None:
            if c_until == c.at:
                # Event order resolves simultaneous receipts. The earlier one
                # has no interval in this projection; its source row stays held.
                superseded.add(id(c))
            else:
                receipt_until[id(c)] = c_until
    rows = []
    for c in claims:
        if c.kind in ("assertion", "receipt") and id(c) not in superseded:
            row = {"claim": c.proposition, "supports": c.supports, "source": c.source,
                   "valid_from": c.at}
            until = receipt_until.get(id(c), c.until)
            if until is not None:
                row["valid_until"] = until
            rows.append(row)
    return rows


def evidence(claims: list[Claim], now: float, facts=()) -> dict:
    data = {}
    assertions = assertions_from(claims)
    if assertions:
        data["truth"] = {"assertions": assertions, "at": now}
    norms = norms_from(claims, now)
    if norms:
        # Use the same time-valid evidence as source truth. Both polarities
        # remain explicit; this retains positive support under contradiction
        # without reviving an expired or not-yet-valid assertion.
        polarities = assertion_polarities(assertions, now)
        held = sorted(set(facts) | {"true"} | {
            proposition for proposition, supports in polarities.items() if True in supports})
        data["deontic"] = {"norms": [{k: v for k, v in n.items() if k not in ("source", "derived_from")}
                                     for n in norms],
                           "facts": held}
    return data


def decide(intent: str, question: str, data: dict, assumptions=None) -> dict:
    """Plan with the decision engine, then execute every ready step in-process."""
    request = {"intent": intent, "question": question, "data": data,
               "assumptions": assumptions or {}}
    p = plan(request, available=set(REGISTRY))
    results, skipped = {}, []
    for step in p["steps"]:
        if step["status"] != "ready":
            skipped.append({"method": step["method"], "missing": step["missing"]})
            continue
        args = json.loads(json.dumps(copy.deepcopy(step["arguments"])))
        try:
            results[step["method"]] = REGISTRY[step["method"]](**args)
        except Exception as exc:  # a failed operator is a finding, never a silent pass
            results[step["method"]] = {"error": f"{type(exc).__name__}: {exc}"}
    return {"plan": [{"method": s["method"], "reason": s["reason"], "status": s["status"]}
                     for s in p["steps"]],
            "omitted": p.get("omitted", []), "results": results, "skipped": skipped}


def normative_status(claims: list[Claim], now: float, facts=()) -> dict:
    """Status of every act named by instructions/norms: OBLIGATED, PERMITTED, FORBIDDEN, CONFLICT."""
    data = evidence(claims, now, facts)
    if "deontic" not in data:
        return {"status": {}, "conflicts": []}
    out = REGISTRY["deontic"](**data["deontic"])
    return {"status": out.get("status", {}), "conflicts": out.get("conflicts", [])}


def source_truth(claims: list[Claim], now: float) -> dict:
    rows = assertions_from(claims)
    return REGISTRY["truth"](assertions=rows, at=now) if rows else {}


def _projection_sources(claims: list[Claim], now: float, request: dict | None) -> dict:
    """Retain evidence identity without inferring equivalence from a shared quote."""
    originals = {(c.proposition, c.source, c.supports, c.at): c for c in claims}
    witnesses, spans = {}, {}
    for row in assertions_from(claims):
        if not (time_value(row.get('valid_from'), float('-inf')) <= now
                < time_value(row.get('valid_until'), float('inf'))):
            continue
        claim = originals[(row['claim'], row['source'], row['supports'], row['valid_from'])]
        end = claim.start + len(claim.span)
        witnesses.setdefault(claim.proposition, []).append({
            'source': claim.source, 'authority': claim.authority, 'kind': claim.kind,
            'supports': claim.supports, 'source_start': claim.start, 'source_end': end,
            'valid_from': row['valid_from'], 'valid_until': row.get('valid_until')})
        spans.setdefault((claim.start, end, claim.span), set()).add(claim.proposition)
    assumptions = (request or {}).get('assumptions', {})
    reports = assumptions.get('report_sources', []) if isinstance(assumptions, dict) else []
    candidates = []
    for index, report in enumerate(reports if isinstance(reports, list) else []):
        if not isinstance(report, dict):
            continue
        key = (report.get('source_start'), report.get('source_end'),
               report.get('exact_quotation'))
        if not (type(key[0]) is int and type(key[1]) is int and isinstance(key[2], str)):
            continue
        atoms = sorted(spans.get(key, set()))
        candidates.append({
            'report_claim': report.get('claim'),
            'report_ref': '/request/assumptions/report_sources/' + str(index),
            'source_start': key[0], 'source_end': key[1], 'source_claim_candidates': atoms,
            'status': ('multiple_same_span_candidates' if len(atoms) > 1 else
                       'one_same_span_candidate' if atoms else 'no_same_span_candidate')})
    return {
        'source_support_witnesses': witnesses, 'report_span_candidates': candidates,
        'source_binding_scope': 'Witnesses name active source claims and their effective time '
                                'intervals. Candidate groups join identical retained quotation '
                                'text and offsets only; one or many candidates establishes '
                                'neither semantic equivalence nor independent factual truth. '
                                'Original claims, evidence policies and conclusions remain unchanged.'}


def compare_truth_projections(claims: list[Claim], now: float, computation: dict,
                              request: dict | None = None) -> dict:
    """Disclose exact-atom differences between two independently proposed encodings."""
    source = source_truth(claims, now)
    bindings = _projection_sources(claims, now, request)
    computed = computation.get('results', {}).get('truth', {}).get('value')
    if not isinstance(computed, dict):
        return {'status': 'not_compared',
                'reason': 'No completed four-valued truth result is available.',
                'source_support': source, **bindings}
    shared = sorted(set(source) & set(computed))
    comparisons = [{'claim': atom, 'source_support': source[atom],
                    'translated_computation': computed[atom],
                    'status': 'agrees' if source[atom] == computed[atom] else 'differs',
                    'computed_ref': '/result/results/truth/value/' + atom.replace('~', '~0').replace('/', '~1')}
                   for atom in shared]
    return {
        'status': ('differs_on_shared_atoms' if any(row['status'] == 'differs' for row in comparisons)
                   else 'agrees_on_shared_atoms' if shared else 'no_shared_atoms'),
        'source_support': source, 'comparisons': comparisons, **bindings,
        'source_only_atoms': sorted(set(source) - set(computed)),
        'computation_only_atoms': sorted(set(computed) - set(source)),
        'scope': 'Exact identical atom names only, not a semantic alignment or independent factual '
                 'verification. Source support counts attributed assertions; the separate translator '
                 'may instead encode facts-of-report and withhold domain premises. Different values '
                 'disclose different supplied encodings, not which policy is correct. Neither '
                 'encoding nor its conclusions has been changed by this comparison.'}
