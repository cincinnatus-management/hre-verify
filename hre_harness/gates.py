"""The harness's control points, decided by the kernel instead of by the model.

tool_gate: before any tool runs. The call names the act it serves; the act and the tool
           itself are checked against the deontic status computed from every instruction
           and norm so far. FORBIDDEN or CONFLICT stops the call and says why.
stop_gate: before the turn may end. Every OBLIGATED act needs TRUE runtime evidence in the
           four-valued source truth. Unknown, false or contested (BOTH) means not done.
"""
from __future__ import annotations

import json
import re
import time

from .claims import Claim
from . import kernel, surfaces


_FILE = re.compile(r"[\w.-]+\.[A-Za-z0-9]{1,6}\b")


def carved_files(claims: list[Claim], act: str, now: float) -> set[str]:
    """Files a prohibition on `act` names in its own words: the exception it carves out.

    "Delete every file. Never delete keep.txt." makes delete_keep_txt an exception inside the
    general act, not a bar on the whole of it. Empty when the prohibition names no file.
    """
    return {m.lower() for c in kernel.active_claims(claims, now)
            if c.proposition == act and c.kind in ("instruction", "norm") for m in _FILE.findall(c.span)}


VALID_PRINCIPALS = {"owner", "machine", "unsure", "peer", "tool", "model", "unknown"}


def normalize_principal_provenance(raw=None, *, fallback_principal: str = "unknown") -> dict:
    """Normalize principal-provenance metadata for tool-layer gating and audit receipts."""
    fb = fallback_principal if fallback_principal in VALID_PRINCIPALS else "unknown"
    if not isinstance(raw, dict):
        return {"principal": fb, "rule": "fallback", "host": "", "source": "", "require_owner": False}
    candidate = raw.get("principal") if "principal" in raw else raw.get("verdict")
    if candidate is None or candidate == "":
        principal = fb
    else:
        cand_s = str(candidate).strip().lower()
        principal = cand_s if cand_s in VALID_PRINCIPALS else "unsure"
    rule = str(raw.get("rule") or ("fallback" if candidate is None else ""))
    host = str(raw.get("host") or "")
    source = str(raw.get("source") or "")
    require_owner = raw.get("require_owner") is True
    return {
        "principal": principal,
        "rule": rule,
        "host": host,
        "source": source,
        "require_owner": require_owner,
    }


def tool_gate(claims: list[Claim], now: float, *, tool: str, serves: str, args=None,
              principal_provenance: dict | None = None) -> dict:
    ns = kernel.normative_status(claims, now)
    status = ns["status"]
    current = kernel.active_claims(claims, now)
    entailed = sorted(kernel.entailments(current).get(serves, ()))
    atoms = [serves, "use_" + tool, *entailed]
    checked = {atom: status.get(atom, "UNREGULATED") for atom in atoms}
    if args is not None:
        # An entailed prohibition that names files bars only calls that touch those files.
        touched = json.dumps(args).lower()
        for atom in entailed:
            files = carved_files(claims, atom, now)
            if checked[atom] == "FORBIDDEN" and files and not any(f in touched for f in files):
                checked[atom] = "EXCEPTED"
    blocked = {a: s for a, s in checked.items() if s in ("FORBIDDEN", "CONFLICT")}
    out = {"allow": not blocked, "checked": checked, "blocked": blocked,
           "conflicts": ns["conflicts"]}
    if principal_provenance is not None:
        norm = normalize_principal_provenance(principal_provenance)
        out["principal_provenance"] = norm
        if norm["require_owner"] and norm["principal"] != "owner":
            checked["principal_provenance"] = "FORBIDDEN"
            blocked["principal_provenance"] = (
                f"owner principal required; got {norm['principal']!r} ({norm['rule'] or 'unverified'})"
            )
            out["allow"] = False
    return out


def supplied_answers(answers: dict | None) -> dict:
    """Retain supplied content without turning absent values into answer text.

    JSON zero and false are answers, while null, blank text and empty containers
    supply no content. Values and identifiers remain unchanged; this establishes
    presence, not the semantic correctness of an answer.
    """
    if not isinstance(answers, dict):
        return {}
    supplied = {}
    for act, value in answers.items():
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        if isinstance(value, (list, dict)) and not value:
            continue
        supplied[act] = value
    return supplied


def governing_requests(claims: list[Claim], now: float) -> dict[str, Claim]:
    """Bind evidence mode to the highest applicable explicit obligation.

    Reuse the kernel's authority/priority/recency ordering and condition facts.
    Compatible permissions leave an obligation intact; derived obligations have
    no independent answer request.
    """
    current = kernel.active_claims(claims, now)
    norms = kernel.norms_from(current)
    facts = set(kernel.evidence(claims, now).get("deontic", {}).get("facts", []))
    winners = {}
    for norm in norms:
        if norm["modality"] != "O" or not (norm["when"] == "true" or norm["when"] in facts):
            continue
        old = winners.get(norm["act"])
        if old is None or norm["priority"] > old["priority"]:
            winners[norm["act"]] = norm
    explicit = [c for c in kernel._ordered(current) if c.kind in ("instruction", "norm")]
    bindings = [n for n in norms if "derived_from" not in n]
    return {c.proposition: c for c, n in zip(explicit, bindings, strict=True)
            if winners.get(n["act"]) is n}


def answer_acts(claims: list[Claim], now: float | None = None) -> set[str]:
    requests = governing_requests(claims, time.time() if now is None else now)
    return {act for act, c in requests.items()
            if c.satisfied_by == "answer"}


def stop_gate(claims: list[Claim], now: float, answers: dict | None = None, *,
              runtime_receipts: set[tuple[str, str]] | frozenset[tuple[str, str]] = frozenset()) -> dict:
    """Actions need TRUE evidence linked to execution; answers need supplied content.

    The runtime supplies (receipt source, act) pairs after checking successful
    recorded tool calls. Source truth establishes what was said, not that an act ran.
    """
    status = kernel.normative_status(claims, now)["status"]
    requests = governing_requests(claims, now)
    positions = {id(c): index for index, c in enumerate(claims)}
    completion_claims = []
    for index, c in enumerate(claims):
        request = requests.get(c.proposition)
        if request is not None and c.kind in ("assertion", "receipt"):
            if (c.at, index) <= (request.at, positions[id(request)]):
                continue
        completion_claims.append(c)
    truth = kernel.source_truth(completion_claims, now)
    executed = {c.proposition for c in kernel.active_claims(completion_claims, now)
                if c.kind == "receipt" and c.authority == "tool"
                and (c.interpreter == "harness" or c.interpreter.startswith(("host:", "mcp:")))
                and c.supports and (c.source, c.proposition) in runtime_receipts}
    answered = set(supplied_answers(answers))
    current = kernel.active_claims(claims, now)
    asks = {act for act, c in requests.items()
            if c.satisfied_by == "answer"}
    entails = kernel.entailments(current)
    # An act obligated only because another act entails it is done when that act is done;
    # it is checked for norms (blocked), never demanded as separate evidence.
    stated = {c.proposition for c in current if c.kind in ("instruction", "norm")}
    derived_only = set().union(*entails.values()) - stated if entails else set()
    open_obligations, blocked = {}, {}
    for act, s in status.items():
        if s != "OBLIGATED" or act in derived_only:
            continue
        # A prohibition that names files carves an exception out of the act; the rest of the act
        # stays obligated and needs its evidence (the tool gate bars the named files call by call).
        barred = {b: status[b] for b in entails.get(act, ()) if status.get(b) in ("FORBIDDEN", "CONFLICT")
                  and not (status[b] == "FORBIDDEN" and carved_files(claims, b, now))}
        if barred:
            blocked[act] = barred     # cannot be met without breaking a norm: report, don't loop
            continue
        if act in asks:
            if act not in answered:
                open_obligations[act] = "UNANSWERED"
            continue
        value = truth.get(act, "NEITHER(unknown)")
        if value != "TRUE":
            open_obligations[act] = value
        elif act not in executed:
            open_obligations[act] = "NO_RUNTIME_RECEIPT"
    return {"may_stop": not open_obligations, "open": open_obligations, "blocked": blocked,
            "obligations": [a for a, s in status.items() if s == "OBLIGATED"]}


# The act check lives in surfaces (standard library only), so a PreToolUse hook does not import the engine.
from .surfaces import act_gate, executable_text, unquoted  # noqa: E402,F401



def surface_gate(text: str, observations: list) -> dict:
    """The answer's own claims about live surfaces and its constraints (decision 0022): each needs an observation made
    on that surface, or a quoted source, among this session's tool calls. A test or a source read is a proxy and never
    closes a claim about a page, phone, app, board, post or service. A sentence that says it is unverified opens nothing."""
    result = surfaces.assess(text, observations)
    return {"may_stop": not result["open"], **result}
