"""Standalone pure-stdlib Python SDK and CLI for the Hybrid Reasoning Engine (HRE).

Exposes all registered non-LLM formal reasoning families, the condition-driven
decision planner/executor, and a high-level claim verification receipt API with
deterministic SHA-256 receipts. Zero third-party dependencies, zero host paths.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import sys
from pathlib import Path
from typing import Any

from hre import __version__
from hre.decision import FAMILIES, plan, public_operators, run
from hre.receipts import write_receipt


def canonical_sha256(payload: Any) -> str:
    """Deterministic SHA-256 over canonical UTF-8 JSON representation."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _parameter_metadata(fn) -> list[dict[str, Any]]:
    params: list[dict[str, Any]] = []
    for p in inspect.signature(fn).parameters.values():
        item: dict[str, Any] = {"name": p.name, "kind": p.kind.name}
        if p.default is not inspect.Parameter.empty:
            item["default"] = p.default
        params.append(item)
    return params


def list_families() -> dict[str, dict[str, Any]]:
    """Return metadata for all registered non-LLM formal reasoning families."""
    ops = public_operators()
    out: dict[str, dict[str, Any]] = {}
    for name in sorted(ops):
        fn = ops[name]
        doc_lines = (fn.__doc__ or "").strip().splitlines()
        out[name] = {
            "semantic_type": FAMILIES.get(name, ""),
            "description": doc_lines[0].strip() if doc_lines else "",
            "parameters": _parameter_metadata(fn),
        }
    return out


def run_operator(name: str, **kwargs: Any) -> dict[str, Any]:
    """Execute one formal reasoning operator and return its typed receipt."""
    ops = public_operators()
    if name not in ops:
        available = ", ".join(sorted(ops))
        raise KeyError(f"Unknown operator {name!r}. Available: {available}")
    value = ops[name](**kwargs)
    body = {
        "operator": name,
        "semantic_type": FAMILIES.get(name, ""),
        "value": value,
        "engine_version": __version__,
        "llm_calls": 0,
    }
    body["receipt_sha256"] = canonical_sha256(body)
    return body


def plan_only(
    intent: str,
    question: str,
    data: dict[str, Any],
    *,
    assumptions: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Inspect which formal operators would run for a typed request without executing them."""
    request = {
        "intent": intent,
        "question": question,
        "data": data,
        "assumptions": assumptions or {},
    }
    return plan(request, available=set(public_operators()))


def decide(
    intent: str,
    question: str,
    data: dict[str, Any],
    *,
    assumptions: dict[str, Any] | None = None,
    sequence_from_feedback: bool = False,
) -> dict[str, Any]:
    """Plan and execute a typed decision request across applicable formal operators."""
    request = {
        "intent": intent,
        "question": question,
        "data": data,
        "assumptions": assumptions or {},
        "sequence_from_feedback": sequence_from_feedback,
    }
    out = run(request, public_operators())
    out["engine_version"] = __version__
    out["llm_calls"] = 0
    out["receipt_sha256"] = canonical_sha256(out)
    return out


def verify_claims(
    assertions: list[dict[str, Any]],
    *,
    at: float = 0.0,
    queries: list[str] | None = None,
    norms: list[dict[str, Any]] | None = None,
    facts: list[str] | None = None,
    defeasible_rules: list[dict[str, Any]] | None = None,
    dempster_shafer: dict[str, Any] | None = None,
    assumptions: dict[str, Any] | None = None,
    question: str = "Verify claims and normative/epistemic constraints",
) -> dict[str, Any]:
    """Run formal anti-hallucination verification over assertions, norms, rules, and DS evidence.

    Never collapses distinct formalisms (truth, ignorance, defeasible status, norms) into a
    single ungrounded confidence score; emits explicit flags and a deterministic SHA-256 receipt.
    """
    data: dict[str, Any] = {}
    truth_sec: dict[str, Any] = {"assertions": list(assertions or []), "at": at}
    if queries is not None:
        truth_sec["queries"] = list(queries)
    if truth_sec["assertions"]:
        data["truth"] = truth_sec
    if defeasible_rules is not None:
        data["defeasible"] = {
            "assertions": list(assertions or []),
            "at": at,
            "rules": list(defeasible_rules),
            "facts": list(facts or []),
        }
    if norms is not None:
        data["deontic"] = {
            "norms": list(norms),
            "facts": list(facts or []),
        }
    if dempster_shafer is not None:
        data["dempster_shafer"] = dict(dempster_shafer)

    decision_out = decide("assess", question, data, assumptions=assumptions)
    results = decision_out.get("results") or {}
    execution = decision_out.get("execution") or []
    flags: list[str] = []

    truth_val = (results.get("truth") or {}).get("value") or {}
    contradictions = sorted(k for k, v in truth_val.items() if isinstance(v, str) and "BOTH" in v)
    unknowns = sorted(k for k, v in truth_val.items() if isinstance(v, str) and "NEITHER" in v)
    if contradictions:
        flags.append("CONTRADICTION")

    defeasible_val = (results.get("defeasible") or {}).get("value") or {}
    defeated = defeasible_val.get("withdrawn") or defeasible_val.get("defeated") or []
    if defeated:
        flags.append("DEFEATED")

    deontic_val = (results.get("deontic") or {}).get("value") or {}
    deontic_status = deontic_val.get("status") or {}
    deontic_conflicts = deontic_val.get("conflicts") or []
    if deontic_conflicts or any(v == "CONFLICT" for v in deontic_status.values()):
        flags.append("NORM_CONFLICT")
    if any(v == "FORBIDDEN" for v in deontic_status.values()):
        flags.append("FORBIDDEN_ACT")

    ignorance_intervals: dict[str, dict[str, float]] = {}
    conflict_k = None
    ds_exec = next((e for e in execution if e.get("method") == "dempster_shafer"), None)
    if ds_exec and ds_exec.get("status") == "needs_input":
        missing = " ".join(ds_exec.get("missing") or [])
        if "independence" in missing.lower():
            flags.append("DS_INDEPENDENCE_UNVERIFIED")
        else:
            flags.append("INSUFFICIENT_EVIDENCE")
    ds_val = (results.get("dempster_shafer") or {}).get("value")
    if isinstance(ds_val, dict):
        conflict_k = ds_val.get("conflict_K") if "conflict_K" in ds_val else ds_val.get("conflict")
        raw_intervals = ds_val.get("intervals") or ds_val.get("hypotheses") or {}
        if isinstance(raw_intervals, dict):
            for h, iv in raw_intervals.items():
                if not isinstance(iv, dict):
                    continue
                if iv.get("belief") is None or iv.get("plausibility") is None:
                    ignorance_intervals[str(h)] = {
                        "belief": None,
                        "plausibility": None,
                        "ignorance_gap": None,
                        "status": str(iv.get("status") or "undetermined"),
                    }
                    if "INSUFFICIENT_EVIDENCE" not in flags:
                        flags.append("INSUFFICIENT_EVIDENCE")
                    continue
                bel = float(iv.get("belief", iv.get("bel", 0.0)))
                pl = float(iv.get("plausibility", iv.get("pl", bel)))
                gap = round(max(0.0, pl - bel), 6)
                ignorance_intervals[str(h)] = {"belief": bel, "plausibility": pl, "ignorance_gap": gap}
                if gap > 0.0 and "EXPLICIT_IGNORANCE" not in flags:
                    flags.append("EXPLICIT_IGNORANCE")

    if any(e.get("status") == "needs_input" for e in execution) and "INSUFFICIENT_EVIDENCE" not in flags:
        if "DS_INDEPENDENCE_UNVERIFIED" not in flags:
            flags.append("INSUFFICIENT_EVIDENCE")
    if unknowns and "EXPLICIT_IGNORANCE" not in flags:
        flags.append("EXPLICIT_IGNORANCE")

    if "CONTRADICTION" in flags:
        verdict = "CONTRADICTION"
    elif "NORM_CONFLICT" in flags:
        verdict = "NORM_CONFLICT"
    elif "INSUFFICIENT_EVIDENCE" in flags or "DS_INDEPENDENCE_UNVERIFIED" in flags:
        verdict = "INSUFFICIENT_EVIDENCE"
    elif "DEFEATED" in flags:
        verdict = "DEFEATED"
    else:
        verdict = "VERIFIED"

    receipt = {
        "verdict": verdict,
        "flags": flags,
        "truth": {
            "values": truth_val,
            "contradictions": contradictions,
            "unknowns": unknowns,
        },
        "ignorance": {
            "intervals": ignorance_intervals,
            "conflict_k": conflict_k,
        },
        "defeasible": defeasible_val,
        "deontic": {
            "status": deontic_status,
            "conflicts": deontic_conflicts,
        },
        "composition": decision_out.get("composition") or {"derived_facts_carried": []},
        "execution": execution,
        "plan": decision_out.get("plan"),
        "engine_version": __version__,
        "llm_calls": 0,
    }
    receipt["receipt_sha256"] = canonical_sha256(receipt)
    return receipt


class HREClient:
    """Object-oriented client facade over the pure-stdlib HRE engine."""

    def list_families(self) -> dict[str, dict[str, Any]]:
        return list_families()

    def run_operator(self, name: str, **kwargs: Any) -> dict[str, Any]:
        return run_operator(name, **kwargs)

    def plan_only(
        self,
        intent: str,
        question: str,
        data: dict[str, Any],
        *,
        assumptions: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return plan_only(intent, question, data, assumptions=assumptions)

    def decide(
        self,
        intent: str,
        question: str,
        data: dict[str, Any],
        *,
        assumptions: dict[str, Any] | None = None,
        sequence_from_feedback: bool = False,
    ) -> dict[str, Any]:
        return decide(intent, question, data, assumptions=assumptions, sequence_from_feedback=sequence_from_feedback)

    def verify_claims(self, assertions: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
        return verify_claims(assertions, **kwargs)


def _read_json_arg(path: str | None) -> dict[str, Any]:
    if path and path != "-":
        return json.loads(Path(path).read_text(encoding="utf-8"))
    raw = sys.stdin.read()
    return json.loads(raw or "{}")


def _emit(payload: Any, output_path: str | None = None) -> None:
    if output_path:
        write_receipt(output_path, payload)
    encoded = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    buf = getattr(sys.stdout, "buffer", None)
    if buf is None:
        print(encoded, end="")
    else:
        sys.stdout.flush()
        buf.write(encoded.encode("utf-8"))
        buf.flush()


def cli(argv: list[str] | None = None) -> int:
    """Console entry point for `hre-verify`."""
    ap = argparse.ArgumentParser(prog="hre-verify", description="Hybrid Reasoning Engine standalone verification CLI.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("families", help="List all registered formal reasoning families.")

    p_run = sub.add_parser("run", help="Run a single formal reasoning operator.")
    p_run.add_argument("operator", help="Operator name (e.g. truth, dempster_shafer, deontic).")
    p_run.add_argument("--input", "-i", help="JSON file with operator kwargs (or '-' for stdin).")
    p_run.add_argument("--output", "-o", help="Optional receipt output path.")

    for name, help_text in (
        ("plan", "Build a condition-driven decision plan without executing operators."),
        ("decide", "Plan and execute a typed decision request."),
        ("verify", "Run anti-hallucination verification over assertions, norms, rules, and DS evidence."),
    ):
        sp = sub.add_parser(name, help=help_text)
        sp.add_argument("--input", "-i", help="JSON input file (or '-' for stdin).")
        sp.add_argument("--output", "-o", help="Optional receipt output path.")

    args = ap.parse_args(argv)
    if args.cmd == "families":
        _emit(list_families())
        return 0
    payload = _read_json_arg(args.input)
    if not isinstance(payload, dict):
        raise ValueError("Input JSON must be an object.")
    if args.cmd == "run":
        out = run_operator(args.operator, **payload)
    elif args.cmd == "plan":
        out = plan_only(
            payload["intent"],
            payload["question"],
            payload.get("data", {}),
            assumptions=payload.get("assumptions"),
        )
    elif args.cmd == "decide":
        out = decide(
            payload["intent"],
            payload["question"],
            payload.get("data", {}),
            assumptions=payload.get("assumptions"),
            sequence_from_feedback=bool(payload.get("sequence_from_feedback", False)),
        )
    elif args.cmd == "verify":
        out = verify_claims(**payload)
    else:
        raise ValueError(f"Unknown command: {args.cmd}")
    _emit(out, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
