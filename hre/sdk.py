"""Standalone pure-stdlib Python SDK and CLI for hre-verify.

Exposes deterministic verification over conflicting claims, policy norms,
defeasible rules, and evidence intervals, plus the `hre_harness` runtime
completion gate that separates proxy checks (unit tests, file reads) from
live target observations. Zero third-party dependencies, zero host paths.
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

TEMPLATES: dict[str, dict[str, Any]] = {
    "procurement": {
        "question": "Approve PO #4821 under conflicting vendor quotes and spending limits",
        "at": 10,
        "assertions": [
            {"claim": "vendor_quote_matches_po", "supports": True, "source": "sales_email", "valid_from": 0},
            {"claim": "vendor_quote_matches_po", "supports": False, "source": "erp_price_list", "valid_from": 5},
            {"claim": "budget_over_limit", "supports": True, "source": "finance_ledger", "valid_from": 0},
        ],
        "facts": ["budget_over_limit"],
        "norms": [
            {"modality": "O", "act": "release_po_4821", "when": "true", "priority": 5},
            {"modality": "F", "act": "release_po_4821", "when": "budget_over_limit", "priority": 5},
        ],
    },
    "plant-interlock": {
        "question": "Allow chiller Line 2 restart during sensor disagreement",
        "at": 15,
        "assertions": [
            {"claim": "discharge_pressure_ok", "supports": True, "source": "scada_trend", "valid_from": 0},
            {"claim": "discharge_pressure_ok", "supports": False, "source": "local_gauge", "valid_from": 10},
            {"claim": "maintenance_lockout", "supports": True, "source": "cmms_work_order", "valid_from": 0},
        ],
        "facts": ["maintenance_lockout"],
        "defeasible_rules": [
            {"name": "default_start", "premises": ["discharge_pressure_ok"], "conclusion": "safe_to_start", "priority": 1},
            {"name": "loto_override", "premises": ["maintenance_lockout"], "conclusion": {"not": "safe_to_start"}, "priority": 10},
        ],
    },
    "agent-gate": {
        "response_text": "The checkout page at https://shop.example.com/checkout is live and fixed. All 42 tests passed.",
        "observations": [
            {
                "tool": "PowerShell",
                "input": {"command": "pytest tests/test_checkout.py"},
                "output": "42 passed in 1.4s",
            }
        ],
    },
}

SCHEMAS: dict[str, dict[str, Any]] = {
    "verify": {
        "description": "Validate claims, optional policy norms, defeasible rules, and evidence intervals.",
        "required": ["assertions"],
        "fields": {
            "assertions": "List of objects: {'claim': str, 'supports': bool, 'source': str (optional), 'valid_from': number (optional)}.",
            "at": "Optional numeric timestamp used for temporal validity (default 0).",
            "queries": "Optional list of claim strings to evaluate explicitly.",
            "facts": "Optional list of active condition fact strings for norms/rules.",
            "norms": "Optional list of objects: {'modality': 'O'|'F'|'P', 'act': str, 'when': str, 'priority': number}.",
            "defeasible_rules": "Optional list of objects: {'name': str, 'premises': [str], 'conclusion': str|{'not': str}, 'priority': number}.",
            "dempster_shafer": "Optional object: {'frame': [str], 'sources': [dict], 'hypotheses': [str]}.",
            "question": "Optional human label recorded in the receipt.",
        },
        "example": {
            "assertions": [
                {"claim": "po_approved", "supports": True, "source": "ops_lead"},
                {"claim": "po_approved", "supports": False, "source": "finance_audit"},
            ],
            "at": 1,
        },
    },
    "gate": {
        "description": "Run the hre_harness completion gate separating proxy checks (unit tests, file reads) from live target observations.",
        "required": ["response_text", "observations"],
        "fields": {
            "response_text": "String containing the agent's completion claim to inspect.",
            "observations": "List of tool call dicts: {'tool': str, 'input': dict|str, 'output': str}.",
            "tool_check": "Optional dict to check a tool call against active policy claims.",
        },
        "example": TEMPLATES["agent-gate"],
    },
    "decide": {
        "description": "Plan and execute a typed multi-operator decision request.",
        "required": ["intent", "question", "data"],
        "fields": {
            "intent": "One of: assess, choose, explain, revise, learn, explore.",
            "question": "Human description of the decision.",
            "data": "Object keyed by operator name (e.g. truth, deontic, defeasible, pareto, dempster_shafer).",
            "assumptions": "Optional assumptions object.",
        },
        "example": {
            "intent": "assess",
            "question": "Check policy status",
            "data": {"deontic": {"norms": [{"modality": "O", "act": "review", "when": "true", "priority": 1}], "facts": []}},
        },
    },
}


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


def _validate_assertions(assertions: Any) -> list[dict[str, Any]]:
    if not isinstance(assertions, list):
        raise ValueError(
            "Invalid 'assertions': expected a JSON list of objects. "
            "Example: [{\"claim\": \"po_approved\", \"supports\": true, \"source\": \"finance\"}]"
        )
    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(assertions):
        if not isinstance(item, dict):
            raise ValueError(
                f"Invalid assertions[{idx}]: expected a JSON object, got {type(item).__name__}. "
                "Example: {\"claim\": \"po_approved\", \"supports\": true, \"source\": \"finance\"}"
            )
        claim = item.get("claim")
        if not isinstance(claim, str) or not claim.strip():
            raise ValueError(
                f"Invalid assertions[{idx}]: missing non-empty string field 'claim'. "
                "Example: {\"claim\": \"po_approved\", \"supports\": true, \"source\": \"finance\"}"
            )
        supports = item.get("supports")
        if not isinstance(supports, bool):
            raise ValueError(
                f"Invalid assertions[{idx}]: missing required boolean field 'supports' (true or false). "
                "Example: {\"claim\": \"" + claim + "\", \"supports\": true, \"source\": \"finance\"}"
            )
        normalized.append(item)
    return normalized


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
    validated_assertions = _validate_assertions(assertions)
    data: dict[str, Any] = {}
    truth_sec: dict[str, Any] = {"assertions": validated_assertions, "at": at}
    if queries is not None:
        truth_sec["queries"] = list(queries)
    if truth_sec["assertions"]:
        data["truth"] = truth_sec
    if defeasible_rules is not None:
        data["defeasible"] = {
            "assertions": validated_assertions,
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

    ignorance_intervals: dict[str, dict[str, float | str | None]] = {}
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


def evaluate_gate(
    response_text: str,
    observations: list[dict[str, Any]],
    *,
    tool_check: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the `hre_harness` anti-theater gate on an agent completion claim.

    Separates proxy evidence (unit tests, file reads, local prints) from live
    surface observations (web fetch, browser read, board status, service check).
    """
    if not isinstance(response_text, str) or not response_text.strip():
        raise ValueError("Invalid 'response_text': expected a non-empty string with the agent's completion claim.")
    if not isinstance(observations, list):
        raise ValueError("Invalid 'observations': expected a list of tool observation objects ({'tool', 'input', 'output'}).")
    for idx, obs in enumerate(observations):
        if not isinstance(obs, dict):
            raise ValueError(f"Invalid observations[{idx}]: expected a JSON object with 'tool', 'input', and 'output'.")

    from hre_harness import surfaces
    from hre_harness.gates import surface_gate

    parsed_obs = [
        surfaces.observe(
            str(obs.get("tool") or ""),
            obs.get("input", {}),
            str(obs.get("output") or ""),
            ok=bool(obs.get("ok", True)),
        )
        for obs in observations
    ]
    gate_out = surface_gate(response_text, parsed_obs)
    may_stop = bool(gate_out.get("may_stop"))
    receipt: dict[str, Any] = {
        "verdict": "PASS" if may_stop else "BLOCKED",
        "may_stop": may_stop,
        "open": gate_out.get("open") or [],
        "closed": gate_out.get("closed") or [],
        "unverified": gate_out.get("unverified") or [],
        "observations_count": len(observations),
        "engine_version": __version__,
        "llm_calls": 0,
    }
    if tool_check is not None:
        receipt["tool_check"] = tool_check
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

    def evaluate_gate(self, response_text: str, observations: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
        return evaluate_gate(response_text, observations, **kwargs)


def _read_json_arg(path: str | None) -> dict[str, Any]:
    if path and path != "-":
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Input file not found: {path}")
        raw = p.read_text(encoding="utf-8")
    else:
        raw = sys.stdin.read()
    parsed = json.loads(raw or "{}")
    if not isinstance(parsed, dict):
        raise ValueError("Input JSON must be an object ({...}).")
    return parsed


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
    ap = argparse.ArgumentParser(
        prog="hre-verify",
        description="Deterministic verification CLI and completion gate (0 LLM calls, SHA-256 receipts).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Quickstart:\n"
            "  hre-verify init procurement -o rules.json\n"
            "  hre-verify verify -i rules.json\n"
            "  hre-verify init agent-gate -o gate.json\n"
            "  hre-verify gate -i gate.json --strict\n"
        ),
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("families", help="List all registered reasoning operators and parameter metadata.")

    p_init = sub.add_parser(
        "init",
        help="Write a starter JSON template you can customize for your own workflow.",
    )
    p_init.add_argument("template", nargs="?", choices=sorted(TEMPLATES), help="Template name.")
    p_init.add_argument("--list", action="store_true", help="List available starter templates.")
    p_init.add_argument("--output", "-o", help="Destination JSON file path (prints to stdout if omitted).")

    p_schema = sub.add_parser("schema", help="Print the JSON input schema and working example for a command.")
    p_schema.add_argument("command", nargs="?", default="verify", choices=sorted(SCHEMAS), help="Target command schema.")

    p_run = sub.add_parser("run", help="Run a single reasoning operator by name.")
    p_run.add_argument("operator", help="Operator name (run 'hre-verify families' to list all).")
    p_run.add_argument("--input", "-i", help="JSON file with operator kwargs (or '-' for stdin).")
    p_run.add_argument("--output", "-o", help="Optional receipt output path.")

    p_verify = sub.add_parser(
        "verify",
        help="Verify assertions, policy norms, defeasible rules, and evidence intervals.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Input JSON schema (required key: assertions):\n"
            "  {\"assertions\": [{\"claim\": \"po_approved\", \"supports\": true, \"source\": \"ops\"},\n"
            "                   {\"claim\": \"po_approved\", \"supports\": false, \"source\": \"finance\"}],\n"
            "   \"at\": 1, \"facts\": [], \"norms\": [], \"defeasible_rules\": [], \"dempster_shafer\": null}\n"
            "Run 'hre-verify schema verify' or 'hre-verify init procurement -o rules.json' for a full template."
        ),
    )
    p_verify.add_argument("--input", "-i", help="JSON input file (or '-' for stdin).")
    p_verify.add_argument("--output", "-o", help="Optional receipt output path.")

    p_gate = sub.add_parser(
        "gate",
        help="Run the hre_harness completion gate (blocks unverified live claims backed only by proxy checks).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Input JSON schema (required keys: response_text, observations):\n"
            "  {\"response_text\": \"The checkout page is live and fixed.\",\n"
            "   \"observations\": [{\"tool\": \"PowerShell\", \"input\": {\"command\": \"pytest\"}, \"output\": \"42 passed\"}]}\n"
            "Run 'hre-verify init agent-gate -o gate.json' for a customizable template."
        ),
    )
    p_gate.add_argument("--input", "-i", help="JSON input file (or '-' for stdin).")
    p_gate.add_argument("--output", "-o", help="Optional receipt output path.")
    p_gate.add_argument("--strict", action="store_true", help="Exit 1 when gate verdict is BLOCKED.")

    for name, help_text in (
        ("plan", "Build a condition-driven decision plan without executing operators."),
        ("decide", "Plan and execute a typed decision request."),
    ):
        sp = sub.add_parser(name, help=help_text)
        sp.add_argument("--input", "-i", help="JSON input file (or '-' for stdin).")
        sp.add_argument("--output", "-o", help="Optional receipt output path.")

    args = ap.parse_args(argv)
    try:
        if args.cmd == "families":
            _emit(list_families())
            return 0
        if args.cmd == "init":
            if args.list or not args.template:
                _emit({"templates": {k: v.get("question") or v.get("response_text") for k, v in TEMPLATES.items()}})
                return 0
            tpl = TEMPLATES[args.template]
            if args.output:
                dest = Path(args.output)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(json.dumps(tpl, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                print(f"Wrote starter template '{args.template}' to {dest}")
            else:
                _emit(tpl)
            return 0
        if args.cmd == "schema":
            _emit(SCHEMAS[args.command])
            return 0

        payload = _read_json_arg(args.input)
        if args.cmd == "run":
            out = run_operator(args.operator, **payload)
        elif args.cmd == "plan":
            for k in ("intent", "question"):
                if k not in payload:
                    raise ValueError(f"Missing required field '{k}'. Run 'hre-verify schema decide' for expected JSON.")
            out = plan_only(
                payload["intent"],
                payload["question"],
                payload.get("data", {}),
                assumptions=payload.get("assumptions"),
            )
        elif args.cmd == "decide":
            for k in ("intent", "question"):
                if k not in payload:
                    raise ValueError(f"Missing required field '{k}'. Run 'hre-verify schema decide' for expected JSON.")
            out = decide(
                payload["intent"],
                payload["question"],
                payload.get("data", {}),
                assumptions=payload.get("assumptions"),
                sequence_from_feedback=bool(payload.get("sequence_from_feedback", False)),
            )
        elif args.cmd == "verify":
            if "assertions" not in payload:
                raise ValueError("Missing required field 'assertions'. Run 'hre-verify schema verify' for expected JSON.")
            allowed_keys = {
                "assertions", "at", "queries", "norms", "facts",
                "defeasible_rules", "dempster_shafer", "assumptions", "question",
            }
            unknown = sorted(set(payload) - allowed_keys)
            if unknown:
                raise ValueError(f"Unknown field(s) in verify input: {', '.join(unknown)}. Allowed: {', '.join(sorted(allowed_keys))}.")
            out = verify_claims(**payload)
        elif args.cmd == "gate":
            for k in ("response_text", "observations"):
                if k not in payload:
                    raise ValueError(f"Missing required field '{k}'. Run 'hre-verify schema gate' for expected JSON.")
            out = evaluate_gate(
                payload["response_text"],
                payload["observations"],
                tool_check=payload.get("tool_check"),
            )
            _emit(out, args.output)
            if args.strict and not out["may_stop"]:
                return 1
            return 0
        else:
            raise ValueError(f"Unknown command: {args.cmd}")
        _emit(out, args.output)
        return 0
    except (json.JSONDecodeError, ValueError, KeyError, TypeError, FileNotFoundError) as exc:
        print(f"hre-verify error: {exc}", file=sys.stderr)
        print("Hint: run 'hre-verify schema verify' or 'hre-verify init --list' for valid JSON templates.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(cli())
