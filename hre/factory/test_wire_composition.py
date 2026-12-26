"""Factory: bare /api/reason multi-method requests must compose, not starve.

Cross-contract fact starvation (D4) was measured two ways before this case:
(a) an earlier probe where defeasible accepts a trigger and a deontic norm
conditioned on it never activates, active_norms []; (b) an A/B run -
same result on the bare server surface while decision.run()
composes. Root cause: the wire surface executed operators directly in
isolation while the composition ledger lives in decision.run(). After the
repair the wire surface routes through the same decision execution, so
derived conclusions reach dependent operators' facts.

Discriminating pairs:
  - starved (no hand-feed): deontic.status must be {'bank_credits_for_later_use': 'FORBIDDEN'}
  - direct single-method requests still return the bare operator value shape
"""
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hre import decision as decision_mod  # noqa: E402


def _reason_payload():
    return {"methods": ["defeasible", "deontic"],
            "defeasible": {"facts": ["credits_expire_at_reset"],
                           "rules": [{"name": "r1", "premises": ["credits_expire_at_reset"],
                                      "conclusion": "banking_not_permitted", "kind": "defeasible"}]},
            "deontic": {"norms": [{"modality": "F", "act": "bank_credits_for_later_use",
                                   "when": "banking_not_permitted", "priority": 5}],
                        "facts": ["credits_expire_at_reset"]}}


def _composed_response(payload):
    """Mirror of the repaired do_POST execution path (kept in one place)."""
    return decision_mod.execute_reason_request(payload, decision_mod.public_operators())


def test_starved_composition_now_derives_forbidden():
    out = _composed_response(_reason_payload())
    results = out["results"]
    assert results["defeasible"]["accepted"] == ["banking_not_permitted", "credits_expire_at_reset"], \
        results["defeasible"]["accepted"]
    deon = results["deontic"]
    assert deon["status"] == {"bank_credits_for_later_use": "FORBIDDEN"}, deon["status"]
    assert deon["active_norms"], "the norm conditioned on the derived fact must be active"
    return {"deontic_status": deon["status"]}


def test_composition_receipt_notes_injection():
    out = _composed_response(_reason_payload())
    composition = out.get("composition") or {}
    assert composition, "composition provenance must be present on a composed multi-method request"
    return {"composition": composition}


def test_single_method_request_unchanged():
    payload = {"methods": ["truth"], "truth": {"assertions": [{"claim": "x", "supports": True}],
                                               "queries": ["y"], "at": "2026-10-29"}}
    out = _composed_response(payload)
    assert out["results"]["truth"]["x"] == "TRUE", out["results"]["truth"]
    assert out["results"]["truth"]["y"] == "NEITHER(no info)"
    return {"truth": out["results"]["truth"]}


def test_unknown_operator_reports_error_not_crash():
    payload = {"methods": ["no_such_operator"]}
    out = _composed_response(payload)
    assert out["results"] == {}
    assert "no_such_operator" in out.get("errors", {}), out
    return {"errors": out.get("errors")}


def test_needs_input_surfaces_when_requirements_unmet():
    # needs_input is a planning-time input-adequacy gate: it fires on the
    # composed multi-method path (where plan() runs). A bare single-method
    # call keeps direct operator access, as before this repair.
    payload = {"methods": ["dempster_shafer", "deontic"],
               "dempster_shafer": {"frame": ["a", "b"],
                                   "sources": [{"a": 0.6, "(a,b)": 0.4}, {"b": 0.5, "(a,b)": 0.5}],
                                   "hypotheses": ["a"]},
               "deontic": {"norms": [{"modality": "P", "act": "ask_owner", "when": "true"}],
                           "facts": []}}
    out = _composed_response(payload)
    rows = {row["method"]: row for row in out["execution"]}
    assert rows["dempster_shafer"]["status"] == "needs_input", out["execution"]
    assert rows["dempster_shafer"]["missing"], "the unmet independence requirement must be named"
    assert rows["deontic"]["status"] == "executed", out["execution"]
    return {"execution": out["execution"]}


TESTS = [
    ("starved_composition_now_derives_forbidden", test_starved_composition_now_derives_forbidden),
    ("composition_receipt_notes_injection", test_composition_receipt_notes_injection),
    ("single_method_request_unchanged", test_single_method_request_unchanged),
    ("unknown_operator_reports_error_not_crash", test_unknown_operator_reports_error_not_crash),
    ("needs_input_surfaces_when_requirements_unmet", test_needs_input_surfaces_when_requirements_unmet),
    ("wire_emits_interactive_inquiry_on_open_fork", lambda: test_wire_emits_interactive_inquiry_on_open_fork()),
    ("wire_inquiry_conditional_when_resolved", lambda: test_wire_inquiry_conditional_when_resolved()),
]


def test_wire_emits_interactive_inquiry_on_open_fork():
    # The engine is not an answer machine. When a fork stays open (a truth
    # contradiction + a Pareto trade-off), the live wire returns an
    # interactive inquiry when the optional hre.inquiry module is present.
    payload = {"methods": ["truth", "pareto"], "question": "which?",
               "truth": {"assertions": [{"claim": "g", "supports": True},
                                        {"claim": "g", "supports": False}],
                         "queries": ["g"]},
               "pareto": {"alternatives": [
                   {"name": "a", "objectives": {"m": 0.9, "s": 0.3}},
                   {"name": "b", "objectives": {"m": 0.3, "s": 0.9}}],
                   "directions": {"m": "max", "s": "max"}}}
    out = decision_mod.execute_reason_request(payload, decision_mod.public_operators())
    inq = out.get("inquiry")
    assert inq, f"wire must carry inquiry: {list(out)}"
    assert inq["status"] == "needs_clarification", inq["status"]
    assert len(inq["open_forks"]) == 2, inq["open_forks"]
    assert inq["combination_pathways"], "open forks must compose combination pathways"
    for fork in inq["open_forks"]:
        assert fork["foundational_question"] and fork["branches"]
    blob = json.dumps(out).lower()
    assert not any(w in blob for w in ['"confidence"', '"probability"', '"score"', '"rank"']), \
        "engine must not fabricate a confidence/score/rank field"


def test_wire_inquiry_conditional_when_resolved():
    # The other side of the contract: sources agree + one dominant alternative ->
    # no fork stays open, so NO question; status 'conditional_result' because the
    # answer holds for the supplied inputs, which the executor did not validate.
    payload = {"methods": ["truth", "pareto"], "question": "control",
               "truth": {"assertions": [{"claim": "ok", "supports": True},
                                        {"claim": "ok", "supports": True}],
                         "queries": ["ok"]},
               "pareto": {"alternatives": [
                   {"name": "a", "objectives": {"m": 0.9, "s": 0.9}},
                   {"name": "b", "objectives": {"m": 0.2, "s": 0.1}}],
                   "directions": {"m": "max", "s": "max"}}}
    out = decision_mod.execute_reason_request(payload, decision_mod.public_operators())
    inq = out.get("inquiry")
    assert inq and inq["status"] == "conditional_result", inq
    assert not inq["open_forks"] and inq["settled_answers"]

if __name__ == "__main__":
    failures = 0
    for name, fn in TESTS:
        try:
            detail = fn()
            print("PASS", name)
        except Exception as exc:
            failures += 1
            print("FAIL", name, ":", exc)
    print(f"=== {len(TESTS) - failures}/{len(TESTS)} passed ===")
    sys.exit(1 if failures else 0)


def test_empty_data_plan_returns_empty_plan_not_silent_none():
    # Regression (GO merge 2026-10-30): on origin/main d352ba1, plan()'s guard +
    # adjudication + return tail sat inside the `for name in data:` loop, so an
    # empty data object fell off the end of the function and plan() returned
    # None; run() then crashed with TypeError at planned['steps'] and the bare
    # wire returned an empty body with HTTP 000 where branch bytes returned a
    # clean 400. The dedented tail makes the empty-plan case an honest plan:
    # zero steps, zero omissions, no crash, no silent None.
    planned = decision_mod.plan({"intent": "assess", "question": "q", "data": {}},
                                decision_mod.public_operators())
    assert isinstance(planned, dict), "plan() must return a dict even for empty data"
    assert planned["steps"] == [] and planned["omitted"] == []


def test_wire_empty_contracts_degrade_loud_not_connection_kill():
    # Wire surface of the same regression: a multi-method body with no contract
    # sections must return the structured error/execution shape (or a named
    # plan error), never raise out of the handler and kill the connection.
    payload = {"methods": ["defeasible", "deontic"]}
    out = decision_mod.execute_reason_request(payload, decision_mod.public_operators())
    assert isinstance(out, dict) and set(out) >= {"results", "errors", "execution"}
    assert out["results"] == {} and out["execution"] == []
