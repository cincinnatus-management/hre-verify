"""Factory: learned sequencing may not starve cross-contract composition (order-independence).

Feedback-ordered run (measured before the composition-debt audit):
sequence_from_feedback with UCB recommending deontic executes it BEFORE the
defeasible that derives its norm condition - status {}, active_norms [],
sequencing applied=true, no warning. The composition-debt audit
(a1ab0c5, order-independence repair) must repair any such reorder: the
starved pass is re-executed with the derived facts, both passes stay in the
receipt, and the final deontic result activates the norm.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hre.decision import public_operators, run  # noqa: E402


def _request():
    return {"intent": "learn",
            "sequence_from_feedback": True,
            "question": "Learned reorder: UCB recommends deontic before its feeder defeasible",
            "data": {
                "defeasible": {"facts": ["credits_expire_at_reset"],
                               "rules": [{"name": "r1", "premises": ["credits_expire_at_reset"],
                                          "conclusion": "banking_not_permitted",
                                          "kind": "defeasible"}]},
                "deontic": {"norms": [{"modality": "F", "act": "bank_credits_for_later_use",
                                       "when": "banking_not_permitted", "priority": 5}],
                            "facts": ["credits_expire_at_reset"]},
                "reinforcement": {"actions": ["deontic", "defeasible"],
                                  "episodes": [
                                      {"source": "astra_d1", "context": "default",
                                       "action": "deontic", "reward": 5},
                                      {"source": "astra_d2", "context": "default",
                                       "action": "defeasible", "reward": 1},
                                      {"source": "astra_d3", "context": "default",
                                       "action": "deontic", "reward": 4}]}}}


def test_learned_reorder_still_delivers_derived_norm():
    out = run(_request(), public_operators())
    seq = out.get("sequencing") or {}
    assert seq.get("applied") is True, "the D-run must actually exercise the reorder"
    assert seq.get("execution_order"), seq
    assert "deontic" in seq.get("execution_order", []) and "defeasible" in seq.get("execution_order", [])
    deon = (out["results"].get("deontic") or {}).get("value", {})
    assert deon.get("status") == {"bank_credits_for_later_use": "FORBIDDEN"}, deon.get("status")
    assert len(deon.get("active_norms") or []) == 1
    return {"deontic_status": deon.get("status")}


def test_starved_pass_is_repaired_not_silent():
    out = run(_request(), public_operators())
    rows = {row["method"]: row for row in out["execution"]}
    deontic_row = rows["deontic"]
    debt = deontic_row.get("composition_debt") or {}
    if seq_reorder_put_deontic_first(out):
        assert debt.get("repair") == "reexecuted_with_derived_facts", debt
        assert "banking_not_permitted" in (debt.get("injected_facts") or []), debt
    assert rows["defeasible"]["status"] == "executed"
    return {"composition_debt": debt}


def seq_reorder_put_deontic_first(out):
    order = (out.get("sequencing") or {}).get("execution_order") or []
    return order.index("deontic") < order.index("defeasible") if "defeasible" in order else False


def test_starved_first_pass_stays_visible_in_receipt():
    # Both passes stay in the receipt: the audit never hides the starved
    # first execution (no silent substitution).
    out = run(_request(), public_operators())
    deon = (out["results"].get("deontic") or {}).get("value", {})
    notes = (out.get("composition") or {}).get("derived_facts_carried") or []
    assert any(note.get("into") == "deontic" and
               "banking_not_permitted" in (note.get("injected_facts") or [])
               for note in notes), notes
    assert deon.get("status") == {"bank_credits_for_later_use": "FORBIDDEN"}
    return {"composition_notes": len(notes)}


TESTS = [
    ("learned_reorder_still_delivers_derived_norm", test_learned_reorder_still_delivers_derived_norm),
    ("starved_pass_is_repaired_not_silent", test_starved_pass_is_repaired_not_silent),
    ("starved_first_pass_stays_visible_in_receipt", test_starved_first_pass_stays_visible_in_receipt),
]

if __name__ == "__main__":
    failures = 0
    for name, fn in TESTS:
        fn()          # asserts raise; nothing returns values (assert-only battery)
        print("PASS", name)
    print(f"=== {len(TESTS)}/{len(TESTS)} passed ===")
    sys.exit(1 if failures else 0)
