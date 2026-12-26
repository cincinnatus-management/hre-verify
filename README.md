# `hre-verify`: Deterministic Verification & Anti-Theater Gate

`hre-verify` is a pure Python standard library verification engine, 50-case ground-truth benchmark, and runtime anti-theater gate for AI agent workflows. Every formal check executes deterministically with 0 LLM calls and emits a canonical SHA-256 receipt.

Published by Cincinnatus Management LLC (https://cincinnatusmanagement.com, info@cincinnatusmanagement.com) for engineers building deterministic verification into agent runtimes, with founding-engineer inquiries welcome via info@cincinnatusmanagement.com.

## Why Deterministic Verification

Language models frequently flatten conflicting sources into one confident answer, collapse explicit ignorance intervals into point estimates, ignore base rates, miss conflicting obligations, or report tasks complete after running only proxy checks such as unit tests or file reads. `hre-verify` separates language extraction from formal verification so contradictions, ignorance intervals, defeated defaults, and missing runtime observations stay explicit.

## Components

1. **Pure-Stdlib Formal Engine (`hre`):**
   - **23 registered reasoning families** (`hre.decision.FAMILIES`): Belnap FOUR (`truth`), Kleene K3 / Belnap connectives (`many_valued`), graded `fuzzy` logic with hedges, `bayes`, `bayesian_network`, `dempster_shafer` (with explicit independence gating), `possibility` (Pi/N), `defeasible`, `defeasible_arguments`, Dalal belief `revision`, Dung `argumentation`, `deontic` norms, `temporal` fluents, `abduction`, `causal` `do()` interventions and counterfactuals, `model_based` diagnosis, `qualitative` signs, `pareto` dominance, Bernoulli naive Bayes `inductive` learning, `case_based` retrieval, `analogical` mapping, `reinforcement`, and `exploration`.
   - **Condition-driven planner (`hre.decision.plan`):** Selects applicable operators from typed `intent` (`assess`, `choose`, `explain`, `revise`, `learn`, `explore`) and supplied `data` contracts.
   - **SDK, CLI, and MCP server (`hre.sdk`, `hre.mcp_server`):** No third-party runtime dependencies (`Python >= 3.11`), atomic JSON receipts, `hre-verify` CLI, and `hre-mcp` JSON-RPC 2.0 server (`stdio` and loopback Streamable HTTP).
2. **Anti-Theater Runtime Gate (`hre_harness` gate core):**
   - **Grounded claims (`claims.py`, `kernel.py`, `gates.py`):** Requires exact source-span citations (`ground()`) and enforces `tool_gate`, `stop_gate`, and `surface_gate`.
   - **Surface vs. proxy separation (`surfaces.py`, `obligations.py`):** Unit tests and file reads are tracked as proxies and do not close claims about live web pages, services, apps, or boards.
   - **Stop-time evidence checks (`stop_evidence.py`, `result_checks.py`):** Deterministic rules enforcing figure grounding (`E1`), post-edit observation (`E2`), and cited path/commit existence (`E3`), plus `.hre/result.json` target checks.
3. **50-Case Verification Benchmark (`verification_benchmark_50.json`):**
   - Five balanced categories (10 cases each, 50 total): `belnap_contradiction`, `composed_causal_pareto`, `defeasible_withdrawal`, `dempster_shafer_ignorance`, and `deontic_norm_conflicts`.
   - Both the deterministic `hre_deterministic` arm and any evaluated OpenAI-compatible model endpoint are graded by the exact same `grade_answer()` function.

## Benchmark Snapshot (Wave 2 Receipt)

| Arm | Passed | Accuracy | Median Latency (ms) | Deontic Norm Conflicts | Notable Failure Modes |
|---|---:|---:|---:|---:|---|
| `hre_deterministic` | 50/50 | 100.0% | 0.41 | 10/10 | None (0 LLM calls) |
| Hosted LLM Arm A | 37/50 | 74.0% | 3,827 | 1/10 | `deontic_priority_error` (6), `norm_conflict_missed` (3), `withdrawal_failed` (2), `argumentation_error` (1), `contradiction_flattened` (1) |
| Hosted LLM Arm B | 38/50 | 76.0% | 11,961 | 1/10 | `deontic_priority_error` (6), `norm_conflict_missed` (3), `contradiction_flattened` (2), `ignorance_collapsed_to_point` (1) |

Category breakdown from the recorded Wave 2 receipt:

| Category | `hre_deterministic` | Hosted LLM Arm A | Hosted LLM Arm B |
|---|---:|---:|---:|
| `belnap_contradiction` | 10/10 (100%) | 10/10 (100%) | 10/10 (100%) |
| `composed_causal_pareto` | 10/10 (100%) | 9/10 (90%) | 8/10 (80%) |
| `defeasible_withdrawal` | 10/10 (100%) | 7/10 (70%) | 10/10 (100%) |
| `dempster_shafer_ignorance` | 10/10 (100%) | 10/10 (100%) | 9/10 (90%) |
| `deontic_norm_conflicts` | 10/10 (100%) | 1/10 (10%) | 1/10 (10%) |

Receipt metadata:

- **Recorded UTC Timestamp:** `2026-12-25T21:43:08.552126+00:00`
- **Benchmark Run Git HEAD:** `9c8d11d4961477afacc0729097a826ef499d00f2`
- **Catalog SHA-256:** `6a07c93b6072b4dfc3b07faa82c672981489e4ca660b8cb541125c0991b44908`
- **Results SHA-256:** `11222670ca5c49b67535b621ab53743e6babe71f43a01c4c566ee9edb57f3b65`

The `hre_deterministic` arm executes locally on CPU with 0 LLM calls. Hosted model comparison arms consume whatever API or subscription quota applies to the caller's endpoint.

## One-Command Install & Run

```bash
pip install git+https://github.com/cincinnatus-management/hre-verify.git
hre-verify families
```

See [ONE_COMMAND_BENCHMARK_GUIDE.md](ONE_COMMAND_BENCHMARK_GUIDE.md) to reproduce the 50-case verification benchmark in one command against either the deterministic engine alone or a local/hosted OpenAI-compatible endpoint.

## Quick Python SDK Example

```python
from hre import verify_claims

receipt = verify_claims(
    assertions=[
        {"claim": "shipment_arrived", "supports": True, "source": "supplier", "valid_from": 0},
        {"claim": "shipment_arrived", "supports": False, "source": "warehouse", "valid_from": 0},
    ],
    at=5,
    dempster_shafer={
        "frame": ["pass", "fail"],
        "sources": [{"pass": 0.4, "(pass,fail)": 0.6}],
        "hypotheses": ["pass"],
    },
)
print(receipt["verdict"], receipt["flags"], receipt["receipt_sha256"])
```

## License

Apache License 2.0 (`LICENSE`). Maintained by Cincinnatus Management LLC (`https://cincinnatusmanagement.com`, `info@cincinnatusmanagement.com`).
