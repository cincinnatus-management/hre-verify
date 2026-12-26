# `hre-verify`: Deterministic Verification & Anti-Theater Gate

`hre-verify` is a pure Python standard library verification engine, 50-case ground-truth benchmark, and runtime anti-theater gate for AI agent workflows. Every formal check executes deterministically with 0 LLM calls and emits a canonical SHA-256 receipt.

Published by Cincinnatus Management LLC (https://cincinnatusmanagement.com, info@cincinnatusmanagement.com) for engineers building deterministic verification into agent runtimes, with founding-engineer inquiries welcome via info@cincinnatusmanagement.com.

## Why Deterministic Verification

Language models frequently flatten conflicting sources into one confident answer, collapse explicit ignorance intervals into point estimates, drop strict JSON/enum contracts under pressure, ignore base rates, or report tasks complete after running only proxy checks such as unit tests or file reads. `hre-verify` separates language extraction from formal verification so contradictions, ignorance intervals, defeated defaults, and missing runtime observations stay explicit.

## Components

1. **Pure-Stdlib Formal Engine (`hre`):**
   - **23 registered reasoning families** (`hre.decision.FAMILIES`): Belnap FOUR (`truth`), Kleene K3 / Belnap connectives (`many_valued`), graded `fuzzy` logic with hedges, `bayes`, `bayesian_network`, `dempster_shafer` (with explicit independence gating), `possibility` (Pi/N), `defeasible`, `defeasible_arguments`, Dalal belief `revision`, Dung `argumentation`, `deontic` norms, `temporal` fluents, `abduction`, `causal` `do()` interventions and counterfactuals, `model_based` diagnosis, `qualitative` signs, `pareto` dominance, Bernoulli naive Bayes `inductive` learning, `case_based` retrieval, `analogical` mapping, `reinforcement`, and `exploration`.
   - **Condition-driven planner (`hre.decision.plan`):** Selects applicable operators from typed `intent` (`assess`, `choose`, `explain`, `revise`, `learn`, `explore`) and supplied `data` contracts.
   - **SDK, CLI, and MCP server (`hre.sdk`, `hre.mcp_server`):** Zero third-party runtime dependencies (`Python >= 3.11`), atomic JSON receipts, `hre-verify` CLI, and `hre-mcp` JSON-RPC 2.0 server (`stdio` and loopback Streamable HTTP).
2. **Anti-Theater Runtime Gate (`hre_harness` gate core):**
   - **Grounded claims (`claims.py`, `kernel.py`, `gates.py`):** Requires exact source-span citations (`ground()`) and enforces `tool_gate`, `stop_gate`, and `surface_gate`.
   - **Surface vs. proxy separation (`surfaces.py`, `obligations.py`):** Unit tests and file reads are tracked as proxies and do not close claims about live web pages, services, apps, or boards.
   - **Stop-time evidence checks (`stop_evidence.py`, `result_checks.py`):** Deterministic rules enforcing figure grounding (`E1`), post-edit observation (`E2`), and cited path/commit existence (`E3`), plus `.hre/result.json` target checks.
3. **50-Case Verification Benchmark (`verification_benchmark_50.json`):**
   - Five balanced categories (10 cases each, 50 total): `belnap_contradiction`, `composed_causal_pareto`, `defeasible_withdrawal`, `dempster_shafer_ignorance`, and `deontic_norm_conflicts`.
   - Both `hre_deterministic` and any evaluated OpenAI-compatible model endpoint are graded by the exact same `grade_answer()` function.

## Benchmark Snapshot (Strict Machine-Contract vs. Format-Adjusted Accuracy)

We publish both strict machine-verifiable contract accuracy and format-adjusted semantic accuracy from the exact same saved raw responses so engineers can distinguish strict JSON/enum breakage from formal reasoning failures:

| Arm | Strict Machine-Contract Accuracy | Format-Adjusted Semantic Accuracy | Genuine Formal Reasoning Errors | Format / Enum Drift Only | Median Latency | Speedup vs. HRE |
|---|---:|---:|---:|---:|---:|---:|
| `hre_deterministic` | 50/50 (100.0%) | 50/50 (100.0%) | 0 | 0 | 0.41 ms | 1x (baseline, 0 LLM calls) |
| Hosted LLM Arm A | 37/50 (74.0%) | 44/50 (88.0%) | 6 (`W02`, `W03`, `W06`, `N03`, `N07`, `C09`) | 7 (`N01`, `N02`, `N04`, `N05`, `N08`, `N09`, `N10`) | 3,827 ms | ~9,300x slower |
| Hosted LLM Arm B | 38/50 (76.0%) | 48/50 (96.0%) | 1 unambiguous (`D07`) + 1 modality-omitted (`N10`) | 10 (`N01`-`N05`, `N07`-`N09`, `C09`, `C10`) | 11,961 ms | ~29,000x slower |

**Honest scoring note:** Strict machine-contract grading enforces exact JSON keys and formal enum tokens (`OBLIGATED`, `FORBIDDEN`, `PERMITTED`, `UNREGULATED`, `CONFLICT`, and `conflicts` as a string list). Because prompts for `N01`-`N10` and `C09`-`C10` did not list every enum spelling verbatim, 7 misses on Hosted LLM Arm A and 10 misses on Hosted LLM Arm B came from synonym or schema drift (`OBLIGATORY` vs `OBLIGATED`, `NOT_PROHIBITED` vs `UNREGULATED`, or conflict objects instead of act-name strings). Even after forgiving every formatting miss, Arm A still made 6 genuine formal reasoning errors (withdrawn premises, Dung grounded extension including a defeated argument, inactive prohibitions misread as explicit permission, and a tied deontic conflict collapsed to `FORBIDDEN`), Arm B still collapsed explicit possibility ignorance (`D07`) and omitted modality (`N10`), and strict machine-contract breakage reached 24%-26% at 9,300x-29,000x higher latency.

Strict contract breakdown by category from the recorded Wave 2 receipt:

| Category | `hre_deterministic` | Hosted LLM Arm A (Strict) | Hosted LLM Arm B (Strict) |
|---|---:|---:|---:|
| `belnap_contradiction` | 10/10 (100%) | 10/10 (100%) | 10/10 (100%) |
| `composed_causal_pareto` | 10/10 (100%) | 9/10 (90%) | 8/10 (80%) |
| `defeasible_withdrawal` | 10/10 (100%) | 7/10 (70%) | 10/10 (100%) |
| `dempster_shafer_ignorance` | 10/10 (100%) | 10/10 (100%) | 9/10 (90%) |
| `deontic_norm_conflicts` | 10/10 (100%) | 1/10 (10% strict; mostly enum drift) | 1/10 (10% strict; mostly enum drift) |

Receipt metadata:

- **Recorded UTC Timestamp:** `2026-12-25T21:43:08.552126+00:00`
- **Benchmark Run Git HEAD:** `9c8d11d4961477afacc0729097a826ef499d00f2`
- **Catalog SHA-256:** `6a07c93b6072b4dfc3b07faa82c672981489e4ca660b8cb541125c0991b44908`
- **Results SHA-256:** `11222670ca5c49b67535b621ab53743e6babe71f43a01c4c566ee9edb57f3b65`
- **Test Scope:** 50 public release tests included in `hre-verify` (0 warnings); 821 scoped tests in the full internal HRE engine.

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
