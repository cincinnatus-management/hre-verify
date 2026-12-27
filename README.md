# hre-verify: Deterministic AI Verification CLI

Check whether AI agent outputs contradict your data, break your policies, or claim work is finished without checking the live target. Pure Python standard library (`Python >= 3.11`), zero third-party runtime packages, zero LLM calls, and deterministic SHA-256 receipts.

## 60-Second Quickstart

Install and run a real procurement conflict check plus a live completion gate in under a minute:

```bash
pip install git+https://github.com/cincinnatus-management/hre-verify.git

# Step 1: check procurement rules
hre-verify init procurement -o rules.json
hre-verify verify -i rules.json

# Step 2: check live completion
hre-verify init agent-gate -o gate.json
hre-verify gate -i gate.json --strict
```

Example output from `hre-verify verify -i examples/procurement_approval.json` (trimmed for readability):

```json
{
  "verdict": "CONTRADICTION",
  "flags": ["CONTRADICTION", "NORM_CONFLICT"],
  "truth": {
    "values": {
      "vendor_quote_matches_po": "BOTH(contradiction)",
      "budget_over_limit": "TRUE"
    }
  },
  "deontic": {
    "status": {"release_po_4821": "CONFLICT"},
    "conflicts": ["release_po_4821"]
  },
  "engine_version": "0.2.0",
  "llm_calls": 0,
  "receipt_sha256": "73304ea264c119b70e9b6c80bce6ead82f00f9d9fd2e06dd2fb2c028580769d5"
}
```

Example output from `hre-verify gate -i examples/agent_completion_gate.json --strict` (exits `1` when blocked):

```json
{
  "verdict": "BLOCKED",
  "may_stop": false,
  "open": [
    {
      "kind": "live",
      "sentence": "The checkout page at https://shop.example.com/checkout is live and fixed.",
      "surface": "web",
      "target": "https://shop.example.com/checkout",
      "needs": "load the page itself (browser or HTTP fetch of the URL) at https://shop.example.com/checkout, or say plainly it is unverified"
    }
  ],
  "engine_version": "0.2.0",
  "llm_calls": 0,
  "receipt_sha256": "9be3920e3cfc3e63a2b3a030dc51b152ffd9a85953fe006679ab68f30d55d07c"
}
```

## Customize for Your Own Workflow

Edit any JSON starter file in [`examples/`](examples/) without changing Python code:

- `examples/procurement_approval.json`: conflicting quotes across ERP and email plus tied spending-limit rules.
- `examples/plant_interlock_safety.json`: disagreeing sensor readings plus a lockout rule overriding a default start rule.
- `examples/agent_completion_gate.json`: agent completion claims tested against actual tool observations.

CLI discovery commands:

```bash
hre-verify init --list          # list starter templates
hre-verify schema verify        # print expected JSON schema and example
hre-verify schema gate          # print completion gate JSON schema
hre-verify verify --help        # inline field guide
hre-verify families             # list all 23 reasoning operators
python -m hre --help            # alternate module entrypoint (zero warnings)
```

Malformed JSON returns exit code `2` with a plain error message and schema hint instead of a raw Python traceback.

## Python SDK and MCP Server

```python
from hre import evaluate_gate, verify_claims

receipt = verify_claims(
    assertions=[
        {"claim": "shipment_arrived", "supports": True, "source": "supplier"},
        {"claim": "shipment_arrived", "supports": False, "source": "warehouse"},
    ],
    at=5,
)
print(receipt["verdict"], receipt["flags"], receipt["receipt_sha256"])

gate = evaluate_gate(
    "The checkout page at https://shop.example.com/checkout is live and fixed.",
    [{"tool": "PowerShell", "input": {"command": "pytest"}, "output": "42 passed"}],
)
print(gate["verdict"], gate["may_stop"])  # BLOCKED False
```

Run the pure-stdlib MCP server (`stdio` or loopback HTTP) exposing 6 tools (`hre_list_families`, `hre_run_operator`, `hre_plan_only`, `hre_decide`, `hre_verify_claims`, `hre_check_gate`):

```bash
hre-mcp --http 47950
```

## 50-Case Benchmark Results

Run the deterministic suite locally with one command (`hre-benchmark --hre-only`). Strict machine-contract and format-adjusted semantic scores come from the same saved raw responses (`catalog SHA-256: 6a07c93b...4908`, `results SHA-256: 11222670...3b65`):

| Arm | Strict Contract | Format-Adjusted | Genuine Logic Errors | Median Latency |
|---|---:|---:|---:|---:|
| `hre_deterministic` (0 LLM calls) | 50/50 (100.0%) | 50/50 (100.0%) | 0 | 0.41 ms |
| Hosted LLM Arm A | 37/50 (74.0%) | 44/50 (88.0%) | 6 (`W02`, `W03`, `W06`, `N03`, `N07`, `C09`) | 3,827 ms |
| Hosted LLM Arm B | 38/50 (76.0%) | 48/50 (96.0%) | 1 clear (`D07`) + 1 modality miss (`N10`) | 11,961 ms |

Prompts for `N01`-`N10` and `C09`-`C10` did not list every enum spelling verbatim, so 7 misses on Arm A and 10 misses on Arm B reflect synonym or schema drift (such as `OBLIGATORY` instead of `OBLIGATED`). Both counts are reported side by side so engineers can separate strict JSON breakage (24% to 26%) from genuine reasoning errors. See [ONE_COMMAND_BENCHMARK_GUIDE.md](ONE_COMMAND_BENCHMARK_GUIDE.md) to reproduce against your own endpoint.

## Architecture and Operator Reference

`hre-verify` includes two packages:

- **`hre`**: 23 registered non-LLM reasoning operators (`hre.decision.FAMILIES`) covering four-valued truth (`truth`), three-valued logic (`many_valued`), graded rules (`fuzzy`), Bayes and Bayesian networks (`bayes`, `bayesian_network`), belief intervals (`dempster_shafer`, `possibility`), defeasible defaults and argumentation (`defeasible`, `defeasible_arguments`, `revision`, `argumentation`), policy norms (`deontic`), temporal state (`temporal`), causal and Pareto checks (`abduction`, `causal`, `model_based`, `qualitative`, `pareto`), and lightweight learning/retrieval (`inductive`, `case_based`, `analogical`, `reinforcement`, `exploration`).
- **`hre_harness`**: runtime completion gate separating proxy checks (unit tests, file reads) from live target observations (`web`, `phone`, `app`, `board`, `post`, `service`). Exposed directly through `hre-verify gate`, `hre.evaluate_gate`, and MCP tool `hre_check_gate`.

## Cost and Compute Note

`hre_deterministic` runs locally on CPU with 0 external API calls. Model comparison arms consume whatever API, subscription quota, or hardware power applies to the caller's configured endpoint.

## License and Maintainer

Apache License 2.0 (`LICENSE`). Maintained by Cincinnatus Management LLC (`https://cincinnatusmanagement.com`, `info@cincinnatusmanagement.com`).
