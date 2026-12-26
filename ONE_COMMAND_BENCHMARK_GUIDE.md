# One-Command Verification Benchmark Guide

Reproduce the 50-case formal verification benchmark from `github.com/cincinnatus-management/hre-verify` on Python 3.11 or newer with no third-party runtime packages.

## 1. Install in One Command

```bash
pip install git+https://github.com/cincinnatus-management/hre-verify.git
```

For local editable development inside a cloned checkout:

```bash
pip install -e .
```

## 2. Run the Deterministic 50-Case Benchmark (0 LLM Calls)

Run the deterministic HRE engine across all 50 ground-truth cases (`belnap_contradiction`, `composed_causal_pareto`, `defeasible_withdrawal`, `dempster_shafer_ignorance`, and `deontic_norm_conflicts`):

```bash
python -I scripts/benchmark_hre_vs_llm.py --hre-only
```

If installed via `pip install`, run the packaged entrypoint:

```bash
hre-benchmark --hre-only
```

Observed Wave 2 baseline from the saved receipt:

- **`hre_deterministic`:** 50/50 strict contract (100.0%), 50/50 format-adjusted (100.0%), median latency 0.41 ms (total wall 0.06 s, 0 LLM calls).
- **Hosted LLM Arm A:** 37/50 strict machine-contract (74.0%), 44/50 format-adjusted semantic accuracy (88.0%; 6 genuine reasoning errors on `W02`, `W03`, `W06`, `N03`, `N07`, `C09` and 7 enum/schema drift misses), median latency 3,827 ms (~9,300x slower).
- **Hosted LLM Arm B:** 38/50 strict machine-contract (76.0%), 48/50 format-adjusted semantic accuracy (96.0%; 1 unambiguous reasoning error on `D07`, 1 modality-omitted miss on `N10`, and 10 enum/schema drift misses), median latency 11,961 ms (~29,000x slower).

## 3. Compare Against Any OpenAI-Compatible Endpoint

To evaluate one or more model endpoints alongside `hre_deterministic` using the exact same `grade_answer()` grader, pass `--router` and explicit `--models` names:

```bash
python -I scripts/benchmark_hre_vs_llm.py \
  --router http://127.0.0.1:8000/v1 \
  --models <model-id-1> <model-id-2>
```

Each model runs model-major across all 50 cases with `temperature: 0.0` and strict JSON output rules.

## 4. Expected Output Artifacts

Each benchmark run writes three artifacts under `--out-dir` (default `./benchmark-out/`):

- `hre-vs-llm-50case-receipt.json`: Complete raw prompts, model outputs, parsed answers, mismatch diagnostics, failure tags, per-case latencies, catalog SHA-256, and canonical `results_sha256`.
- `HRE_VS_LLM_BENCHMARK_REPORT.md`: Category breakdown table and failure-tag tallies.
- `hre-vs-llm-benchmark.html`: Self-contained HTML summary report.

Recorded Wave 2 receipt reference:

- **Catalog SHA-256:** `6a07c93b6072b4dfc3b07faa82c672981489e4ca660b8cb541125c0991b44908`
- **Results SHA-256:** `11222670ca5c49b67535b621ab53743e6babe71f43a01c4c566ee9edb57f3b65`
- **Recorded UTC Timestamp:** `2026-12-25T21:43:08.552126+00:00`
- **Benchmark Run Git HEAD:** `9c8d11d4961477afacc0729097a826ef499d00f2`

## 5. Run the Anti-Theater Gate & SDK Self-Tests

```bash
pytest -q
```

That runs all 50 public release tests (0 warnings). You can also run the unittest suite directly:

```bash
python -m unittest tests/test_hre_sdk_and_mcp.py tests/test_verification_benchmark_suite.py
```

Verify the standalone CLI and MCP server directly:

```bash
hre-verify families
hre-mcp --http 47950
```

## Compute & Cost Transparency Note

The `hre_deterministic` arm runs strictly on local CPU using the Python standard library with 0 external API calls. Model comparison arms consume whatever local hardware power or caller-configured API/subscription quota applies to the target `--router` endpoint; compute and model usage are never costless.

## Support

Questions or benchmark reproduction receipts can be sent to `info@cincinnatusmanagement.com` or opened on `https://github.com/cincinnatus-management/hre-verify`.
