# Starter Examples

Copy any JSON file below, replace the claim names, facts, rules, or observations with your own data, and run `hre-verify` directly.

## 1. Procurement Policy Conflict

```bash
hre-verify verify -i examples/procurement_approval.json
```

Detects the quote mismatch (`CONTRADICTION`) and tied approve-vs-block rule (`NORM_CONFLICT`), then prints a deterministic SHA-256 receipt.

## 2. Plant Interlock / Lockout Rule

```bash
hre-verify verify -i examples/plant_interlock_safety.json
```

Flags disagreeing pressure readings and lets the higher-priority lockout rule override the default start permission.

## 3. Agent Completion Gate (Proxy vs Live Target)

```bash
hre-verify gate -i examples/agent_completion_gate.json --strict
```

Exits `1` with `"verdict": "BLOCKED"` because a passing `pytest` run is a proxy check, not an observation of the live checkout page.

## Generate Fresh Templates Anywhere

```bash
hre-verify init --list
hre-verify init procurement -o my_rules.json
hre-verify schema verify
```
