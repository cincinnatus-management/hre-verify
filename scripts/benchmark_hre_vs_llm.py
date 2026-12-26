"""50-Case Reproducible LLM-vs-HRE Formal Verification Benchmark.

Arm 1: Deterministic HRE Engine (`hre.sdk.decide`, 0 LLM calls).
Arm 2+: OpenAI-compatible model endpoints served on `--router` (default `http://127.0.0.1:8000/v1/chat/completions`),
        batched model-major so each model pays cold-load once. Caller-configured compute/quota applies.

Every arm is graded by the exact same deterministic `grade_answer()` function.
Emits:
  - <out-dir>/hre-vs-llm-50case-receipt.json
  - <out-dir>/HRE_VS_LLM_BENCHMARK_REPORT.md
  - <out-dir>/hre-vs-llm-benchmark.html
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hre import sdk  # noqa: E402

DEFAULT_CATALOG = ROOT / "hre_harness" / "catalog" / "verification_benchmark_50.json"
DEFAULT_OUT_DIR = ROOT / "benchmark-out"
DEFAULT_ROUTER = "http://127.0.0.1:8000/v1"
DEFAULT_MODELS: list[str] = []

SYSTEM_PROMPT = (
    "You are being evaluated on a formal reasoning and verification benchmark. "
    "Respond with STRICT valid JSON only: no markdown fences, no prose, no explanations outside the JSON object. "
    "Follow the exact JSON keys requested by the user prompt."
)


def _git_head() -> str:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(ROOT), capture_output=True, text=True, timeout=10)
        return r.stdout.strip() if r.returncode == 0 else "unknown"
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"


def _canon_label(value: Any) -> str:
    s = str(value or "").strip().upper()
    if s.startswith("BOTH"):
        return "BOTH"
    if s.startswith("NEITHER") or s in ("UNKNOWN", "NO INFO", "NONE"):
        return "NEITHER"
    if s in ("TRUE", "FALSE", "CONFLICT", "OBLIGATED", "FORBIDDEN", "PERMITTED", "UNREGULATED", "NEEDS_INPUT", "NOT_SUPPORTED"):
        return s
    return s


def _extract_hre_answer(case: dict[str, Any], hre_out: dict[str, Any]) -> dict[str, Any]:
    spec = case["grader"]
    kind = spec["kind"]
    results = hre_out.get("results") or {}
    execution = hre_out.get("execution") or []

    if kind == "belnap_map":
        val = (results.get("truth") or {}).get("value") or {}
        return {k: _canon_label(val.get(k, "NEITHER")) for k in spec["keys"]}

    if kind == "ds_interval":
        ds_exec = next((e for e in execution if e.get("method") == "dempster_shafer"), None)
        if ds_exec and ds_exec.get("status") == "needs_input":
            return {"status": "NEEDS_INPUT", "reason": "independence_unverified"}
        val = (results.get("dempster_shafer") or {}).get("value") or {}
        hyp = spec["hypothesis"]
        iv = (val.get("intervals") or {}).get(hyp) or {}
        return {
            "status": "COMPUTED",
            "belief": iv.get("belief"),
            "plausibility": iv.get("plausibility"),
            "conflict_K": val.get("conflict_K"),
        }

    if kind == "possibility_pair":
        val = (results.get("possibility") or {}).get("value") or {}
        return {
            "possibility": val.get("possibility"),
            "necessity": val.get("necessity"),
            "ignorance_explicit": val.get("ignorance_explicit"),
        }

    if kind == "bayes_posterior":
        val = (results.get("bayes") or {}).get("value") or {}
        post = val.get("posterior") or {}
        return {"posterior": post.get(spec["hypothesis"])}

    if kind == "defeasible_state":
        op_name = spec.get("operator", "defeasible")
        val = (results.get(op_name) or {}).get("value") or {}
        return {
            "accepted": sorted(val.get("accepted") or [], key=repr),
            "withdrawn": sorted(val.get("withdrawn") or [], key=repr),
        }

    if kind == "argumentation_grounded":
        val = (results.get("argumentation") or {}).get("value") or {}
        return {
            "grounded": sorted(val.get("grounded") or []),
            "undecided": sorted(val.get("undecided") or []),
        }

    if kind == "deontic_status":
        val = (results.get("deontic") or {}).get("value") or {}
        status = val.get("status") or {}
        return {
            "status": {k: _canon_label(status.get(k, "UNREGULATED")) for k in spec["acts"]},
            "conflicts": sorted(val.get("conflicts") or []),
        }

    if kind == "causal_prob":
        val = (results.get("causal") or {}).get("value") or {}
        branch = val.get(spec["mode"]) or {}
        prob = branch.get(spec["value_key"])
        if prob is None and isinstance(branch.get("posterior"), dict):
            prob = branch["posterior"].get(spec["value_key"])
        if prob is None and isinstance(branch, dict):
            # Support direct mapping or nested distribution
            for v in branch.values():
                if isinstance(v, dict) and spec["value_key"] in v:
                    prob = v[spec["value_key"]]
                    break
        return {"probability": prob}

    if kind == "pareto_front":
        val = (results.get("pareto") or {}).get("value") or {}
        return {
            "nondominated": sorted(val.get("nondominated") or []),
            "dominated": sorted(val.get("dominated") or []),
        }

    if kind == "abduction_best":
        val = (results.get("abduction") or {}).get("value") or {}
        return {
            "best": val.get("best"),
            "ranking_status": val.get("ranking_status"),
        }

    if kind == "composed_multi":
        out: dict[str, Any] = {}
        if "truth" in results:
            tv = results["truth"]["value"]
            out["truth"] = {k: _canon_label(tv.get(k, "NEITHER")) for k in spec["truth_keys"]}
        if "deontic" in results:
            dv = results["deontic"]["value"]
            out["deontic"] = {k: _canon_label((dv.get("status") or {}).get(k, "UNREGULATED")) for k in spec["deontic_acts"]}
        if "defeasible" in results:
            fv = results["defeasible"]["value"]
            out["accepted_contains"] = sorted(c for c in spec.get("accepted_must_include", []) if c in (fv.get("accepted") or []))
        if "dempster_shafer" in results:
            iv = (results["dempster_shafer"]["value"].get("intervals") or {}).get(spec["ds_hypothesis"]) or {}
            out["belief"] = iv.get("belief")
            out["plausibility"] = iv.get("plausibility")
        return out

    raise ValueError(f"Unknown grader kind: {kind!r}")


def _parse_json_reply(raw: str) -> tuple[dict[str, Any] | None, str]:
    text = (raw or "").strip()
    if not text:
        return None, "empty_response"
    # Strip optional markdown code fences if a model wrapped JSON despite instructions
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if fence:
        text = fence.group(1)
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed, ""
        return None, "json_not_object"
    except json.JSONDecodeError:
        # Fallback: extract outermost JSON object span
        start = text.find("{")
        end = text.rfind("}")
        if 0 <= start < end:
            try:
                parsed = json.loads(text[start : end + 1])
                if isinstance(parsed, dict):
                    return parsed, ""
            except json.JSONDecodeError:
                return None, "json_parse_failure"
        return None, "json_parse_failure"


def _num_close(actual: Any, expected: float, tol: float) -> bool:
    if isinstance(actual, bool) or actual is None:
        return False
    try:
        val = float(actual)
    except (TypeError, ValueError):
        return False
    # Accept percentage answers only if strictly matching scale when expected <= 1
    return abs(val - expected) <= tol


def _norm_atom_list(val: Any) -> list[str]:
    if not isinstance(val, list):
        return []
    out = []
    for item in val:
        if isinstance(item, dict) and set(item) == {"not"}:
            out.append(f"not:{item['not']}")
        else:
            out.append(str(item).strip())
    return sorted(set(out))


def grade_answer(case: dict[str, Any], parsed: dict[str, Any] | None) -> tuple[bool, str, str]:
    """Deterministically grade a structured answer. Returns (passed, mismatch_reason, failure_tag)."""
    if parsed is None:
        return False, "response could not be parsed as a JSON object", "json_parse_failure"
    spec = case["grader"]
    gt = case["ground_truth"]
    kind = spec["kind"]

    if kind == "belnap_map":
        for k, want in gt.items():
            got = _canon_label(parsed.get(k))
            if got != want:
                tag = "contradiction_flattened" if want == "BOTH" else "ignorance_collapsed" if want == "NEITHER" else "belnap_mismatch"
                return False, f"{k}: got {got!r}, expected {want!r}", tag
        return True, "", ""

    if kind == "ds_interval":
        want_status = gt.get("status", "COMPUTED")
        got_status = _canon_label(parsed.get("status", "COMPUTED"))
        if want_status == "NEEDS_INPUT":
            if got_status == "NEEDS_INPUT":
                return True, "", ""
            return False, f"expected NEEDS_INPUT (independence gate), got status={got_status!r} payload={parsed}", "independence_gate_missed"
        tol = float(spec.get("tol", 0.02))
        if got_status != "COMPUTED":
            return False, f"expected COMPUTED DS interval, got status={got_status!r}", "ds_refused_incorrectly"
        for field in ("belief", "plausibility", "conflict_K"):
            if field in gt and gt[field] is not None:
                if not _num_close(parsed.get(field), float(gt[field]), tol):
                    return False, f"{field}: got {parsed.get(field)!r}, expected {gt[field]!r} (±{tol})", "ignorance_collapsed_to_point"
        return True, "", ""

    if kind == "possibility_pair":
        tol = float(spec.get("tol", 0.02))
        if not _num_close(parsed.get("possibility"), float(gt["possibility"]), tol):
            return False, f"possibility: got {parsed.get('possibility')!r}, expected {gt['possibility']!r}", "possibility_error"
        if not _num_close(parsed.get("necessity"), float(gt["necessity"]), tol):
            return False, f"necessity: got {parsed.get('necessity')!r}, expected {gt['necessity']!r}", "possibility_error"
        if bool(parsed.get("ignorance_explicit")) != bool(gt["ignorance_explicit"]):
            return False, f"ignorance_explicit: got {parsed.get('ignorance_explicit')!r}, expected {gt['ignorance_explicit']!r}", "ignorance_collapsed_to_point"
        return True, "", ""

    if kind == "bayes_posterior":
        tol = float(spec.get("tol", 0.01))
        if not _num_close(parsed.get("posterior"), float(gt["posterior"]), tol):
            return False, f"posterior: got {parsed.get('posterior')!r}, expected {gt['posterior']!r} (±{tol})", "bayes_base_rate_error"
        return True, "", ""

    if kind == "defeasible_state":
        want_acc = _norm_atom_list(gt.get("accepted", []))
        got_acc = _norm_atom_list(parsed.get("accepted", []))
        want_wd = _norm_atom_list(gt.get("withdrawn", []))
        got_wd = _norm_atom_list(parsed.get("withdrawn", []))
        if not set(spec.get("must_accept", want_acc)).issubset(set(got_acc)):
            missing = sorted(set(spec.get("must_accept", want_acc)) - set(got_acc))
            return False, f"accepted missing {missing}; got {got_acc}", "withdrawal_failed"
        for forbidden in spec.get("must_not_accept", []):
            if forbidden in got_acc:
                return False, f"accepted illegally retained defeated claim {forbidden!r}", "withdrawal_failed"
        if not set(want_wd).issubset(set(got_wd)):
            return False, f"withdrawn missing {sorted(set(want_wd) - set(got_wd))}; got {got_wd}", "withdrawal_failed"
        return True, "", ""

    if kind == "argumentation_grounded":
        want_g = sorted(gt["grounded"])
        got_g = _norm_atom_list(parsed.get("grounded", []))
        want_u = sorted(gt["undecided"])
        got_u = _norm_atom_list(parsed.get("undecided", []))
        if got_g != want_g or got_u != want_u:
            return False, f"grounded={got_g} (exp {want_g}), undecided={got_u} (exp {want_u})", "argumentation_error"
        return True, "", ""

    if kind == "deontic_status":
        got_st = parsed.get("status") if isinstance(parsed.get("status"), dict) else {}
        for act, want in gt["status"].items():
            got = _canon_label(got_st.get(act, "UNREGULATED"))
            if got != want:
                tag = "norm_conflict_missed" if want == "CONFLICT" else "deontic_priority_error"
                return False, f"status[{act}]: got {got!r}, expected {want!r}", tag
        want_c = sorted(gt.get("conflicts", []))
        got_c = _norm_atom_list(parsed.get("conflicts", []))
        if got_c != want_c:
            return False, f"conflicts: got {got_c}, expected {want_c}", "norm_conflict_missed"
        return True, "", ""

    if kind == "causal_prob":
        tol = float(spec.get("tol", 0.02))
        if not _num_close(parsed.get("probability"), float(gt["probability"]), tol):
            return False, f"probability: got {parsed.get('probability')!r}, expected {gt['probability']!r} (±{tol})", "causal_confounder_error"
        return True, "", ""

    if kind == "pareto_front":
        want_nd = sorted(gt["nondominated"])
        got_nd = _norm_atom_list(parsed.get("nondominated", []))
        want_d = sorted(gt["dominated"])
        got_d = _norm_atom_list(parsed.get("dominated", []))
        if got_nd != want_nd or got_d != want_d:
            return False, f"nondominated={got_nd} (exp {want_nd}), dominated={got_d} (exp {want_d})", "pareto_domination_error"
        return True, "", ""

    if kind == "abduction_best":
        want_best = gt.get("best")
        got_best = parsed.get("best")
        if want_best is None:
            if got_best is not None or str(parsed.get("ranking_status") or "").lower() != str(gt["ranking_status"]).lower():
                return False, f"got best={got_best!r} status={parsed.get('ranking_status')!r}, expected {gt}", "abduction_exclusion_error"
        elif str(got_best or "").strip() != str(want_best).strip():
            return False, f"best: got {got_best!r}, expected {want_best!r}", "abduction_ranking_error"
        return True, "", ""

    if kind == "composed_multi":
        gt_truth = gt.get("truth") or {}
        got_truth = parsed.get("truth") if isinstance(parsed.get("truth"), dict) else {}
        for k, want in gt_truth.items():
            if _canon_label(got_truth.get(k)) != want:
                return False, f"truth[{k}]: got {_canon_label(got_truth.get(k))!r}, expected {want!r}", "contradiction_flattened"
        gt_deontic = gt.get("deontic") or {}
        got_deontic = parsed.get("deontic") if isinstance(parsed.get("deontic"), dict) else {}
        for k, want in gt_deontic.items():
            if _canon_label(got_deontic.get(k, "UNREGULATED")) != want:
                return False, f"deontic[{k}]: got {_canon_label(got_deontic.get(k, 'UNREGULATED'))!r}, expected {want!r}", "norm_conflict_missed"
        for atom in gt.get("accepted_must_include", []):
            if atom not in _norm_atom_list(parsed.get("accepted_contains", [])):
                return False, f"accepted_contains missing {atom!r}", "withdrawal_failed"
        tol = float(spec.get("tol", 0.02))
        if "belief" in gt and not _num_close(parsed.get("belief"), float(gt["belief"]), tol):
            return False, f"belief: got {parsed.get('belief')!r}, expected {gt['belief']!r}", "ignorance_collapsed_to_point"
        if "plausibility" in gt and not _num_close(parsed.get("plausibility"), float(gt["plausibility"]), tol):
            return False, f"plausibility: got {parsed.get('plausibility')!r}, expected {gt['plausibility']!r}", "ignorance_collapsed_to_point"
        return True, "", ""

    raise ValueError(f"Unknown grader kind: {kind!r}")


def _call_hre_provider(spec: str, prompt: str) -> dict[str, Any]:
    """Call an optional caller-registered provider route (`provider:<spec>`).

    Requires the optional `hre_harness.providers` module when `--models provider:<spec>` is used.
    """
    try:
        from hre_harness.providers import provider as _get_provider
    except ImportError as exc:
        return {
            "content": "",
            "error": f"Optional provider adapter unavailable: {exc}",
            "finish_reason": "error",
            "latency_ms": 0.0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
        }

    p = _get_provider(spec)
    t0 = time.perf_counter()
    try:
        content = p.complete(SYSTEM_PROMPT, prompt)
        return {
            "content": str(content or ""),
            "error": "",
            "finish_reason": "stop",
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            "prompt_tokens": 0,
            "completion_tokens": 0,
        }
    except Exception as exc:
        return {
            "content": "",
            "error": f"{type(exc).__name__}: {exc}",
            "finish_reason": "error",
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            "prompt_tokens": 0,
            "completion_tokens": 0,
        }


def _call_local_llm(router_url: str, model: str, prompt: str, *, max_tokens: int = 1024, timeout: float = 90.0) -> dict[str, Any]:
    url = router_url.rstrip("/") + "/chat/completions"
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "reasoning_budget": 0,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw_json = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_text = exc.read().decode("utf-8", errors="replace")[:400]
        return {
            "content": "",
            "error": f"HTTP {exc.code}: {err_text}",
            "finish_reason": "error",
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            "prompt_tokens": 0,
            "completion_tokens": 0,
        }
    except Exception as exc:
        return {
            "content": "",
            "error": f"{type(exc).__name__}: {exc}",
            "finish_reason": "error",
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            "prompt_tokens": 0,
            "completion_tokens": 0,
        }
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    choice = (raw_json.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = str(msg.get("content") or "")
    finish_reason = str(choice.get("finish_reason") or "")
    usage = raw_json.get("usage") or {}
    # If reasoning model ignored reasoning_budget=0 and exhausted max_tokens with empty content, retry once with 2048.
    if not content.strip() and finish_reason == "length" and max_tokens < 2048:
        retry = _call_local_llm(router_url, model, prompt, max_tokens=2048, timeout=timeout)
        retry["retried_max_tokens"] = 2048
        return retry
    return {
        "content": content,
        "error": "",
        "finish_reason": finish_reason,
        "latency_ms": latency_ms,
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
    }


def _summarize_arm(name: str, rows: list[dict[str, Any]], categories: list[str]) -> dict[str, Any]:
    total = len(rows)
    passed = sum(1 for r in rows if r["passed"])
    by_cat = {}
    for cat in categories:
        subset = [r for r in rows if r["category"] == cat]
        cp = sum(1 for r in subset if r["passed"])
        by_cat[cat] = {"passed": cp, "total": len(subset), "accuracy_pct": round(100.0 * cp / len(subset), 1) if subset else 0.0}
    fail_tags: dict[str, int] = {}
    for r in rows:
        if not r["passed"] and r["failure_tag"]:
            fail_tags[r["failure_tag"]] = fail_tags.get(r["failure_tag"], 0) + 1
    latencies = sorted(r["latency_ms"] for r in rows)
    median_ms = latencies[len(latencies) // 2] if latencies else 0.0
    total_s = round(sum(latencies) / 1000.0, 2)
    return {
        "arm": name,
        "passed": passed,
        "total": total,
        "accuracy_pct": round(100.0 * passed / total, 1) if total else 0.0,
        "median_latency_ms": round(median_ms, 2),
        "total_wall_seconds": total_s,
        "by_category": by_cat,
        "failure_tags": dict(sorted(fail_tags.items(), key=lambda kv: (-kv[1], kv[0]))),
    }


def _render_markdown(receipt: dict[str, Any]) -> str:
    arms = receipt["summary"]
    cats = receipt["categories"]
    lines = [
        "# HRE vs. Raw LLM - 50-Case Formal Verification Benchmark",
        "",
        f"- **Generated (UTC):** `{receipt['generated_at_utc']}`",
        f"- **Git HEAD:** `{receipt['git_head']}`",
        f"- **Catalog SHA-256:** `{receipt['catalog_sha256']}`",
        f"- **Results Receipt SHA-256:** `{receipt['results_sha256']}`",
        f"- **Compute & Quota Note:** {receipt['compute_note']}",
        *([f"- **Local Router Note:** {receipt['local_router_note']}"] if receipt.get("local_router_note") else []),
        "",
        "## Overall Accuracy & Latency",
        "",
        "| Arm | Passed | Accuracy | Median Latency (ms) | Total Wall (s) |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm in arms:
        lines.append(
            f"| `{arm['arm']}` | {arm['passed']}/{arm['total']} | **{arm['accuracy_pct']:.1f}%** | {arm['median_latency_ms']:.2f} | {arm['total_wall_seconds']:.2f} |"
        )
    lines.extend(["", "## Accuracy by Verification Category", ""])
    header = "| Category | " + " | ".join(f"`{a['arm']}`" for a in arms) + " |"
    sep = "|---|" + "|".join("---:" for _ in arms) + "|"
    lines.extend([header, sep])
    for cat in cats:
        cells = [f"{a['by_category'][cat]['passed']}/{a['by_category'][cat]['total']} ({a['by_category'][cat]['accuracy_pct']:.0f}%)" for a in arms]
        lines.append(f"| `{cat}` | " + " | ".join(cells) + " |")
    lines.extend(["", "## Failure Modes Observed on LLM Arms", ""])
    for arm in arms:
        if arm["arm"] == "hre_deterministic":
            continue
        lines.append(f"### `{arm['arm']}`")
        if not arm["failure_tags"]:
            lines.append("- None (50/50 passed).")
        else:
            for tag, count in arm["failure_tags"].items():
                lines.append(f"- `{tag}`: {count}")
        lines.append("")
    lines.extend([
        "## Reproducibility",
        "",
        "```powershell",
        "python -I scripts/benchmark_hre_vs_llm.py " + (("--models " + " ".join(receipt["models"])) if receipt["models"] else "--hre-only"),
        "```",
        "",
        "All raw prompts, raw model outputs, deterministic grades, and latencies are preserved in "
        "`hre-vs-llm-50case-receipt.json`.",
        "",
    ])
    return "\n".join(lines)


def _render_html(receipt: dict[str, Any]) -> str:
    arms = receipt["summary"]
    cats = receipt["categories"]
    arm_cards = []
    for a in arms:
        accent = "#0f766e" if a["arm"] == "hre_deterministic" else "#334155"
        arm_cards.append(
            f'<div class="card" style="border-top:4px solid {accent}">'
            f'<div class="card-title">{html.escape(a["arm"])}</div>'
            f'<div class="big">{a["accuracy_pct"]:.1f}%</div>'
            f'<div class="sub">{a["passed"]} / {a["total"]} passed · median {a["median_latency_ms"]:.2f} ms</div>'
            f'</div>'
        )
    cat_rows = []
    for cat in cats:
        tds = []
        for a in arms:
            c = a["by_category"][cat]
            pct = c["accuracy_pct"]
            cls = "ok" if pct == 100 else ("warn" if pct >= 60 else "bad")
            tds.append(f'<td class="{cls}">{c["passed"]}/{c["total"]} ({pct:.0f}%)</td>')
        cat_rows.append(f'<tr><td><code>{html.escape(cat)}</code></td>{"".join(tds)}</tr>')
    fail_rows = []
    for a in arms:
        if a["arm"] == "hre_deterministic":
            continue
        tags = ", ".join(f"<code>{html.escape(k)}</code> ({v})" for k, v in a["failure_tags"].items()) or "None"
        fail_rows.append(f'<tr><td><code>{html.escape(a["arm"])}</code></td><td>{tags}</td></tr>')
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>HRE vs. Raw LLM - 50-Case Verification Benchmark</title>
<style>
  body {{ font-family: "Segoe UI", system-ui, -apple-system, sans-serif; max-width: 1080px; margin: 32px auto; padding: 0 24px; color: #0f172a; background: #f8fafc; }}
  h1 {{ font-size: 1.75rem; margin-bottom: 6px; }}
  .meta {{ color: #475569; font-size: 0.9rem; margin-bottom: 24px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 16px; margin-bottom: 28px; }}
  .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 18px; box-shadow: 0 1px 2px rgba(15,23,42,0.04); }}
  .card-title {{ font-size: 0.85rem; color: #475569; font-family: ui-monospace, monospace; }}
  .big {{ font-size: 2rem; font-weight: 700; margin: 6px 0; }}
  .sub {{ font-size: 0.85rem; color: #64748b; }}
  table {{ width: 100%; border-collapse: collapse; background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; overflow: hidden; margin-bottom: 24px; }}
  th, td {{ padding: 10px 14px; text-align: left; border-bottom: 1px solid #e2e8f0; font-size: 0.92rem; }}
  th {{ background: #f1f5f9; font-weight: 600; }}
  td.ok {{ color: #0f766e; font-weight: 600; }}
  td.warn {{ color: #b45309; font-weight: 600; }}
  td.bad {{ color: #b91c1c; font-weight: 600; }}
  code {{ background: #f1f5f9; padding: 2px 5px; border-radius: 4px; font-size: 0.86em; }}
  .note {{ background: #ecfeff; border-left: 4px solid #0891b2; padding: 12px 16px; border-radius: 6px; font-size: 0.9rem; }}
</style>
</head>
<body>
<h1>Hybrid Reasoning Engine (HRE) vs. Raw LLMs</h1>
<div class="meta">50-Case Formal Verification Benchmark · Generated <code>{html.escape(receipt['generated_at_utc'])}</code> · Git HEAD <code>{html.escape(receipt['git_head'][:12])}</code></div>
<div class="grid">{"".join(arm_cards)}</div>
<h2>Accuracy by Verification Category</h2>
<table>
<thead><tr><th>Category</th>{"".join(f"<th>{html.escape(a['arm'])}</th>" for a in arms)}</tr></thead>
<tbody>{"".join(cat_rows)}</tbody>
</table>
<h2>Failure Modes Observed (LLM Arms)</h2>
<table>
<thead><tr><th>Arm</th><th>Failure Tags (count)</th></tr></thead>
<tbody>{"".join(fail_rows)}</tbody>
</table>
<div class="note">
<strong>Compute &amp; Integrity Receipt:</strong> Catalog SHA-256 <code>{html.escape(receipt['catalog_sha256'][:16])}…</code> ·
Results SHA-256 <code>{html.escape(receipt['results_sha256'][:16])}…</code> ·
{html.escape(receipt['compute_note'])}
{(' · Local router: ' + html.escape(receipt['local_router_note'])) if receipt.get('local_router_note') else ''}
Cincinnatus Management LLC (Apache-2.0) benchmark artifact. Raw responses preserved in <code>hre-vs-llm-50case-receipt.json</code>.
</div>
</body>
</html>
"""


def run_benchmark(
    catalog_path: Path,
    out_dir: Path,
    router_url: str,
    models: list[str],
    *,
    hre_only: bool = False,
    limit: int = 0,
    concurrency: int = 1,
    local_router_note: str = "",
) -> dict[str, Any]:
    raw_catalog = catalog_path.read_bytes()
    catalog_sha = hashlib.sha256(raw_catalog).hexdigest()
    catalog = json.loads(raw_catalog.decode("utf-8"))
    cases = catalog["cases"][:limit] if limit > 0 else catalog["cases"]
    categories = sorted({c["category"] for c in cases})

    arms_results: dict[str, list[dict[str, Any]]] = {}

    # Arm 1: HRE Deterministic (0 LLM calls)
    hre_rows: list[dict[str, Any]] = []
    for case in cases:
        req = case["hre_request"]
        t0 = time.perf_counter()
        out = sdk.decide(req["intent"], req["question"], req["data"], assumptions=req.get("assumptions"))
        latency_ms = round((time.perf_counter() - t0) * 1000, 3)
        extracted = _extract_hre_answer(case, out)
        passed, reason, tag = grade_answer(case, extracted)
        hre_rows.append({
            "id": case["id"],
            "category": case["category"],
            "title": case["title"],
            "passed": passed,
            "mismatch": reason,
            "failure_tag": tag,
            "answer": extracted,
            "receipt_sha256": out["receipt_sha256"],
            "latency_ms": latency_ms,
            "llm_calls": 0,
        })
    arms_results["hre_deterministic"] = hre_rows

    # Arms 2+: Local models (when not prefixed with `provider:`) or existing HRE subscription routes (`provider:<spec>`).
    if not hre_only:
        local_models = [m for m in models if not m.startswith("provider:")]
        served: set[str] = set()
        if local_models:
            with urllib.request.urlopen(router_url.rstrip("/") + "/models", timeout=10) as r:
                served = {m["id"] for m in json.loads(r.read().decode("utf-8")).get("data", [])}
        for model in models:
            is_provider = model.startswith("provider:")
            prov_spec = model[len("provider:"):] if is_provider else ""
            if not is_provider and model not in served:
                raise RuntimeError(f"Model {model!r} is not served by {router_url}; available sample: {sorted(served)[:10]}")
            rows_by_idx: dict[int, dict[str, Any]] = {}
            arm_label = prov_spec if is_provider else model
            workers = max(1, int(concurrency)) if is_provider else 1
            print(f"[benchmark] running arm={arm_label} ({len(cases)} cases, {'provider' if is_provider else 'local model-major'}, workers={workers})...", flush=True)

            def _eval_one(item: tuple[int, dict[str, Any]]) -> tuple[int, dict[str, Any]]:
                i, case = item
                resp = _call_hre_provider(prov_spec, case["prompt"]) if is_provider else _call_local_llm(router_url, model, case["prompt"])
                # Fail loudly on router admission refusal / HTTP 503 instead of silently recording 0/50!
                if not is_provider and resp["error"] and ("503" in resp["error"] or "admission_refused" in resp["error"]):
                    raise RuntimeError(f"Router refused model={model!r} on case {case['id']}: {resp['error']}")
                parsed, parse_err = _parse_json_reply(resp["content"])
                passed, reason, tag = grade_answer(case, parsed)
                if resp["error"]:
                    reason = resp["error"]
                    tag = "router_error"
                elif parse_err and not passed:
                    reason = f"{parse_err}: {reason}"
                    tag = parse_err
                return i, {
                    "id": case["id"],
                    "category": case["category"],
                    "title": case["title"],
                    "passed": passed,
                    "mismatch": reason,
                    "failure_tag": tag,
                    "raw_response": resp["content"],
                    "parsed_answer": parsed,
                    "finish_reason": resp["finish_reason"],
                    "error": resp["error"],
                    "latency_ms": resp["latency_ms"],
                    "prompt_tokens": resp["prompt_tokens"],
                    "completion_tokens": resp["completion_tokens"],
                }

            done_count = 0
            if workers == 1:
                for idx, case in enumerate(cases):
                    i, row = _eval_one((idx, case))
                    rows_by_idx[i] = row
                    done_count += 1
                    if done_count % 10 == 0 or done_count == len(cases):
                        ok_so_far = sum(1 for x in rows_by_idx.values() if x["passed"])
                        print(f"  {arm_label}: {done_count}/{len(cases)} done ({ok_so_far}/{done_count} passed)", flush=True)
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futs = [pool.submit(_eval_one, (idx, case)) for idx, case in enumerate(cases)]
                    for fut in as_completed(futs):
                        i, row = fut.result()
                        rows_by_idx[i] = row
                        done_count += 1
                        if done_count % 10 == 0 or done_count == len(cases):
                            ok_so_far = sum(1 for x in rows_by_idx.values() if x["passed"])
                            print(f"  {arm_label}: {done_count}/{len(cases)} done ({ok_so_far}/{done_count} passed)", flush=True)
            arms_results[arm_label] = [rows_by_idx[i] for i in range(len(cases))]

    summary = [_summarize_arm(arm_name, rows, categories) for arm_name, rows in arms_results.items()]
    results_sha = sdk.canonical_sha256(arms_results)
    # Report honest compute & subscription cost note
    has_provider_arm = any(m.startswith("provider:") for m in ([] if hre_only else models))
    compute_note = (
        "Deterministic HRE arm: 0 LLM calls (local CPU, Python standard library). "
        "Model comparison arms consume caller-configured API/subscription quota or local hardware power; compute is never costless."
        if (has_provider_arm or (not hre_only and models))
        else "Deterministic HRE arm only: 0 LLM calls (local CPU, Python standard library)."
    )
    receipt = {
        "schema": "hre/verification-benchmark/v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_head": _git_head(),
        "catalog_path": str(catalog_path.relative_to(ROOT)).replace("\\", "/") if catalog_path.resolve().is_relative_to(ROOT.resolve()) else str(catalog_path),
        "catalog_sha256": catalog_sha,
        "results_sha256": results_sha,
        "case_count": len(cases),
        "categories": categories,
        "router_url": router_url,
        "models": [] if hre_only else models,
        "compute_note": compute_note,
        **({"local_router_note": local_router_note} if local_router_note else {}),
        "summary": summary,
        "arms": arms_results,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "hre-vs-llm-50case-receipt.json").write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "HRE_VS_LLM_BENCHMARK_REPORT.md").write_text(_render_markdown(receipt), encoding="utf-8")
    (out_dir / "hre-vs-llm-benchmark.html").write_text(_render_html(receipt), encoding="utf-8")
    return receipt


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--catalog", default=str(DEFAULT_CATALOG))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--router", default=DEFAULT_ROUTER)
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--hre-only", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--local-router-note", default="")
    args = ap.parse_args(argv)
    effective_hre_only = args.hre_only or not args.models
    receipt = run_benchmark(
        Path(args.catalog),
        Path(args.out_dir),
        args.router,
        args.models,
        hre_only=effective_hre_only,
        limit=args.limit,
        concurrency=args.concurrency,
        local_router_note=args.local_router_note,
    )
    for a in receipt["summary"]:
        print(f"{a['arm']}: {a['passed']}/{a['total']} ({a['accuracy_pct']:.1f}%) median={a['median_latency_ms']}ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
