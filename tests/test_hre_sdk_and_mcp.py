"""Tests for the standalone pure-stdlib HRE SDK (hre.sdk) and pure-stdlib MCP server (hre.mcp_server)."""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import hre
from hre import mcp_server, sdk
from hre.decision import FAMILIES


class TestHRESDK(unittest.TestCase):
    def test_top_level_exports_and_all_23_families(self):
        for name in ("list_families", "run_operator", "decide", "verify_claims", "HREClient"):
            self.assertTrue(hasattr(hre, name), f"hre missing export {name}")
        families = sdk.list_families()
        self.assertEqual(set(families), set(FAMILIES))
        self.assertEqual(len(families), 23)
        for name, meta in families.items():
            self.assertIn("semantic_type", meta)
            self.assertIn("parameters", meta)
            self.assertIsInstance(meta["parameters"], list)

    def test_run_operator_and_receipt_sha256_determinism(self):
        r1 = sdk.run_operator(
            "truth",
            assertions=[
                {"claim": "shipped", "supports": True, "source": "s1", "valid_from": 0},
                {"claim": "shipped", "supports": False, "source": "s2", "valid_from": 0},
            ],
            at=1,
        )
        r2 = sdk.run_operator(
            "truth",
            assertions=[
                {"claim": "shipped", "supports": True, "source": "s1", "valid_from": 0},
                {"claim": "shipped", "supports": False, "source": "s2", "valid_from": 0},
            ],
            at=1,
        )
        self.assertEqual(r1["llm_calls"], 0)
        self.assertEqual(r1["receipt_sha256"], r2["receipt_sha256"])
        self.assertIn("BOTH", r1["value"]["shipped"])

    def test_verify_claims_contradiction_ignorance_defeasible_and_norm_conflict(self):
        out = sdk.verify_claims(
            assertions=[
                {"claim": "compliant", "supports": True, "source": "vendor", "valid_from": 0},
                {"claim": "compliant", "supports": False, "source": "audit", "valid_from": 0},
                {"claim": "healthy", "supports": True, "source": "probe", "valid_from": 0},
            ],
            at=1,
            norms=[
                {"modality": "O", "act": "ship", "when": "true", "priority": 5},
                {"modality": "F", "act": "ship", "when": "true", "priority": 5},
            ],
            facts=[],
            defeasible_rules=[
                {"name": "r1", "premises": ["healthy"], "conclusion": "ready", "priority": 1},
                {"name": "r2", "premises": ["compliant"], "conclusion": {"not": "ready"}, "priority": 5},
            ],
            dempster_shafer={
                "frame": ["pass", "fail"],
                "sources": [{"pass": 0.4, "(pass,fail)": 0.6}],
                "hypotheses": ["pass"],
            },
        )
        self.assertEqual(out["llm_calls"], 0)
        self.assertEqual(len(out["receipt_sha256"]), 64)
        self.assertIn("CONTRADICTION", out["flags"])
        self.assertIn("NORM_CONFLICT", out["flags"])
        self.assertIn("EXPLICIT_IGNORANCE", out["flags"])
        self.assertEqual(out["truth"]["contradictions"], ["compliant"])
        self.assertGreater(out["ignorance"]["intervals"]["pass"]["ignorance_gap"], 0.5)
        self.assertEqual(out["deontic"]["status"]["ship"], "CONFLICT")
        self.assertEqual(out["verdict"], "CONTRADICTION")

    def test_verify_claims_multi_source_ds_independence_gate(self):
        out = sdk.verify_claims(
            assertions=[{"claim": "ok", "supports": True, "source": "s1", "valid_from": 0}],
            at=1,
            dempster_shafer={
                "frame": ["a", "b"],
                "sources": [
                    {"a": 0.6, "(a,b)": 0.4},
                    {"b": 0.7, "(a,b)": 0.3},
                ],
                "hypotheses": ["a"],
            },
        )
        self.assertIn("DS_INDEPENDENCE_UNVERIFIED", out["flags"])

    def test_client_and_cli_verify(self):
        client = sdk.HREClient()
        planned = client.plan_only(
            "assess",
            "Check norm conflict",
            {"deontic": {"norms": [{"modality": "O", "act": "x", "when": "true", "priority": 1}], "facts": []}},
        )
        self.assertEqual(planned["steps"][0]["method"], "deontic")
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "hre.sdk", "families"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            env={"PYTHONPATH": str(ROOT), "SYSTEMROOT": __import__("os").environ.get("SYSTEMROOT", "")},
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(len(data), 23)


class TestHREMCPServer(unittest.TestCase):
    def _stdio_server(self):
        return subprocess.Popen(
            [sys.executable, "-B", "-m", "hre.mcp_server"],
            cwd=str(ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )

    def test_stdio_protocol_all_tools_and_error_handling(self):
        proc = self._stdio_server()
        try:
            def send(obj):
                proc.stdin.write(json.dumps(obj) + "\n")
                proc.stdin.flush()
                return json.loads(proc.stdout.readline())

            init = send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}})
            self.assertEqual(init["result"]["serverInfo"]["name"], "hre-reasoning-sdk")

            listed = send({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
            names = {t["name"] for t in listed["result"]["tools"]}
            self.assertEqual(
                names,
                {"hre_list_families", "hre_run_operator", "hre_plan_only", "hre_decide", "hre_verify_claims", "hre_check_gate"},
            )

            fams = send({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "hre_list_families", "arguments": {}}})
            self.assertFalse(fams["result"].get("isError"))
            self.assertEqual(len(json.loads(fams["result"]["content"][0]["text"])), 23)

            op = send({
                "jsonrpc": "2.0", "id": 4, "method": "tools/call",
                "params": {
                    "name": "hre_run_operator",
                    "arguments": {
                        "operator": "dempster_shafer",
                        "arguments": {
                            "frame": ["a", "b"],
                            "sources": [{"a": 0.6, "(a,b)": 0.4}, {"b": 0.7, "(a,b)": 0.3}],
                            "hypotheses": ["a"],
                        },
                    },
                },
            })
            self.assertFalse(op["result"].get("isError"))
            op_val = json.loads(op["result"]["content"][0]["text"])
            self.assertEqual(op_val["llm_calls"], 0)
            self.assertEqual(len(op_val["receipt_sha256"]), 64)

            ver = send({
                "jsonrpc": "2.0", "id": 5, "method": "tools/call",
                "params": {
                    "name": "hre_verify_claims",
                    "arguments": {
                        "assertions": [
                            {"claim": "x", "supports": True, "source": "a"},
                            {"claim": "x", "supports": False, "source": "b"},
                        ],
                    },
                },
            })
            self.assertFalse(ver["result"].get("isError"))
            self.assertIn("CONTRADICTION", json.loads(ver["result"]["content"][0]["text"])["flags"])

            gate = send({
                "jsonrpc": "2.0", "id": 51, "method": "tools/call",
                "params": {
                    "name": "hre_check_gate",
                    "arguments": {
                        "response_text": "The checkout page at https://shop.example.com/checkout is live and fixed.",
                        "observations": [{"tool": "PowerShell", "input": {"command": "pytest"}, "output": "12 passed"}],
                    },
                },
            })
            self.assertFalse(gate["result"].get("isError"))
            gate_val = json.loads(gate["result"]["content"][0]["text"])
            self.assertEqual(gate_val["verdict"], "BLOCKED")
            self.assertFalse(gate_val["may_stop"])

            # Bad arguments rejected cleanly without crashing server (including falsy non-dicts and non-finite floats)
            bad = send({"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "hre_run_operator", "arguments": {"operator": 123}}})
            self.assertTrue(bad["result"].get("isError"))

            bad_falsy = send({"jsonrpc": "2.0", "id": 61, "method": "tools/call", "params": {"name": "hre_list_families", "arguments": []}})
            self.assertTrue(bad_falsy["result"].get("isError"))
            self.assertIn("arguments must be an object", bad_falsy["result"]["content"][0]["text"])

            bad_zero = send({"jsonrpc": "2.0", "id": 62, "method": "tools/call", "params": {"name": "hre_verify_claims", "arguments": 0}})
            self.assertTrue(bad_zero["result"].get("isError"))
            self.assertIn("arguments must be an object", bad_zero["result"]["content"][0]["text"])

            bad_elem = send({"jsonrpc": "2.0", "id": 63, "method": "tools/call", "params": {"name": "hre_verify_claims", "arguments": {"assertions": ["not-a-dict"]}}})
            self.assertTrue(bad_elem["result"].get("isError"))
            self.assertIn("must be an object", bad_elem["result"]["content"][0]["text"])

            bad_nan = mcp_server.handle_message({"jsonrpc": "2.0", "id": 64, "method": "tools/call", "params": {"name": "hre_verify_claims", "arguments": {"assertions": [], "at": float("nan")}}})
            self.assertTrue(bad_nan["result"].get("isError"))
            self.assertIn("finite number", bad_nan["result"]["content"][0]["text"])

            # Malformed JSON-RPC line returns -32700 and server keeps running
            proc.stdin.write("{broken\n")
            proc.stdin.flush()
            err = json.loads(proc.stdout.readline())
            self.assertEqual(err["error"]["code"], -32700)

            ping = send({"jsonrpc": "2.0", "id": 7, "method": "ping", "params": {}})
            self.assertEqual(ping["result"], {})
            proc.stdin.close()
            self.assertEqual(proc.wait(timeout=10), 0)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream:
                    stream.close()

    def test_loopback_http_security_and_dispatch(self):
        srv = mcp_server.build_http_server(0)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                self.assertEqual(r.status, 200)
                self.assertTrue(json.loads(r.read().decode("utf-8"))["ok"])

            def post(body, headers=None):
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/mcp",
                    data=json.dumps(body).encode("utf-8"),
                    headers={"Content-Type": "application/json", **(headers or {})},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=5) as r:
                        raw = r.read()
                        return r.status, json.loads(raw.decode("utf-8")) if raw else None
                except urllib.error.HTTPError as e:
                    code = e.code
                    e.close()
                    return code, None

            code, out = post({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
            self.assertEqual(code, 200)
            self.assertEqual(len(out["result"]["tools"]), 6)

            code, _ = post({"jsonrpc": "2.0", "method": "notifications/initialized"})
            self.assertEqual(code, 202)

            code, _ = post({"jsonrpc": "2.0", "id": 2, "method": "ping"}, {"Origin": "https://evil.example"})
            self.assertEqual(code, 403)

            code, _ = post({"jsonrpc": "2.0", "id": 3, "method": "ping"}, {"Host": f"evil.example:{port}"})
            self.assertEqual(code, 403)
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
