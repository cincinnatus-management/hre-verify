"""Cold-user UX tests for hre-verify v0.2.0 CLI, templates, schemas, gate, and errors."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run_cli(*args: str, stdin_text: str | None = None, module: str = "hre.sdk") -> subprocess.CompletedProcess[str]:
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    return subprocess.run(
        [sys.executable, "-W", "error", "-B", "-m", module, *args],
        cwd=str(ROOT),
        input=stdin_text,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=20,
    )


class TestColdUserUX(unittest.TestCase):
    def test_module_entrypoints_emit_zero_warnings(self):
        for mod in ("hre", "hre.sdk"):
            proc = _run_cli("--help", module=mod)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertNotIn("RuntimeWarning", proc.stderr)
            self.assertIn("gate", proc.stdout)
            self.assertIn("init", proc.stdout)
            self.assertIn("schema", proc.stdout)

    def test_verify_and_gate_help_show_schemas(self):
        pv = _run_cli("verify", "--help")
        self.assertEqual(pv.returncode, 0)
        self.assertIn("assertions", pv.stdout)
        pg = _run_cli("gate", "--help")
        self.assertEqual(pg.returncode, 0)
        self.assertIn("response_text", pg.stdout)
        self.assertIn("observations", pg.stdout)

    def test_init_templates_and_schema_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("procurement", "plant-interlock", "agent-gate"):
                out_file = Path(tmp) / f"{name}.json"
                p_init = _run_cli("init", name, "-o", str(out_file))
                self.assertEqual(p_init.returncode, 0, p_init.stderr)
                self.assertTrue(out_file.is_file())
                cmd = "gate" if name == "agent-gate" else "verify"
                p_run = _run_cli(cmd, "-i", str(out_file))
                self.assertEqual(p_run.returncode, 0, p_run.stderr)
                receipt = json.loads(p_run.stdout)
                self.assertEqual(receipt["llm_calls"], 0)
                self.assertEqual(len(receipt["receipt_sha256"]), 64)
        for schema_cmd in ("verify", "gate", "decide"):
            ps = _run_cli("schema", schema_cmd)
            self.assertEqual(ps.returncode, 0, ps.stderr)
            doc = json.loads(ps.stdout)
            self.assertIn("required", doc)
            self.assertIn("example", doc)

    def test_examples_run_end_to_end(self):
        p_proc = _run_cli("verify", "-i", str(ROOT / "examples" / "procurement_approval.json"))
        self.assertEqual(p_proc.returncode, 0, p_proc.stderr)
        r_proc = json.loads(p_proc.stdout)
        self.assertEqual(r_proc["verdict"], "CONTRADICTION")
        self.assertIn("NORM_CONFLICT", r_proc["flags"])

        p_plant = _run_cli("verify", "-i", str(ROOT / "examples" / "plant_interlock_safety.json"))
        self.assertEqual(p_plant.returncode, 0, p_plant.stderr)
        r_plant = json.loads(p_plant.stdout)
        self.assertIn("CONTRADICTION", r_plant["flags"])

        p_gate_blocked = _run_cli("gate", "-i", str(ROOT / "examples" / "agent_completion_gate.json"), "--strict")
        self.assertEqual(p_gate_blocked.returncode, 1)
        r_gate = json.loads(p_gate_blocked.stdout)
        self.assertEqual(r_gate["verdict"], "BLOCKED")
        self.assertFalse(r_gate["may_stop"])

        live_pass = json.dumps({
            "response_text": "The checkout page at https://shop.example.com/checkout is live and fixed.",
            "observations": [
                {"tool": "curl", "input": {"command": "curl https://shop.example.com/checkout"}, "output": "HTTP 200 <title>Checkout</title>"}
            ],
        })
        p_gate_ok = _run_cli("gate", "-i", "-", "--strict", stdin_text=live_pass)
        self.assertEqual(p_gate_ok.returncode, 0, p_gate_ok.stderr)
        self.assertEqual(json.loads(p_gate_ok.stdout)["verdict"], "PASS")

    def test_malformed_custom_json_gives_human_error_not_traceback(self):
        bad_payload = '{"assertions":[{"claim":"po_limit","value":5000}]}'
        proc = _run_cli("verify", "-i", "-", stdin_text=bad_payload)
        self.assertEqual(proc.returncode, 2)
        self.assertNotIn("Traceback (most recent call last)", proc.stderr)
        self.assertIn("supports", proc.stderr)
        self.assertIn("hre-verify schema verify", proc.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
