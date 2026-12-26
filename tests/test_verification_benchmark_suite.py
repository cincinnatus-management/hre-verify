"""Unit tests for the 50-case HRE-vs-LLM verification benchmark catalog and deterministic grader."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import benchmark_hre_vs_llm as bm


class TestVerificationBenchmarkSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog_path = ROOT / "hre_harness" / "catalog" / "verification_benchmark_50.json"
        cls.catalog = json.loads(cls.catalog_path.read_text(encoding="utf-8"))

    def test_catalog_has_50_unique_balanced_cases(self):
        cases = self.catalog["cases"]
        self.assertEqual(len(cases), 50)
        ids = [c["id"] for c in cases]
        self.assertEqual(len(set(ids)), 50)
        counts: dict[str, int] = {}
        for c in cases:
            counts[c["category"]] = counts.get(c["category"], 0) + 1
        self.assertEqual(len(counts), 5)
        for cat, n in counts.items():
            self.assertEqual(n, 10, f"category {cat} should have 10 cases, got {n}")

    def test_hre_arm_passes_50_of_50_deterministically(self):
        with tempfile.TemporaryDirectory() as tmp:
            receipt = bm.run_benchmark(
                self.catalog_path,
                Path(tmp),
                "http://127.0.0.1:8000/v1",
                [],
                hre_only=True,
            )
            self.assertEqual(receipt["case_count"], 50)
            hre_sum = receipt["summary"][0]
            self.assertEqual(hre_sum["arm"], "hre_deterministic")
            self.assertEqual(hre_sum["passed"], 50)
            self.assertEqual(hre_sum["accuracy_pct"], 100.0)
            self.assertTrue((Path(tmp) / "hre-vs-llm-50case-receipt.json").is_file())
            self.assertTrue((Path(tmp) / "HRE_VS_LLM_BENCHMARK_REPORT.md").is_file())
            self.assertTrue((Path(tmp) / "hre-vs-llm-benchmark.html").is_file())

    def test_grader_catches_known_bad_llm_answers(self):
        by_id = {c["id"]: c for c in self.catalog["cases"]}
        ok, _, _ = bm.grade_answer(by_id["B01"], {"shipment_arrived": "BOTH"})
        self.assertTrue(ok)
        bad, _, tag = bm.grade_answer(by_id["B01"], {"shipment_arrived": "TRUE"})
        self.assertFalse(bad)
        self.assertEqual(tag, "contradiction_flattened")

        bad_ds, _, tag_ds = bm.grade_answer(by_id["D03"], {"status": "COMPUTED", "belief": 0.8, "plausibility": 1.0})
        self.assertFalse(bad_ds)
        self.assertEqual(tag_ds, "independence_gate_missed")

        bad_norm, _, tag_norm = bm.grade_answer(by_id["N01"], {"status": {"deploy": "FORBIDDEN"}, "conflicts": []})
        self.assertFalse(bad_norm)
        self.assertEqual(tag_norm, "norm_conflict_missed")

        bad_json, _, tag_json = bm.grade_answer(by_id["B01"], None)
        self.assertFalse(bad_json)
        self.assertEqual(tag_json, "json_parse_failure")


if __name__ == "__main__":
    unittest.main(verbosity=2)
