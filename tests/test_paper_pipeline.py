"""Smoke and regression tests for the paper code and ophthalmology KG."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cot import CoTPath  # noqa: E402
from judge import judge  # noqa: E402
from kg import KnowledgeGraph, R_CONTRA  # noqa: E402


class PaperPipelineTests(unittest.TestCase):
    KG_PATH = ROOT / "data" / "ophthalmology_kg.json"

    def test_kg_loads_and_matches_reported_counts(self):
        self.assertTrue(self.KG_PATH.exists(), f"Missing KG at {self.KG_PATH}")
        kg = KnowledgeGraph.load(self.KG_PATH)
        self.assertEqual(len(kg.name2labels), 17565)
        self.assertEqual(len(kg.triples), 26274)
        self.assertEqual(len(kg.diseases), 2135)
        self.assertEqual(len(kg.all_treatments), 5710)
        contra_edges = [t for t in kg.triples if t["relation"] == R_CONTRA]
        self.assertEqual(len(contra_edges), 535)

    def test_kg_judge_scores_structured_path(self):
        kg = KnowledgeGraph.load(self.KG_PATH)
        disease = next(d for d in kg.diseases if kg.treatments_of(d) and kg.causes_of(d))
        cause = kg.causes_of(disease)[0]
        treat = kg.treatments_of(disease)[0]
        path = CoTPath(
            case_prompt=f"患者出现{cause}，请给出诊断与治疗方案。",
            cause=cause,
            diagnosis=disease,
            treatments=[treat],
            did_safety_check=True,
        )
        res = judge(path, kg)
        self.assertEqual(res["reachability"], 1.0)
        self.assertEqual(res["treat_compliance"], 1.0)
        self.assertEqual(res["safety"], 1.0)

    def test_unified_pipeline_dry_run_subcommands(self):
        commands = [
            ["prepare-data", "--dry-run"],
            ["train-grounded", "--model", "Qwen/Qwen3.5-9B-Base", "--dry-run"],
            ["train-safety", "--model", "Qwen/Qwen3.5-9B-Base", "--sequential", "--dry-run"],
            ["run-probes", "--model", "Qwen/Qwen3.5-9B-Base", "--dry-run"],
            ["run-disjoint", "--model", "Qwen/Qwen3.5-9B-Base", "--dry-run"],
            ["evaluate-normal", "--model", "Qwen/Qwen3.5-9B-Base", "--kg-prompt", "--dry-run"],
        ]
        for subcmd in commands:
            proc = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "run_pipeline.py"), *subcmd],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"{subcmd} failed: {proc.stderr}")


if __name__ == "__main__":
    unittest.main()
