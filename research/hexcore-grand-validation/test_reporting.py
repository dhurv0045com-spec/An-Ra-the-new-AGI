import json
from pathlib import Path
import tempfile
import unittest

from reporting import (coverage_ledger, exact_sign_flip, holm_adjust, load_prediction_rows,
                       markdown_report, paired_contrasts, rescore, stratified_bootstrap)


def prediction(job, family, world, case, renderer, ok, *, task="composition", depth=16):
    return dict(job=job, family=family, task=task, depth=depth, world=world, case=case,
                renderer=renderer, target=1, prediction=1 if ok else 0, policy="twin")


class ReportingTests(unittest.TestCase):
    def test_rescore_uses_world_macro_and_pair_both_correct(self):
        rows = [
            prediction("arm", "register", 0, 0, 0, True),
            prediction("arm", "register", 0, 0, 1, False),
            prediction("arm", "register", 0, 1, 0, True),
            prediction("arm", "register", 0, 1, 1, True),
            prediction("arm", "register", 1, 0, 0, False),
            prediction("arm", "register", 1, 0, 1, False),
        ]
        scored = rescore(rows)["endpoints"]["arm/register/composition/16"]
        # World 0 is 3/4 correct, world 1 is 0/2: equal-world macro is 37.5%.
        self.assertAlmostEqual(scored["world_macro_accuracy"], 0.375)
        self.assertAlmostEqual(scored["accuracy"], 3 / 6)
        self.assertAlmostEqual(scored["both_correct"], 1 / 3)
        self.assertEqual(scored["worlds"], 2)
        self.assertEqual(scored["paired_cases"], 3)

    def test_loads_learner_positional_jsonl(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td) / "job-x"
            folder.mkdir()
            (folder / "receipt.json").write_text(json.dumps({"job": "registered-x"}), encoding="utf-8")
            path = folder / "public_predictions.jsonl"
            path.write_text(json.dumps(["register", "composition", 2, 9, 3, 0, "twin", [4, 5], 7, 7]) + "\n", encoding="utf-8")
            rows = load_prediction_rows([path])
        self.assertEqual(rows[0]["job"], "registered-x")
        self.assertEqual(rows[0]["prediction"], 7)
        self.assertEqual(rows[0]["target"], 7)

    def test_exact_sign_flip_and_holm(self):
        self.assertAlmostEqual(exact_sign_flip([1.0, 1.0, 1.0]), 0.25)
        self.assertEqual(exact_sign_flip([]), 1.0)
        adjusted = holm_adjust({"a": 0.01, "b": 0.04, "not_tested": None})
        self.assertAlmostEqual(adjusted["a"], 0.03)
        self.assertAlmostEqual(adjusted["b"], 0.08)
        self.assertEqual(adjusted["not_tested"], 1.0)

    def test_stratified_bootstrap_is_reproducible_and_paired(self):
        data = {"register": {"7": [0.1, 0.2], "19": [0.0, 0.1]},
                "pointer": {"7": [0.2, 0.3], "19": [0.1, 0.2]}}
        first = stratified_bootstrap(data, draws=300, seed=12)
        second = stratified_bootstrap(data, draws=300, seed=12)
        self.assertEqual(first, second)
        self.assertAlmostEqual(first["estimate"], 0.15)
        self.assertLessEqual(first["lower"], first["estimate"])
        self.assertGreaterEqual(first["upper"], first["estimate"])

    def test_paired_contrasts_pair_worlds_and_seeds(self):
        rows = []
        for seed, delta in ((7, 0.2), (19, 0.1)):
            left, right = f"G-full-S3-{seed}", f"G-rope-S3-{seed}"
            for fam in ("register", "pointer"):
                for world in range(3):
                    for renderer in (0, 1):
                        rows.append(prediction(left, fam, world, 0, renderer, True))
                        rows.append(prediction(right, fam, world, 0, renderer, world < (2 if delta > 0.15 else 2)))
        registry = {"jobs": []}
        for seed in (7, 19):
            l, r = f"G-full-S3-{seed}", f"G-rope-S3-{seed}"
            registry["jobs"].extend([
                {"id": l, "group": "G", "arm": "full", "scale": "S3", "initialization_seed": seed, "comparators": [r]},
                {"id": r, "group": "G", "arm": "rope", "scale": "S3", "initialization_seed": seed, "comparators": [l]},
            ])
        summary = paired_contrasts(rescore(rows), registry, bootstrap_draws=100)
        self.assertEqual(len(summary), 1)
        self.assertEqual(summary[0]["paired_seeds"], 2)
        self.assertEqual(summary[0]["families"], 2)
        self.assertGreater(summary[0]["mean_delta"], 0)
        self.assertEqual(summary[0]["bootstrap"]["draws"], 100)

    def test_coverage_preserves_incomplete_and_deferred_rows(self):
        registry = {"jobs": [
            {"id": "complete", "group": "G", "arm": "rope", "scale": "S3", "initialization_seed": 7},
            {"id": "deferred", "group": "G", "arm": "qios", "scale": "S3", "initialization_seed": 7},
            {"id": "pending", "group": "R", "arm": "dsr", "scale": "S3", "initialization_seed": 19},
        ]}
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "complete").mkdir()
            (root / "complete" / "receipt.json").write_text(json.dumps({"job": "complete", "stage": "acquisition pilot", "complete_registered_job": False}), encoding="utf-8")
            (root / "complete" / "public_predictions.jsonl").write_text("", encoding="utf-8")
            coverage = {"complete": {"status": "INCOMPLETE"}, "deferred": {"status": "BUDGET_DEFERRED", "reason": "cutoff"}}
            ledger = coverage_ledger(root, registry, coverage)
        self.assertEqual([row["job"] for row in ledger], ["complete", "deferred", "pending"])
        self.assertIn("diagnostic/incomplete", ledger[0]["status"])
        self.assertEqual(ledger[1]["status"], "BUDGET_DEFERRED")
        self.assertIn("cutoff", ledger[1]["reason"])
        self.assertEqual(ledger[2]["status"], "REGISTERED_PENDING")

    def test_report_calls_out_coverage_as_not_evidence(self):
        report = markdown_report(rescored={"endpoints": {}}, contrasts=[], coverage=[
            {"job": "deferred-job", "group": "G", "arm": "qios", "scale": "S3", "seed": 7,
             "status": "BUDGET_DEFERRED", "complete_registered_job": False, "reason": "cutoff",
             "predictions": None}], source_revision="abc")
        self.assertIn("deferred-job", report)
        self.assertIn("not evidence of a negative or positive effect", report)
        self.assertIn("BUDGET_DEFERRED", report)


if __name__ == "__main__":
    unittest.main()
