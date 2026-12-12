"""Public instrument calibration only. No checkpoints, training or sealed cases."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from gauntlet.adapters import load_builtin_policy
from gauntlet.adapters.oracles import SymbolicPolicyAdapter
from gauntlet.contracts import SCORER_VERSION
from gauntlet.protocols import build_budget_spec, build_panel
from gauntlet.protocols.panels import task_digest
from gauntlet.runner import execute_gauntlet_run
from gauntlet.scoring import verify_run


def _stale_input(panel):
    # Deliberate harness fault injection using the pairing key. This is NOT a competing policy.
    base = {(c.parent_id, c.renderer): c.public_prompt for c in panel.cases if not c.is_edited}
    mapping = {c.public_prompt: base[c.parent_id, c.renderer] for c in panel.cases}
    oracle = load_builtin_policy("oracle")

    def stale(prompt):
        return oracle.generate_batch([mapping.get(prompt, prompt)])[0]

    return SymbolicPolicyAdapter(
        "stale-evidence-injection",
        stale,
        intended_claim="Sensitivity to stale evidence in the harness",
        is_fixture=True,
        adapter_id="stale-v1",
    )


def selfcheck():
    """Rebuild both public panels and verify every run before accepting a control."""
    report = {
        "schema": "gauntlet-selfcheck-v1",
        "scorer": SCORER_VERSION,
        "panels": {},
        "scope": "Public fixture checks only. Stale evidence is a paired input intervention.",
        "failures": [],
    }
    budget = build_budget_spec("standard", max_tier="T2")
    with TemporaryDirectory() as tmp:
        for name in ("public_anchor_v1", "transfer_v1"):
            panel = build_panel(name, parents_per_family=2)
            controls = {}
            report["panels"][name] = {"task_sha256": task_digest(panel), "controls": controls}
            policies = ["oracle", "shortcut", "last_row", "random", "abstain"]
            if name == "transfer_v1":
                policies.append("stale")
            for key in policies:
                policy = _stale_input(panel) if key == "stale" else load_builtin_policy(key)
                root = Path(tmp) / name / key
                run = execute_gauntlet_run(
                    policy,
                    budget=budget,
                    out_dir=root,
                    panel_id=name,
                    requested_tests=("I01", "I02", "I03", "I04", "I05", "C12", "C14"),
                )
                receipt = verify_run(root)
                review = json.loads((root / "REVIEW.json").read_bytes())
                health = review["health"]
                if key == "oracle":
                    report["panels"][name]["health"] = health
                n = health["parents"]
                rows = review["family"]
                correct = sum(x["correct"] for x in rows.values())
                joint = sum(x["all_views_correct"] or 0 for x in rows.values())
                outcomes = {r.test_id: r for r in run["results"]}
                controls[key] = {
                    "correct_views": correct,
                    "correct_parents": joint,
                    "replay": receipt.verified,
                    "c14_accuracy": outcomes["C14"].primary_value,
                }
                valid = (
                    receipt.verified
                    and run["verdict"].verdict == "QUALIFIED"
                    and review["complete_panel"]
                    and not review["eligible_for_review"]
                    and n == (64 if name == "transfer_v1" else 44)
                    and health["views"] == 4 * n
                    and health["duplicate_views"] == 0
                    and outcomes["C12"].numerator == joint
                    and outcomes["C12"].denominator == n
                )
                if key == "oracle":
                    valid = valid and joint == n and outcomes["C14"].primary_value == 1.0
                elif key == "stale":
                    subs = outcomes["C12"].submetrics
                    valid = (
                        valid
                        and joint * 2 == n
                        and correct == 3 * n
                        and subs["relevant_edit_joint_rate"] == 0
                        and subs["irrelevant_edit_stability_rate"] == 1
                    )
                else:
                    valid = valid and joint <= n / 4
                if not valid:
                    report["failures"].append(f"{name}/{key}")
    report["passed"] = not report["failures"]
    return report
