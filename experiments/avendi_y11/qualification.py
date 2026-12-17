"""Public Y11 data qualification. The confirmation split is never generated here."""

from __future__ import annotations

import json
from pathlib import Path

from anra_v5 import palantiri as p
from gauntlet.adapters.models import DatasetAdapter

from . import data


def _adapter() -> DatasetAdapter:
    splits = {"train": [], "dev": []}

    def add(split, cid, row, gold):
        splits[split].append(
            {
                "case_id": cid,
                "parent_id": cid,
                "family": "Y11_PERMUTATION",
                "renderer": "integer_kv_v1",
                "ladder_level": "L1",
                "prompt": json.dumps(row.tolist(), separators=(",", ":")),
                "available_actions": ["ANSWER", "ABSTAIN"],
                "gold_op": "ANSWER",
                "gold_payload": str(int(gold)),
                "structural_key": cid,
            }
        )

    batch = data.batch(10_000_019, 0, n=32)
    for i, row in enumerate(batch):
        # The final two entries of each query are supervised outputs.
        for j in range(8):
            prompt = row.copy()
            target = prompt[99 + 4 * j]
            # Keep only the current query, avoiding other answer labels.
            prompt[97:] = 0
            prompt[97:99] = row[97 + 4 * j : 99 + 4 * j]
            add("train", f"y11-train-{i}-{j}", prompt, target)
    for depth in data.DEPTHS:
        x, y = data.panel(depth, "random", n=32, split=1)
        for i in range(len(x)):
            for j in range(4):
                add("dev", f"y11-dev-{depth}-{i}-{j}", x[i, j], y[i, j])
    return DatasetAdapter(
        subject_id="avendi_y11_public_samples",
        splits=splits,
        intended_recipe={"source": "generated Y11", "dev_split": 1},
        intended_claim="Audit public permutation data schema and shortcuts",
    )


def qualify(root: Path) -> dict:
    """Run the public-data GAUNTLET checks and reject blocking failures."""
    adapter = _adapter()
    root = Path(root)
    plan = p.GauntletBridge.plan_for_subject(
        adapter.manifest, profile="quick", max_tier="T1", requested_tests=("D01", "D06")
    )
    verdict = p.GauntletBridge.qualify_before_training(
        adapter,
        out_dir=root / "gauntlet",
        profile="quick",
        max_tier="T1",
        requested_tests=("D01", "D06"),
        budget_seconds=30.0,
        batch_size=8,
        resume=False,
        write_verify_receipt=True,
    ).to_dict()
    verdict["plan"] = plan["plan_dict"]
    if verdict.get("verdict") != "QUALIFIED":
        raise RuntimeError(f"Y11 GAUNTLET qualification failed: {verdict}")
    return verdict
