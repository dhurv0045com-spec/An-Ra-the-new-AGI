"""Audit the original BALAH DIA-02 proof without running GPU training."""

import hashlib
import json
import math
from pathlib import Path

from experiments.dia import DIA_BRANCH, DIA_MODEL_NAME, DIA_PROTOCOL_ID
from experiments.dia.gauntlet_dia import score_gauntlet_dia

PROOF = (
    Path(__file__).resolve().parents[1]
    / "Experiment Result/BALAH/DIA01_STAGE05_AND_DIA02_PROOF.json"
)
FAMILY = "F5_unified_lifecycle"
SEEDS = [701, 727, 751]
FIELDS = [
    "stage0_birth_acc",
    "stage1_s1_acc",
    "stage2_s123_acc",
    "stage3_active_k2_eig_acc",
    "stage4_revision_acc",
    "stage4_collateral_forgetting",
    "stage5_renamed_2to16_zeroshot_acc",
    "stage6_polarity_flip_recovery_acc",
    "stage7_s4_steps_to_90",
    "stage7_fresh_steps_to_90",
    "stage7_s4_full_acc",
    "stage7_s4_unseen_x_acc",
    "stage7_fresh_unseen_x_acc",
    "stage7_final_retention_s1_s3",
]


def verify(proof):
    if proof["branch"] != DIA_BRANCH or proof["protocol_id"] != DIA_PROTOCOL_ID:
        raise ValueError("wrong branch or protocol")
    families = proof["families"]
    lifecycle = families[FAMILY]
    runs = lifecycle["runs"]
    if proof["seeds"] != SEEDS or [r["seed"] for r in runs] != SEEDS:
        raise ValueError("unexpected DIA-02 seed sequence")
    for row in runs:
        if set(row) != {"seed", *FIELDS}:
            raise ValueError("incomplete lifecycle")
        for key in FIELDS:
            v = row[key]
            if type(v) not in (int, float) or not math.isfinite(v):
                raise ValueError(f"invalid number for {key}")
            if key.endswith("steps_to_90"):
                if type(v) is not int or v < 0:
                    raise ValueError(f"invalid step count for {key}")
            elif not 0 <= v <= 1:
                raise ValueError(f"invalid rate for {key}")
    means = {k: round(sum(r[k] for r in runs) / len(runs), 4) for k in FIELDS}
    if means != lifecycle["summary"]:
        raise ValueError("DIA-02 summary disagrees with runs")

    archived = proof["gauntlet_dia"].copy()
    checksum = archived.pop("gauntlet_dia_sha256")
    encoded = json.dumps(archived, sort_keys=True).encode()
    if hashlib.sha256(encoded).hexdigest() != checksum:
        raise ValueError("invalid historical scorecard checksum")
    # Commit b3afc52c added only the display name to the scorecard payload.
    rescored = score_gauntlet_dia(families)
    rescored.pop("gauntlet_dia_sha256")
    archived.setdefault("model_name", DIA_MODEL_NAME)
    if archived != rescored:
        raise ValueError("scorecard disagrees with current evaluator")
    return {
        "model": DIA_MODEL_NAME,
        "seeds": SEEDS,
        "scope": "archived DIA-02 summary and scorecard consistency",
        "verdicts": {k: g["verdict"] for k, g in rescored["gates"].items()},
        "lifecycle": means,
    }


if __name__ == "__main__":
    print(json.dumps(verify(json.loads(PROOF.read_bytes())), indent=2))
