"""Fail-closed follow-up promotion analysis for scale and retention candidates.

Usage: python promotion_followup.py EVIDENCE_DIR --scale-arm qios --scale-control rope

This consumes completed registered receipts and their dev_metrics.json files.
For sample efficiency, dev_metrics.json must also carry a ``learning_curve``
list with points containing ``examples_seen`` and ``composition_l32_both``.
The campaign's current loss-only trajectory is deliberately not treated as a
competence curve.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from register import FRESH, jid

SCALES = ("S3", "S9", "S20")
SEEDS = (7, 19, 41)
RETENTION_ARMS = ("dsr", "dsr-gated", "expand", "replay", "ewc", "fixed-null")


class MissingEvidence(ValueError):
    pass


def _read(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise MissingEvidence(f"missing {path.name}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MissingEvidence(f"unreadable {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise MissingEvidence(f"{path} must contain a JSON object")
    return value


def _job(root: Path, group: str, arm: str, scale: str, seed: int) -> tuple[dict, dict]:
    folder = root / jid(group, arm, scale, seed)
    receipt = _read(folder / "receipt.json")
    if receipt.get("status") != "COMPLETE" or receipt.get("complete_registered_job") is not True:
        raise MissingEvidence(f"{folder.name} is not a completed registered job")
    metrics = _read(folder / "dev_metrics.json")
    return receipt, metrics


def _composition_renderer_l32(metrics: dict) -> float:
    endpoints = metrics.get("endpoints")
    if not isinstance(endpoints, dict):
        raise MissingEvidence("metrics lack endpoint map")
    values = []
    for family in ("register", "pointer", "prose"):
        key = f"{family}/composition/32"
        endpoint = endpoints.get(key)
        if not isinstance(endpoint, dict):
            raise MissingEvidence(f"missing {key}")
        # Both-correct is the renderer conjunction. Require observed renderer
        # pairs; macro token accuracy or one-renderer accuracy cannot substitute.
        score = endpoint.get("both_correct", endpoint.get("both"))
        pairs = endpoint.get("paired_cases")
        if score is None or (pairs is not None and int(pairs) <= 0):
            raise MissingEvidence(f"{key} lacks paired renderer evidence")
        if not 0 <= float(score) <= 1:
            raise MissingEvidence(f"{key} score outside [0,1]")
        values.append(float(score))
    return sum(values) / len(values)


def _efficiency(metrics: dict, target: float) -> int | None:
    curve = metrics.get("learning_curve")
    if not isinstance(curve, list) or not curve:
        raise MissingEvidence("missing competence learning_curve; loss-only trajectory is insufficient")
    points = sorted(curve, key=lambda p: int(p.get("examples_seen", -1)))
    for point in points:
        if not isinstance(point, dict) or "examples_seen" not in point or "composition_l32_both" not in point:
            raise MissingEvidence("learning_curve points require examples_seen and composition_l32_both")
        n, score = int(point["examples_seen"]), float(point["composition_l32_both"])
        if n < 0 or not 0 <= score <= 1:
            raise MissingEvidence("invalid learning_curve point")
        if score + 1e-12 >= target:
            return n
    return None  # The target was never observed at a scheduled evaluation.


def analyze_scaling(root: Path, arm: str, control: str) -> dict:
    rows = []
    missing = []
    for scale in SCALES:
        for seed in SEEDS:
            try:
                _, candidate = _job(root, "S", arm, scale, seed)
                _, baseline = _job(root, "S", control, scale, seed)
                cscore = _composition_renderer_l32(candidate)
                bscore = _composition_renderer_l32(baseline)
                def retrieval(metrics):
                    endpoints = metrics["endpoints"]
                    return sum(float(endpoints[f"{family}/retrieval/{depth}"]["accuracy"])
                               for family in ("register", "pointer", "prose")
                               for depth in (2,16,32)) / 9
                retrieval_delta = retrieval(candidate) - retrieval(baseline)
                ppl_ratio = float(candidate["perplexity"]) / float(baseline["perplexity"])
                cn = _efficiency(candidate, bscore)
                bn = _efficiency(baseline, bscore)
                rows.append({"scale": scale, "seed": seed, "candidate_score": cscore,
                             "control_score": bscore, "candidate_examples_to_control_score": cn,
                             "control_examples": bn, "primary_gain": cscore-bscore,
                             "retrieval_delta": retrieval_delta, "perplexity_ratio": ppl_ratio,
                             "sample_efficiency_gain": (1 - cn / bn) if cn is not None and bn and bn > 0 else None})
            except (MissingEvidence, KeyError, TypeError, ValueError) as exc:
                missing.append({"scale": scale, "seed": seed, "reason": str(exc)})
    if missing:
        return {"status": "INSUFFICIENT_EVIDENCE", "missing": missing, "seeds": rows}
    gates = {}
    for scale in SCALES:
        cohort = [r for r in rows if r["scale"] == scale]
        gains = [r["primary_gain"] for r in cohort]
        efficiency = [r["sample_efficiency_gain"] for r in cohort]
        primary = sum(gains)/3 >= .03-1e-12 and sum(v>0 for v in gains)>=2
        efficient = (all(v is not None for v in efficiency) and sum(efficiency)/3 >= .20-1e-12
                     and sum(v>0 for v in efficiency)>=2)
        noninferior = all(r["retrieval_delta"] >= -.02-1e-12 and r["perplexity_ratio"] <= 1.02+1e-12
                          for r in cohort)
        gates[scale] = {"primary": primary, "sample_efficiency": efficient,
                        "noninferior": noninferior, "eligible": noninferior and (primary or efficient)}
    eligible = all(g["eligible"] for g in gates.values())
    return {"status": "PROMOTION_MET" if eligible else "PROMOTION_NOT_MET",
            "rule": "At each scale, 3pp primary gain or 20% fewer examples, positive on at least two seeds, with retrieval and LM safeguards.",
            "gates": gates,
            "scales": {s: [r for r in rows if r["scale"] == s] for s in SCALES},
            "eligible": eligible}


def analyze_retention(root: Path, arm: str, control: str = "finetune") -> dict:
    rows, missing = [], []
    for seed in SEEDS:
        try:
            _, candidate = _job(root, "R", arm, "S3", seed)
            _, baseline = _job(root, "R", control, "S3", seed)
            cr, br = candidate.get("retention", {}), baseline.get("retention", {})
            needed = ("old_before", "old_after", "new_a", "new_b")
            for name, retention in (("candidate", cr), ("control", br)):
                absent = [k for k in needed if retention.get(k) is None]
                if absent:
                    raise MissingEvidence(f"{name} retention lacks {', '.join(absent)}")
            cforg = float(cr["old_before"]) - float(cr["old_after"])
            bforg = float(br["old_before"]) - float(br["old_after"])
            cnew = min(float(cr["new_a"]), float(cr["new_b"]))
            bnew = min(float(br["new_a"]), float(br["new_b"]))
            rows.append({"seed": seed, "candidate_old_before": float(cr["old_before"]),
                         "candidate_forgetting": cforg, "control_forgetting": bforg,
                         "forgetting_reduction": bforg - cforg,
                         "candidate_new_min": cnew, "control_new_min": bnew,
                         "control_old_before": float(br["old_before"]),
                         "new_learning_delta": min(float(cr[k])-float(br[k]) for k in ("new_a","new_b"))})
        except (MissingEvidence, KeyError, TypeError, ValueError) as exc:
            missing.append({"seed": seed, "reason": str(exc)})
    if missing:
        return {"status": "INSUFFICIENT_EVIDENCE", "missing": missing, "seeds": rows}
    eligible = (all(min(r["candidate_old_before"], r["control_old_before"]) >= .85 and
                    r["new_learning_delta"] >= -.02 - 1e-12 for r in rows)
                and sum(r["forgetting_reduction"] for r in rows)/len(rows) >= .03 - 1e-12
                and sum(r["forgetting_reduction"] > 0 for r in rows) >= 2)
    return {"status": "PROMOTION_MET" if eligible else "PROMOTION_NOT_MET",
            "rule": "old competence >=85%; >=3 percentage-point reduction in forgetting; new_a and new_b each within 2pp of matched control",
            "seeds": rows, "eligible": eligible}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--scale-arm", default="qios")
    parser.add_argument("--scale-control", default="rope")
    parser.add_argument("--retention-arm", default="dsr")
    parser.add_argument("--retention-control", default="finetune")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = {"scaling": analyze_scaling(args.evidence, args.scale_arm, args.scale_control),
              "retention": analyze_retention(args.evidence, args.retention_arm, args.retention_control)}
    rendered = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
