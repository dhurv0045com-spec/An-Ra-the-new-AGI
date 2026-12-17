"""Frozen S20 decision calibration on new prize and fee support.

The model is never updated here. Calibration chooses one purchase-logit
threshold using calibration worlds only; every reported test metric is replayed
from stored prompts, oracle labels/utilities and logits.
"""

from __future__ import annotations

import random
import re
from bisect import bisect_left
from math import inf, isfinite, nextafter

import torch

from experiments.v9.data import FAMILIES, draw
from experiments.v9.readout import ACTIONS
from experiments.v9.scoring import oracle

ARMS = ("split_value", "numeric", "value", "raw")
CALIBRATION_PRIZES = (125, 225)
TEST_PRIZES = (400,)
FEE_MULTIPLIERS = (0.5, 1.0, 1.5, 2.0)


def _worlds(seed: int, n: int, namespace: str):
    rng = random.Random(f"v93-{namespace}-{seed}")
    out = []
    used = set()
    for family in FAMILIES:
        accepted = 0
        for _ in range(n * 400):
            prizes = CALIBRATION_PRIZES if namespace == "calibration" else TEST_PRIZES
            pair = draw(rng, "confirm", family, prizes, True)
            # Remove fee interventions that create an ambiguous Bayes action.
            ambiguous = False
            for row in pair:
                for mult in FEE_MULTIPLIERS:
                    values = list(oracle(_prompt_fee(row["prompt"], mult)).values())
                    if values.count(max(values)) != 1:
                        ambiguous = True
                        break
                if ambiguous:
                    break
            if ambiguous:
                continue
            signature = tuple(sorted(row["world"] for row in pair))
            if signature in used:
                continue
            used.add(signature)
            out.append(
                {
                    "family": family,
                    "parent": f"{namespace}-{seed}-{len(out)}",
                    "cases": pair,
                }
            )
            accepted += 1
            if accepted == n:
                break
        if accepted != n:
            raise ValueError(f"Insufficient unique V93 support for {family}")
    return out


def _prompt_fee(prompt: str, multiplier: float) -> str:
    match = re.search(r"Perfect observation costs ([0-9]+\.[0-9]{2})", prompt)
    if not match:
        raise ValueError("Unexpected decision prompt")
    cents = round(float(match.group(1)) * 100 * multiplier)
    return prompt[: match.start(1)] + f"{cents / 100:.2f}" + prompt[match.end(1) :]


@torch.inference_mode()
def _logits(model, prompts):
    model.eval()
    return [
        row
        for start in range(0, len(prompts), 16)
        for row in model(prompts[start : start + 16]).float().cpu().tolist()
    ]


def _action(logit, arm, threshold):
    if arm == "split_value":
        return (
            0
            if logit[0] >= threshold
            else 1 + max(range(3), key=lambda i: logit[i + 1])
        )
    return max(range(4), key=logit.__getitem__)


def _rows(worlds, model, arm, fee_multiplier):
    prompts = [
        _prompt_fee(c["prompt"], fee_multiplier) for w in worlds for c in w["cases"]
    ]
    logits = _logits(model, prompts)
    utility_maps = [oracle(p) for p in prompts]
    utilities = [[v[a] for a in ACTIONS] for v in utility_maps]
    truth = [max(range(4), key=u.__getitem__) for u in utilities]
    parents = [w["parent"] for w in worlds for _ in w["cases"]]
    families = [w["family"] for w in worlds for _ in w["cases"]]
    return {
        "prompts": prompts,
        "logits": logits,
        "truth": truth,
        "utilities": utilities,
        "parents": parents,
        "families": families,
    }


def _score(rows, arm, threshold):
    actions = [_action(logit, arm, threshold) for logit in rows["logits"]]
    truth, utilities = rows["truth"], rows["utilities"]
    count = len(actions)
    regrets = [max(u) - u[a] for a, u in zip(actions, utilities)]
    purchase = [
        max(u) - max(u[1:])
        if a != 0 and g == 0
        else (max(u) - u[0] if a == 0 and g != 0 else 0.0)
        for a, g, u in zip(actions, truth, utilities)
    ]
    fallback = [max(u[1:]) - u[a] if a else 0.0 for a, u in zip(actions, utilities)]
    confusion = [
        [sum(a == i and g == j for a, g in zip(actions, truth)) for j in range(4)]
        for i in range(4)
    ]
    query_eligible = sum(g == 0 for g in truth)
    per_parent = {}
    for parent in dict.fromkeys(rows["parents"]):
        ix = [i for i, p in enumerate(rows["parents"]) if p == parent]
        per_parent[parent] = sum(actions[i] == truth[i] for i in ix) == len(ix)
    return {
        "n": count,
        "accuracy": sum(a == g for a, g in zip(actions, truth)) / count,
        "joint_accuracy": sum(per_parent.values()) / len(per_parent),
        "regret_cents": sum(regrets) / count,
        "purchase_regret_cents": sum(purchase) / count,
        "fallback_regret_cents": sum(fallback) / count,
        "query_recall": sum(a == 0 and g == 0 for a, g in zip(actions, truth))
        / max(1, query_eligible),
        "query_optimal_n": query_eligible,
        "query_predicted": actions.count(0),
        "fallback_rate": sum(a != 0 for a in actions) / count,
        "confusion": confusion,
        "actions": actions,
    }


def evaluate(model, arm: str, seed: int, tiny: bool = False):
    """Return raw reproducible V93 calibration and held-out test evidence."""
    if arm not in ARMS or type(seed) is not int:
        raise ValueError("Invalid arm or seed")
    n = 2 if tiny else 32
    cal, test = _worlds(seed, n, "calibration"), _worlds(seed, n, "test")
    calibration = {str(mult): _rows(cal, model, arm, mult) for mult in FEE_MULTIPLIERS}
    test_rows = {str(mult): _rows(test, model, arm, mult) for mult in FEE_MULTIPLIERS}
    threshold = _calibrate(calibration, arm) if arm == "split_value" else None
    return {
        "schema": "v93-calibration-v1",
        "arm": arm,
        "seed": seed,
        "tiny": tiny,
        "fee_multipliers": list(FEE_MULTIPLIERS),
        "threshold": threshold,
        "calibration": calibration,
        "test": test_rows,
    }


def replay(result) -> dict[str, float]:
    """Regenerate labels/utilities, verify receipt, and return flat numeric metrics."""
    if not isinstance(result, dict) or result.get("schema") != "v93-calibration-v1":
        raise TypeError("Missing V93 calibration receipt")
    arm, seed = result.get("arm"), result.get("seed")
    if arm not in ARMS or type(seed) is not int:
        raise ValueError("Invalid V93 receipt metadata")
    n = 2 if result.get("tiny") else 32
    if result.get("fee_multipliers") != list(FEE_MULTIPLIERS):
        raise ValueError("Unexpected fee intervention grid")
    threshold = result.get("threshold")
    if arm == "split_value":
        if not isinstance(threshold, (int, float)) or not isfinite(threshold):
            raise ValueError("Missing or invalid calibrated threshold")
        optimum = _calibrate(result.get("calibration", {}), arm)
        if threshold != optimum:
            raise ValueError("V93 replay mismatch for calibrated threshold")
    elif threshold is not None:
        raise ValueError("Non-split arms must not tune a threshold")
    out = {}
    for split in ("calibration", "test"):
        worlds = _worlds(seed, n, split)
        stored = result.get(split)
        if not isinstance(stored, dict) or set(stored) != {
            str(m) for m in FEE_MULTIPLIERS
        }:
            raise ValueError(f"Missing {split} evidence")
        for mult in FEE_MULTIPLIERS:
            key = str(mult)
            actual = stored[key]
            logits = actual.get("logits")
            prompts = actual.get("prompts")
            if (
                not isinstance(logits, list)
                or len(logits) != 2 * len(worlds)
                or any(
                    not isinstance(row, list)
                    or len(row) != 4
                    or any(
                        not isinstance(x, (int, float)) or not isfinite(x) for x in row
                    )
                    for row in logits
                )
            ):
                raise ValueError(f"Invalid V93 logits in {split}.{key}")
            expected_prompts = [
                _prompt_fee(c["prompt"], mult)
                for world in worlds
                for c in world["cases"]
            ]
            if prompts != expected_prompts:
                raise ValueError(f"V93 replay mismatch for {split}.{key}.prompts")
            expected = _rows(worlds, _ReceiptLogitModel(actual), arm, mult)
            # Recompute from saved logits; assert prompts and labels are exact.
            for field in ("truth", "utilities", "parents", "families"):
                if actual.get(field) != expected[field]:
                    raise ValueError(f"V93 replay mismatch for {split}.{key}.{field}")
            default_cutoff = 0.0
            calibrated_cutoff = threshold if threshold is not None else default_cutoff
            for setting, cutoff in (
                ("default", default_cutoff),
                ("calibrated", calibrated_cutoff),
            ):
                metrics = _score(expected, arm, cutoff)
                for name in (
                    "accuracy",
                    "joint_accuracy",
                    "regret_cents",
                    "purchase_regret_cents",
                    "fallback_regret_cents",
                    "query_recall",
                    "fallback_rate",
                ):
                    out[f"{split}_{key}_{setting}_{name}"] = float(metrics[name])
                for predicted in range(4):
                    for truth in range(4):
                        out[
                            f"{split}_{key}_{setting}_confusion_{predicted}_{truth}"
                        ] = float(metrics["confusion"][predicted][truth])
                out[f"{split}_{key}_{setting}_query_optimal_n"] = float(
                    metrics["query_optimal_n"]
                )
                out[f"{split}_{key}_{setting}_query_predicted"] = float(
                    metrics["query_predicted"]
                )
    # Include calibrated threshold as scalar metric for easy tabulation.
    out["calibrated_threshold"] = float(threshold) if threshold is not None else 0.0
    return out


def _calibrate(calibration, arm):
    """O(n log n) sweep: add each buy-vs-fallback regret benefit once."""
    observations = []
    for key in sorted(calibration):
        rows = calibration[key]
        for logit, utilities in zip(rows["logits"], rows["utilities"]):
            best = max(utilities)
            fallback = 1 + max(range(3), key=lambda i: logit[i + 1])
            benefit = (best - utilities[fallback]) - (best - utilities[0])
            observations.append((float(logit[0]), benefit))
    observations.sort(key=lambda x: x[0])
    # For inclusive threshold t, buy all scores >= t. Include never-buy and
    # default zero explicitly; equal objectives prefer the lower threshold.
    candidates = {0.0, nextafter(observations[-1][0], inf)}
    candidates.update(score for score, _ in observations)

    suffix = {}
    running = 0.0
    for score, benefit in reversed(observations):
        running += benefit
        suffix[score] = running
    unique_scores = sorted(suffix)
    suffix_total = [0.0] * len(unique_scores)
    for i, score in enumerate(unique_scores):
        suffix_total[i] = suffix[score]

    def regret_for(threshold):
        index = bisect_left(unique_scores, threshold)
        selected = suffix_total[index] if index < len(unique_scores) else 0.0
        # Constant never-buy regret is omitted because it does not affect argmin.
        return -selected

    return min(candidates, key=lambda t: (regret_for(t), t))


class _ReceiptLogitModel:
    """Replay adapter returning stored logits while accepting standard prompt batches."""

    def __init__(self, receipt):
        self.receipt = receipt
        self.index = 0

    def eval(self):
        return self

    def __call__(self, prompts):
        n = len(prompts)
        rows = self.receipt["logits"][self.index : self.index + n]
        self.index += n
        return torch.tensor(rows, dtype=torch.float32)
