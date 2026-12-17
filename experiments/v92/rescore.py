"""Independent replay of V92 public decision receipts."""

from math import isclose

from experiments.v9.data import pairs as make_pairs
from experiments.v9.readout import ACTIONS
from experiments.v9.scoring import oracle

_SPLITS = ("validation_seen", "validation_fresh", "confirm_seen", "confirm_fresh")


def _close(actual, expected, name):
    if not isinstance(actual, (int, float)) or not isclose(
        float(actual), float(expected), rel_tol=1e-9, abs_tol=1e-9
    ):
        raise ValueError(
            f"V92 replay mismatch for {name}: got {actual!r}, expected {expected!r}"
        )


def replay_decision(result) -> float:
    """Regenerate each panel, solve utilities independently and return fresh accuracy.

    Stored labels and metrics are ignored as evidence. Public prompts/actions are
    checked against deterministic panel regeneration and all published scores,
    regret partitions, and parent aggregates are recomputed.
    """
    if not isinstance(result, dict) or not isinstance(result.get("seed"), int):
        raise TypeError("Missing V92 result seed")
    seed = result["seed"]
    if "decision_batch_size" not in result or "composition_batch_size" not in result:
        raise ValueError("Missing V92 batch metadata")
    rows = result.get("gauntlet")
    if not isinstance(rows, dict):
        raise TypeError("Missing V92 split receipts")
    tiny = rows.get("validation_seen", {}).get("n") == 8
    n_per_family = 1 if tiny else 48
    if set(rows) != set(_SPLITS):
        raise ValueError("Missing or unexpected V92 split receipts")
    parent_results = result.get("per_parent")
    if not isinstance(parent_results, dict):
        raise TypeError("Missing V92 per-parent results")
    fresh_accuracy = None
    expected_parent_keys = set()

    for key in _SPLITS:
        split, stake = key.split("_")
        fresh = stake == "fresh"
        worlds = make_pairs(split, fresh, n_per_family, 91000 + seed)
        prompts = [case["prompt"] for world in worlds for case in world["cases"]]
        receipt = rows[key]
        actions = receipt.get("actions")
        if receipt.get("prompts") != prompts:
            raise ValueError(f"V92 prompts do not match regenerated {key} panel")
        if (
            not isinstance(actions, list)
            or len(actions) != len(prompts)
            or any(type(a) is not int or a not in range(4) for a in actions)
        ):
            raise ValueError(f"Invalid actions in {key}")

        values = [[v[a] for a in ACTIONS] for v in map(oracle, prompts)]
        gold = [max(range(4), key=v.__getitem__) for v in values]
        regret = [max(v) - v[a] for v, a in zip(values, actions, strict=True)]
        purchase = [
            max(v) - max(v[1:])
            if a != 0 and g == 0
            else (max(v) - v[0] if a == 0 and g != 0 else 0.0)
            for v, a, g in zip(values, actions, gold, strict=True)
        ]
        fallback = [
            max(v[1:]) - v[a] if a != 0 else 0.0
            for v, a in zip(values, actions, strict=True)
        ]
        count = len(prompts)
        expected = {
            "n": count,
            "accuracy": sum(a == g for a, g in zip(actions, gold, strict=True)) / count,
            "regret_cents": sum(regret) / count,
            "purchase_regret_cents": sum(purchase) / count,
            "fallback_regret_cents": sum(fallback) / count,
        }
        expected["score"] = 1 - expected["regret_cents"] / 400
        for metric, value in expected.items():
            _close(receipt.get(metric), value, f"{key}.{metric}")

        for i, world in enumerate(worlds):
            ix = (2 * i, 2 * i + 1)
            pkey = f"{key}:{world['parent']}"
            expected_parent_keys.add(pkey)
            record = parent_results.get(pkey)
            if not isinstance(record, dict) or record.get("family") != world["family"]:
                raise ValueError(f"Missing or invalid parent receipt {pkey}")
            parent_metrics = {
                "accuracy": sum(actions[j] == gold[j] for j in ix) / 2,
                "regret_cents": sum(regret[j] for j in ix) / 2,
                "purchase_regret_cents": sum(purchase[j] for j in ix) / 2,
                "fallback_regret_cents": sum(fallback[j] for j in ix) / 2,
            }
            for metric, value in parent_metrics.items():
                _close(record.get(metric), value, f"{pkey}.{metric}")
        if key == "confirm_fresh":
            fresh_accuracy = expected["accuracy"]

    if set(parent_results) != expected_parent_keys:
        raise ValueError("Unexpected or missing V92 parent receipts")
    _close(result.get("score"), rows["confirm_fresh"]["score"], "score")
    return float(fresh_accuracy)
