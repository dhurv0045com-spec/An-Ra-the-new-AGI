"""V92 paired purchase/fallback decision study.

All arms share the V91 X9 core, deterministic decision/language stream and
public evaluation worlds. ``split_*`` expose separate purchase and fallback
readouts; ``split_value`` additionally receives target-only utility regression.
"""

import random

import torch
from torch.nn import functional as F

from anra_v5.elendril.representation import UTF8
from experiments.v9.data import pairs as make_pairs
from experiments.v9.data import training as decision_training
from experiments.v9.evaluation import composition
from experiments.v9.readout import ACTIONS, factor
from experiments.v9.scoring import oracle
from experiments.v91.model import Utility, fields, objective
from experiments.x7.objectives import _encode
from experiments.x9.donors import _class_ce
from experiments.x9.models import build_x9_model
from experiments.x9.objectives import _masked_ce

ARMS = (
    "raw",
    "byte_value",
    "numeric",
    "value",
    "split_ce",
    "split_value",
    "balanced",
    "digits",
    "balanced_digits",
)


class SplitReadout(Utility):
    """Identical numeric inputs, initialization and fee slope to Numeric/Value."""

    def __init__(self, base):
        super().__init__(base, "numeric")


def build(arm: str, scale: str, seed: int) -> torch.nn.Module:
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}")
    torch.manual_seed(seed)
    base = build_x9_model("X9-Metacog", scale=scale, seed=seed)
    if arm.startswith("split_"):
        model = SplitReadout(base)
    else:
        model = Utility(
            base, "numeric" if arm in ("balanced", "digits", "balanced_digits") else arm
        )
    model.v92_tiny = scale.lower() in ("tiny", "canary")
    return model


def _comp(seed, step, balanced=False):
    from experiments.x9.data import canonical_bucket, make_comp_case

    rng = random.Random(f"v92-comp-{seed}-{step}")
    out = []
    # Independent of decision labels. Cycle through 13 residues with a seed offset.
    for _ in range(2048):
        if len(out) == 4:
            break
        row = make_comp_case(
            start=rng.randrange(13),
            ops=rng.choices(("INC", "ADD5", "MUL2", "INV_NEG"), k=rng.randint(1, 5)),
        )
        if (
            balanced
            and int(row["target"].split(":")[-1]) != (4 * step + seed + len(out)) % 13
        ):
            continue
        if canonical_bucket(row["canonical_key"]) == "train":
            out.append(row)
    if len(out) != 4:
        raise ValueError("Insufficient stream support")
    return out


def loss(model, arm: str, seed: int, step: int, batch_size: int):
    """One deterministic mixed objective; ``step`` is zero-based."""
    if arm not in ARMS or step < 0 or batch_size < 1:
        raise ValueError("Invalid arm, step, or batch size")
    voi, _ = decision_training(seed, step, "variable")
    rng = random.Random(f"v92-sample-{seed}-{step}")
    if len(voi) > batch_size:
        voi = rng.sample(voi, batch_size)
    prompts = [r["prompt"] for r in voi]
    y = torch.tensor(
        [ACTIONS.index(r["target"]) for r in voi],
        device=next(model.parameters()).device,
    )
    if arm.startswith("split_"):
        scores = model(prompts)
        purchase = F.binary_cross_entropy_with_logits(scores[:, 0], (y == 0).float())
        fallback = _class_ce(scores[:, 1:], y.clamp_min(1) - 1, reduction="none")
        nonbuy = (y != 0).float()
        decision = purchase + (fallback * nonbuy).sum() / nonbuy.sum().clamp_min(1)
        if arm == "split_value":
            # Values are supervision targets only; inference remains factored logits.
            target = []
            for row in voi:
                p, reward, outside = fields(row["prompt"])
                adv = (2 * p - 1) * reward
                _, fee = factor(row["prompt"])
                target.append(
                    [reward - fee / 100 - max(outside, abs(adv)), outside, adv, -adv]
                )
            target = scores.new_tensor(target)
            decision = decision + 0.5 * F.smooth_l1_loss(scores, target)
    else:
        decision = objective(model, voi)
    comp = _comp(seed, step, arm.startswith("balanced"))
    ids, eligible, pos, attn, _ = _encode(
        comp, max_length=model.max_ctx, device=next(model.parameters()).device
    )
    weights = None
    if arm.endswith("digits"):
        lo, hi = UTF8.encode("09")
        weights = 1.0 + 5.0 * ((ids >= lo) & (ids <= hi)).float()
    language = _masked_ce(
        model.core(ids, pos, attn).float().log_softmax(-1),
        ids,
        eligible,
        token_weights=weights,
    )
    return (decision + language) / 2


def choices(model, arm, prompts):
    logits = [
        row
        for start in range(0, len(prompts), 16)
        for row in model(prompts[start : start + 16]).tolist()
    ]
    if arm.startswith("split_"):
        return [
            0 if x[0] >= 0 else 1 + max(range(3), key=lambda j: x[j + 1])
            for x in logits
        ]
    return [max(range(4), key=x.__getitem__) for x in logits]


def reference(model, arm):
    from gauntlet.v3.benchmarks import (
        build_v3_fresh_decision_panel,
        score_decision_predictions,
    )

    panel = build_v3_fresh_decision_panel(pairs_per_stake=8)

    def predict(rows):
        return [ACTIONS[i] for i in choices(model, arm, [x["prompt"] for x in rows])]

    actions, formats = predict(panel["cases"]), predict(panel["format_cases"])
    scores = score_decision_predictions(
        panel["cases"],
        actions,
        format_cases=panel["format_cases"],
        format_predictions=formats,
    )
    return {
        "benchmark_digest": panel["digest"],
        "actions": actions,
        "format_actions": formats,
        "scores_by_split": scores["by_split"],
        "scores_by_stake": scores["by_stake"],
    }


@torch.inference_mode()
def evaluate(model, arm: str, seed: int):
    """Score fresh confirmation worlds; return public prompts/actions for replay."""
    model.eval()
    results = {}
    per_parent = {}
    tiny = bool(getattr(model, "v92_tiny", False))
    for split in ("validation", "confirm"):
        for fresh in (False, True):
            worlds = make_pairs(split, fresh, 1 if tiny else 48, 91000 + seed)
            prompts = [r["prompt"] for pair in worlds for r in pair["cases"]]
            values = [[v[a] for a in ACTIONS] for v in map(oracle, prompts)]
            act = choices(model, arm, prompts)
            gold = [max(range(4), key=x.__getitem__) for x in values]
            regrets = [max(v) - v[a] for a, v in zip(act, values)]
            purchase_loss = [
                max(v) - max(v[1:])
                if a != 0 and g == 0
                else (max(v) - v[0] if a == 0 and g != 0 else 0.0)
                for a, g, v in zip(act, gold, values)
            ]
            fallback_loss = [
                max(v[1:]) - v[a] if a != 0 else 0.0 for a, v in zip(act, values)
            ]
            key = f"{split}_{'fresh' if fresh else 'seen'}"
            count = len(prompts)
            results[key] = {
                "score": 1 - sum(regrets) / max(1, count) / 400,
                "n": count,
                "accuracy": sum(a == g for a, g in zip(act, gold)) / max(1, count),
                "regret_cents": sum(regrets) / max(1, count),
                "purchase_regret_cents": sum(purchase_loss) / max(1, count),
                "fallback_regret_cents": sum(fallback_loss) / max(1, count),
                "prompts": prompts,
                "actions": act,
            }
            for i, pair in enumerate(worlds):
                ix = [2 * i, 2 * i + 1]
                per_parent[f"{key}:{pair['parent']}"] = {
                    "family": pair["family"],
                    "accuracy": sum(act[j] == gold[j] for j in ix) / 2,
                    "regret_cents": sum(regrets[j] for j in ix) / 2,
                    "purchase_regret_cents": sum(purchase_loss[j] for j in ix) / 2,
                    "fallback_regret_cents": sum(fallback_loss[j] for j in ix) / 2,
                }
    # Primary score is the untouched fresh confirmation slice.
    score = results["confirm_fresh"]["score"]
    return {
        "score": float(score),
        "gauntlet": results,
        "gauntlet_v3": reference(model, arm),
        "per_parent": per_parent,
        "composition": composition(model, tiny=tiny),
        "seed": seed,
        "arm": arm,
        "decision_batch_size": 8,
        "composition_batch_size": 4,
    }
