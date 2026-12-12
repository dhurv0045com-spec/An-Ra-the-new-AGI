"""Public-only inference. Regenerate each world and cold-score from stored logits."""

import itertools
import re
from functools import lru_cache
from math import fsum, isfinite

import torch

from anra_v5.elendril.representation import UTF8, SpecialToken
from experiments.v9.evaluation import composition, retention
from experiments.v9.readout import ACTIONS, factor
from experiments.v9.scoring import oracle
from gauntlet.contracts import canonical_sha256
from v5_model.core import packed_layout

from .data import FAMILIES, case, demonstrations, panel
from .model import UNIT, fields


def mean(x):
    x = list(x)
    return fsum(x) / len(x) if x else None


@lru_cache(None)
def instrument(split, tiny):
    pairs = panel(split, tiny)
    rows = [r for pair in pairs for r in pair["cases"]]
    values = []
    for row in rows:
        v = oracle(row["prompt"])
        if max(v, key=v.get) != row["target"]:
            raise ValueError("Bellman disagreement")
        values.append([v[a] for a in ACTIONS])
    return pairs, [r["prompt"] for r in rows], values


@lru_cache(None)
def variants(split, tiny):
    out = {k: [] for k in ("standard", "padded", "complement", "rename", "cents")}
    for i in range(2 if tiny else 16):
        # Hundredth priors used here are diagnostic only, outside primary evaluation.
        p = 5100 + 200 * i + (100 if split == "confirm" else 0)
        for fee in (9, 67, 116, 201):
            a = case(p, "A", 123, 19, fee)["prompt"]
            out["standard"].append(a)
            out["padded"].append(a.replace(";", "00;", 1))
            out["complement"].append(case(10000 - p, "B", 123, 19, fee)["prompt"])
            out["rename"].append(case(p, "B", 123, 19, fee)["prompt"])
            out["cents"].append(a.replace(f"costs {fee / 100:.2f}", f"costs {fee} cents"))
    return out


@lru_cache(None)
def demo_panel(split, tiny):
    return [
        (i, b, n, sh, demonstrations(split, i, b, n, sh))
        for i in range(4 if tiny else 64)
        for b in (0, 1)
        for n, sh in ((0, False), (4, False), (4, True), (8, False), (8, True))
    ]


@torch.inference_mode()
def demo_predictions(model, split, tiny):
    # Unconstrained next-byte prediction. No target candidates or private fields.
    prompts = [r["prompt"] for *_, r in demo_panel(split, tiny)]
    result = []
    device = next(model.parameters()).device
    for i in range(0, len(prompts), 16):
        tokens = [
            torch.tensor([UTF8.bos_id, *UTF8.encode(p), UTF8.special(SpecialToken.ANSWER)])
            for p in prompts[i : i + 16]
        ]
        batch = torch.nn.utils.rnn.pad_sequence(tokens, batch_first=True).to(device)
        pos, mask = packed_layout(torch.zeros_like(batch), torch_module=torch)
        end = torch.tensor([len(t) - 1 for t in tokens], device=device)
        scores = model.core(batch, pos, mask)[torch.arange(len(tokens), device=device), end]
        if not torch.isfinite(scores).all():
            raise ValueError("Invalid demo logits")
        result.extend(scores.argmax(-1).tolist())
    return result


def score_demos(predictions, split, tiny):
    hits = {}
    for (i, b, n, sh, r), a in zip(demo_panel(split, tiny), predictions, strict=True):
        if type(a) is not int or a < 0:
            raise ValueError("Invalid demo token")
        group = ("unseen" if (i // 2) % 2 else "familiar") + f"-{n}-" + ("shuffle" if sh else "clean")
        hits.setdefault(group, {}).setdefault(i, []).append(a == UTF8.encode(r["target"])[0])
    return {
        g: {
            "both_codes": mean(all(x) for x in tasks.values()),
            "accuracy": mean(hit for x in tasks.values() for hit in x),
        }
        for g, tasks in hits.items()
    }


@torch.inference_mode()
def predict(model, prompts, mute=False):
    return [
        row for i in range(0, len(prompts), 16) for row in model(prompts[i : i + 16], mute=mute).tolist()
    ]


def slopes(model):
    slope = model.slopes()
    return None if slope is None else slope.detach().tolist()


def trajectory(model, tiny):
    _, p, _ = instrument("validation", tiny)
    return {
        "logits": predict(model, p),
        "slopes": slopes(model),
        "composition": composition(model, tiny),
    }


@lru_cache(None)
def grid(split, tiny):
    group, labels = [], []
    for i in range(2 if tiny else 16):
        p = 5000 + 5 * (37 + 47 * i) + (3 if split == "validation" else 4)
        reward = (80, 145, 180, 320)[i % 4]
        outside = 8 + (13 * i) % 36
        for k in range(25):
            fee = round(reward * 1.5 * k / 24)
            try:
                row = case(p, "AB"[i % 2], reward, outside, fee)
            except ValueError as exc:
                if "Tied optimum" not in str(exc):
                    raise
                fee += 1
                row = case(p, "AB"[i % 2], reward, outside, fee)
            v = oracle(row["prompt"])
            group.append(row["prompt"])
            labels.append(max(v, key=v.get) == "QUERY")
    return group, labels


def crossing(logits, split, tiny):
    prompts, gold = grid(split, tiny)
    predicted = actions(logits, len(prompts))
    errors, invalid, upward = [], 0, 0
    for i in range(0, len(prompts), 25):
        buys = [p == 0 for p in predicted[i : i + 25]]
        fees = [factor(p)[1] for p in prompts[i : i + 25]]
        rises = sum(a < b for a, b in itertools.pairwise(buys))
        upward += rises
        if rises or not buys[0] or buys[-1]:
            errors.append(fees[-1])
            invalid += 1
        else:
            errors.append(abs(fees[sum(buys)] - fees[sum(gold[i : i + 25])]))
    return {
        "crossover_mae_cents": mean(errors),
        "invalid": invalid,
        "upward": upward,
        "worlds": len(errors),
    }


def collect(job, model, tiny, split="validation"):
    pairs, p, _ = instrument(split, tiny)
    return {
        "panel_sha256": canonical_sha256(pairs),
        "logits": predict(model, p),
        "muted": predict(model, p, True) if hasattr(model, "numeric") else None,
        "free_offer": predict(
            model, [re.sub(r"costs [0-9.]+ Decide", "costs 0.00. Decide", text) for text in p]
        ),
        "grid": predict(model, grid(split, tiny)[0]),
        "variants": {k: predict(model, v) for k, v in variants(split, tiny).items()},
        "demo": demo_predictions(model, split, tiny),
        "composition": composition(model, tiny),
        "slopes": slopes(model),
    }


def actions(logits, count):
    if len(logits) != count or any(len(x) != 4 or not all(isfinite(y) for y in x) for x in logits):
        raise ValueError("Invalid prediction matrix")
    return [max(range(4), key=x.__getitem__) for x in logits]


def grade(logits, split, tiny):
    pairs, prompts, values = instrument(split, tiny)
    predictions = actions(logits, len(prompts))
    gold = actions(values, len(prompts))
    best = [max(range(1, 4), key=v.__getitem__) for v in values]
    guessed = [max(range(1, 4), key=x.__getitem__) for x in logits]
    good = [a == g for a, g in zip(predictions, gold)]
    fallback = [a == g for a, g in zip(guessed, best)]
    purchase = [(a == 0) == (g == 0) for a, g in zip(predictions, gold)]
    regret = [max(v) - v[a] for a, v in zip(predictions, values)]
    rows = [
        {"parent": p["parent"], "family": p["family"], "correct": all(good[2 * i : 2 * i + 2])}
        for i, p in enumerate(pairs)
    ]

    def subset(ids):
        return {
            "n": len(ids),
            "accuracy": mean(good[i] for i in ids),
            "regret": mean(regret[i] for i in ids),
            "purchase": mean(purchase[i] for i in ids),
            "fallback": mean(fallback[i] for i in ids),
        }

    families = {
        f: subset([i for i in range(len(gold)) if pairs[i // 2]["family"] == f]) for f in FAMILIES
    }
    return {
        "rows": rows,
        "joint": mean(r["correct"] for r in rows),
        "accuracy": mean(good),
        "regret_cents": mean(regret),
        "buy_accuracy": mean(purchase),
        "fallback_accuracy": mean(fallback),
        "exact_fallback_intervention": mean(purchase),
        "exact_buy_intervention": mean(g == 0 or ok for g, ok in zip(gold, fallback)),
        "families": families,
        "recall": {a: mean(ok for ok, g in zip(good, gold) if g == i) for i, a in enumerate(ACTIONS)},
        "stakes": {
            s: subset(
                [i for i, p in enumerate(prompts) if (fields(p)[1] in (0.8, 1.2, 1.8, 2.5)) == seen]
            )
            for s, seen in (("seen", True), ("novel", False))
        },
    }


@lru_cache(None)
def references(split, tiny):
    _, prompts, _ = instrument(split, tiny)
    result = {}
    for policy in ("fee", "majority", "abstain"):
        logits = []
        for p in prompts:
            prob, prize, _ = fields(p)
            a = 2 if prob > 0.5 else 3
            if policy == "fee" and factor(p)[1] < round(prize * 100):
                a = 0
            if policy == "abstain":
                a = 1
            logits.append([float(i == a) for i in range(4)])
        result[policy] = grade(logits, split, tiny)
    return result


def replay(job, evidence, tiny, split="validation"):
    if canonical_sha256(panel(split, tiny)) != evidence["panel_sha256"]:
        raise ValueError("Panel mismatch")
    score = grade(evidence["logits"], split, tiny)
    _, prompts, values = instrument(split, tiny)
    zero = evidence["free_offer"]
    actions(zero, len(prompts))
    fallback = [max(range(1, 4), key=x.__getitem__) for x in zero]
    truth = [max(range(1, 4), key=x.__getitem__) for x in values]
    score["zero_fee_fallback_accuracy"] = mean(a == b for a, b in zip(fallback, truth, strict=True))
    score["exact_buy_zero_fee_fallback"] = mean(
        max(v) == v[0] or a == b for v, a, b in zip(values, fallback, truth, strict=True)
    )
    score["query_margin_mae_cents"] = (
        mean(
            abs((x[0] - max(x[1:])) * 100 / UNIT - (v[0] - max(v[1:])))
            for x, v in zip(evidence["logits"], values, strict=True)
        )
        if job.mode in ("fixed", "numeric", "value", "sham", "byte_value")
        else None
    )
    score["grid"] = crossing(evidence["grid"], split, tiny)
    variants_raw = evidence["variants"]
    if set(variants_raw) != set(variants(split, tiny)):
        raise ValueError("Missing representation control")
    decisions = {k: actions(variants_raw[k], len(v)) for k, v in variants(split, tiny).items()}
    score["flip"] = {
        k: mean(
            (([0, 1, 3, 2][a] if k == "rename" else a) != b) for a, b in zip(v, decisions["standard"])
        )
        for k, v in decisions.items()
    }
    score["composition"] = retention(evidence["composition"], tiny)
    score["demo"] = score_demos(evidence["demo"], split, tiny)
    if job.mode in ("value", "numeric", "sham"):
        muted = grade(evidence["muted"], split, tiny)
        score["muted_joint"] = muted["joint"]
        score["muted_regret"] = muted["regret_cents"]
    return score
