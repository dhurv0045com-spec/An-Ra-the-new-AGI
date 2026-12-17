"""V9.4 Byte Value scaling, balance, digit, init and gradient ablations."""

from __future__ import annotations

import itertools
import math
import random
from collections import Counter
from functools import lru_cache

import torch

from anra_v5.elendril.representation import UTF8
from experiments.v9.data import pairs as make_pairs
from experiments.v9.data import training as decision_training
from experiments.v9.readout import ACTIONS, factor
from experiments.v9.scoring import oracle
from experiments.v91.model import Utility, objective
from experiments.x7.objectives import _encode
from experiments.x9.data import canonical_bucket, make_comp_case
from experiments.x9.models import build_x9_model
from experiments.x9.objectives import _masked_ce

ARMS = ("base", "balance", "digits", "combo", "cosine", "init")


def _base_arm(arm: str) -> str:
    if arm not in ARMS:
        raise ValueError(f"Unknown V9.4 arm {arm!r}")
    return "byte_value"


def build(arm: str, scale: str, seed: int) -> torch.nn.Module:
    base = _base_arm(arm)
    torch.manual_seed(seed)
    core = build_x9_model("X9-Metacog", scale=scale, seed=seed)
    if arm == "init":
        with torch.no_grad():
            for b in core.core.blocks:
                for layer in (b.attention.output, b.down):
                    layer.weight.mul_((2 * len(core.core.blocks)) ** -0.5)
    if arm == "cosine":
        for b in core.core.blocks:
            a = b.attention
            for q in (a.query_scale, a.key_scale):
                q.requires_grad_(False)
                q.fill_((96 / q.shape[-1]) ** 0.25)
    model = Utility(core, base)
    model.v93_tiny = scale.lower() in ("tiny", "canary")
    return model


def _sequence_stream(seed: int, step: int):
    """Common viable operation sequences; treatment only chooses starting residues."""
    rng = random.Random(f"v93-sequence-{seed}-{step}")
    sequences = []
    for i in range(4):
        wanted = (seed + 4 * step + i) % 13
        for _ in range(4096):
            ops = rng.choices(("INC", "ADD5", "MUL2", "INV_NEG"), k=rng.randint(1, 5))
            for start in range(13):
                row = make_comp_case(start=start, ops=ops)
                if (
                    canonical_bucket(row["canonical_key"]) == "train"
                    and int(row["target"].split(":")[-1]) == wanted
                ):
                    sequences.append(ops)
                    break
            if len(sequences) == i + 1:
                break
        else:
            raise ValueError(
                f"No viable common operation sequence for residue {wanted}"
            )
    return sequences


def _comp(seed: int, step: int, balanced: bool = False):
    rng = random.Random(f"v93-start-{seed}-{step}")
    out = []
    common_sequences = _sequence_stream(seed, step)
    for i in range(4):
        wanted = (seed + 4 * step + i) % 13
        ops = common_sequences[i]
        if balanced:
            row = next(
                (
                    make_comp_case(start=s, ops=ops)
                    for s in range(13)
                    if canonical_bucket(
                        make_comp_case(start=s, ops=ops)["canonical_key"]
                    )
                    == "train"
                    and int(make_comp_case(start=s, ops=ops)["target"].split(":")[-1])
                    == wanted
                ),
                None,
            )
            if row is None:
                raise ValueError(
                    f"No training-partition composition case for residue {wanted}"
                )
            out.append(row)
            continue
        starts = list(range(13))
        rng.shuffle(starts)
        candidates = [make_comp_case(start=s, ops=ops) for s in starts]
        candidates = [
            r for r in candidates if canonical_bucket(r["canonical_key"]) == "train"
        ]
        if not candidates:
            raise ValueError("No common operation sequence start in training split")
        out.append(candidates[0])
    return out


def loss(model, arm: str, seed: int, step: int, batch_size: int):
    """Return a scalar training loss; step is the zero-based microbatch index."""
    _base_arm(arm)
    if step < 0 or batch_size < 1:
        raise ValueError("Invalid step or batch size")
    voi, _ = decision_training(seed, step, "variable")
    rng = random.Random(f"v93-decision-sample-{seed}-{step}")
    if len(voi) > batch_size:
        voi = rng.sample(voi, batch_size)
    decision = objective(model, voi)
    combo = arm in ("digits", "combo", "cosine", "init")
    comp = _comp(seed, step, balanced=arm in ("balance", "combo", "cosine", "init"))
    ids, eligible, pos, attn, _ = _encode(
        comp, max_length=model.max_ctx, device=next(model.parameters()).device
    )
    weights = None
    if combo:
        lo, hi = UTF8.encode("09")
        if arm in ("digits", "combo", "cosine", "init"):
            weights = 1.0 + 5.0 * ((ids >= lo) & (ids <= hi)).float()
    language = _masked_ce(
        model.core(ids, pos, attn).float().log_softmax(-1),
        ids,
        eligible,
        token_weights=weights,
    )
    model.exposure = (
        int((ids != UTF8.pad_id).sum())
        + sum(len(factor(x["prompt"])[0].encode()) + 2 for x in voi),
        int(eligible.sum()),
        len(voi),
    )
    return (decision + language) / 2


@lru_cache(maxsize=12)
def _depth_panel(seed: int, per_depth: int = 128):
    """Unseen, disjoint Mod13 cases stratified across operation depths 1–5."""
    rng = random.Random(f"v93-heldout-depth-{seed}")
    cases = []
    used = set()
    from experiments.x9.data import build_x9_eval_panels

    reserved = {
        r["canonical_key"]
        for r in build_x9_eval_panels(per_panel=64, seed=58317)["dev_comp"]
    }
    choices = {}
    for depth in range(1, 6):
        pool = []
        for ops in itertools.product(("INC", "ADD5", "MUL2", "INV_NEG"), repeat=depth):
            for start in range(13):
                row = make_comp_case(start=start, ops=ops)
                key = row["canonical_key"]
                if (
                    key not in reserved
                    and key not in used
                    and canonical_bucket(key) != "train"
                ):
                    used.add(key)
                    pool.append(row)
        rng.shuffle(pool)
        choices[depth] = pool
    count = per_depth
    if count == 128 and [min(len(p), count) for p in choices.values()] != [
        11,
        45,
        128,
        128,
        128,
    ]:
        raise ValueError("Unexpected Mod13 population")
    if count != 128 and any(len(pool) < count for pool in choices.values()):
        raise ValueError("Insufficient composition support")
    if count < 1:
        raise ValueError("Insufficient held-out support for a depth-balanced panel")
    for depth in range(1, 6):
        cases.extend(choices[depth][:count])
    for depth in (6, 8, 10):
        while sum(x["depth"] == depth for x in cases) < min(count, 96):
            r = make_comp_case(
                start=rng.randrange(13),
                ops=rng.choices(("INC", "ADD5", "MUL2", "INV_NEG"), k=depth),
            )
            if r["canonical_key"] not in used:
                used.add(r["canonical_key"])
                cases.append(r)
    return cases


def _decision_cases(seed: int, tiny: bool):
    worlds = make_pairs("confirm", True, 1 if tiny else 48, 193000 + seed)
    for parent in worlds:
        for case in parent["cases"]:
            case["world"] = list(case["world"])
    return worlds


def exposure(seed: int, step: int, arm: str) -> tuple[int, int]:
    _base_arm(arm)
    voi, _ = decision_training(seed, step, "variable")
    comp = _comp(seed, step, balanced=arm in ("balance", "combo", "cosine", "init"))
    ids, eligible, *_ = _encode(comp, max_length=256, device="cpu")

    decision_tokens = sum(len(factor(x["prompt"])[0].encode()) + 2 for x in voi)
    targets = len(voi)
    return int(decision_tokens + (ids != UTF8.pad_id).sum()), int(
        targets + eligible.sum().item()
    )


@torch.inference_mode()
def evaluate(model, arm: str, seed: int):
    """Return replayable actual actions/logits, composition outputs, and Gauntlet regression."""
    _base_arm(arm)
    model.eval()
    tiny = bool(getattr(model, "v93_tiny", False))
    worlds = _decision_cases(seed, tiny)
    prompts = [case["prompt"] for world in worlds for case in world["cases"]]
    logits = torch.cat(
        [model(prompts[i : i + 16]).detach().cpu() for i in range(0, len(prompts), 16)]
    ).tolist()
    actions = [max(range(4), key=row.__getitem__) for row in logits]
    comp = _depth_panel(seed, 2 if tiny else 128)
    predictions = []
    device = next(model.parameters()).device
    from anra_v5.elendril.representation import SpecialToken
    from v5_model.core import packed_layout

    for i in range(0, len(comp), 8):
        group = comp[i : i + 8]
        seqs = [
            [UTF8.bos_id, *UTF8.encode(r["prompt"]), UTF8.special(SpecialToken.ANSWER)]
            for r in group
        ]
        starts = [len(x) for x in seqs]
        for _ in range(12):
            tokens = torch.nn.utils.rnn.pad_sequence(
                [torch.tensor(x) for x in seqs], batch_first=True
            ).to(device)
            pos, mask = packed_layout(torch.zeros_like(tokens), torch_module=torch)
            out = model.core(tokens, pos, mask)
            ends = torch.tensor([len(x) - 1 for x in seqs], device=device)
            next_ids = (
                out[torch.arange(len(seqs), device=device), ends].argmax(-1).tolist()
            )
            for row, token in zip(seqs, next_ids, strict=True):
                if row[-1] != UTF8.eos_id:
                    row.append(token)
            if all(row[-1] == UTF8.eos_id for row in seqs):
                break
        predictions.extend(
            [row[start:] for row, start in zip(seqs, starts, strict=True)]
        )

    # Native shared public regression on the common v3 fresh-decision panel.
    from gauntlet.v3.benchmarks import build_v3_fresh_decision_panel

    panel = build_v3_fresh_decision_panel(pairs_per_stake=2)
    from anra_v5.planthir.gauntlet_bridge import GauntletBridge
    from gauntlet.v3.benchmarks import score_decision_predictions

    def predict(rows):
        ps = [x["prompt"] for x in rows]
        return [
            ACTIONS[i]
            for i in torch.cat(
                [model(ps[i : i + 16]).argmax(-1).cpu() for i in range(0, len(ps), 16)]
            ).tolist()
        ]

    public_actions, public_format_actions = (
        predict(panel["cases"]),
        predict(panel["format_cases"]),
    )
    public_scores = score_decision_predictions(
        panel["cases"],
        public_actions,
        format_cases=panel["format_cases"],
        format_predictions=public_format_actions,
    )
    public_receipt = {
        "benchmark_digest": panel["digest"],
        "actions": public_actions,
        "format_actions": public_format_actions,
        "scores_by_split": public_scores["by_split"],
        "scores_by_stake": public_scores["by_stake"],
    }
    GauntletBridge.verify_decision_receipt(public_receipt, pairs_per_stake=2)
    return {
        "schema": "v94.mix.result.v1",
        "arm": arm,
        "seed": seed,
        "decision": {"worlds": worlds, "logits": logits, "actions": actions},
        "composition_panel": comp,
        "composition_tokens": predictions,
        "public_regression": public_receipt,
    }


def replay(result) -> dict[str, float]:
    """Cold score stored outputs against public prompts and independent oracles."""
    if result.get("schema") != "v94.mix.result.v1":
        raise ValueError("Unknown V9.4 result schema")
    worlds = result["decision"]["worlds"]
    tiny = len(worlds) == 4
    if worlds != _decision_cases(result["seed"], tiny):
        raise ValueError("Decision panel does not match regenerated seed panel")
    prompts = [case["prompt"] for world in worlds for case in world["cases"]]
    actions = result["decision"]["actions"]
    logits = result["decision"]["logits"]
    if len(prompts) != len(actions) or len(actions) != len(logits):
        raise ValueError("Decision replay length mismatch")
    if any(len(row) != 4 or not all(map(math.isfinite, row)) for row in logits):
        raise ValueError("Invalid decision logits")
    if any(
        max(range(4), key=row.__getitem__) != action
        for row, action in zip(logits, actions, strict=True)
    ):
        raise ValueError("Recorded actions do not match logits")
    gold_values = [[v[a] for a in ACTIONS] for v in map(oracle, prompts)]
    gold = [max(range(4), key=row.__getitem__) for row in gold_values]
    regret = [max(v) - v[a] for v, a in zip(gold_values, actions, strict=True)]
    joint_hits = sum(
        all(actions[2 * i + j] == gold[2 * i + j] for j in range(2))
        for i in range(len(worlds))
    )
    cp, ct = result["composition_panel"], result["composition_tokens"]
    if cp != _depth_panel(result["seed"], 2 if tiny else 128):
        raise ValueError("Composition panel does not match regenerated held-out panel")
    counts = {depth: sum(r["depth"] == depth for r in cp) for depth in range(1, 6)}
    if len(cp) != len(ct) or not all(counts.values()):
        raise ValueError("Composition panel/prediction mismatch")
    if any(
        not isinstance(seq, list)
        or not 1 <= len(seq) <= 12
        or any(type(t) is not int or t < 0 for t in seq)
        for seq in ct
    ):
        raise ValueError("Invalid composition output")
    correct = [
        pred == [*UTF8.encode(row["target"]), UTF8.eos_id]
        for row, pred in zip(cp, ct, strict=True)
    ]
    depth_scores = {
        str(depth): sum(
            ok for row, ok in zip(cp, correct, strict=True) if row["depth"] == depth
        )
        / sum(row["depth"] == depth for row in cp)
        for depth in (1, 2, 3, 4, 5, 6, 8, 10)
    }
    modal = max(Counter(tuple(tokens) for tokens in ct).values()) / len(cp)
    from anra_v5.planthir.gauntlet_bridge import GauntletBridge

    bridge = result["public_regression"]
    GauntletBridge.verify_decision_receipt(bridge, pairs_per_stake=2)
    return {
        "composition": sum(depth_scores[str(i)] for i in range(1, 6)) / 5,
        "long": sum(depth_scores[str(i)] for i in (6, 8, 10)) / 3,
        "composition_micro": sum(correct) / len(correct),
        "composition_concentration": modal,
        "composition_well_formed": sum(
            tuple(seq)
            in {(*UTF8.encode(f"ANSWER:{i}"), UTF8.eos_id) for i in range(13)}
            for seq in ct
        )
        / len(ct),
        "composition_gold_mode": max(Counter(row["target"] for row in cp).values())
        / len(cp),
        "composition_depth_1": depth_scores.get("1", 0.0),
        "composition_depth_2": depth_scores.get("2", 0.0),
        "composition_depth_3": depth_scores.get("3", 0.0),
        "composition_depth_4": depth_scores.get("4", 0.0),
        "composition_depth_5": depth_scores.get("5", 0.0),
        **{f"composition_depth_{i}": depth_scores[str(i)] for i in (6, 8, 10)},
        "regret": math.fsum(regret) / len(regret),
        "joint": joint_hits / len(worlds),
        "accuracy": sum(a == b for a, b in zip(actions, gold, strict=True)) / len(gold),
    }
