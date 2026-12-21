"""V94 dense operator retention: order and rehearsal factorial."""

import random

import torch

from experiments.v9.data import training
from experiments.v9.readout import ACTIONS
from experiments.v92 import decision
from experiments.v94 import operators, parents
from experiments.x9.donors import _class_ce
from experiments.x9.objectives import build_x9_optimizer


def variants():
    return [
        f"{order}_op{op}_decision{dec}"
        for order in ("ab", "ba")
        for op in (0, 1, 2)
        for dec in (0, 1, 2)
    ]


def _parts(variant):
    if variant not in variants():
        raise ValueError(variant)
    order, op, dec = variant.split("_")
    return order, int(op[-1]), int(dec[-1])


def build(variant, seed, device, tiny):
    _parts(variant)
    model = operators.build("dense", "tiny" if tiny else "S20", seed)
    if not tiny:
        model.base.load_state_dict(
            parents.load(f"mix-S20-byte_value_combo-{seed}"), strict=True
        )
    model.to(device)
    return model, build_x9_optimizer(model, optimizer_name="adamw", lr=1e-4)


def loss(model, variant, seed, step, tiny):
    order, replay_op, replay_decision = _parts(variant)
    boundary = 4 if tiny else 2048
    if not 0 <= step < 2 * boundary:
        raise ValueError(step)
    phase = int(step >= boundary)
    source_phase = phase if order == "ab" else 1 - phase
    local = step % boundary
    source_step = source_phase * boundary + local
    batch_size = 2 if tiny else 8
    value = operators.loss(model, "dense", seed, source_step, batch_size, boundary)
    if phase:
        old_phase = 0 if order == "ab" else 1
        aux_phase = old_phase if replay_op else source_phase
        if replay_op == 2:
            index, word = operators.schedule(seed, "dense", boundary, aux_phase)[local]
            xs = list(range(16))
            random.Random(f"states/{seed}/{bool(aux_phase)}/{index}").shuffle(xs)
            xs = xs[:batch_size]
            rows = model.trace(xs, word, model.prepare(), full=True)
            terms = []
            for i, row in enumerate(rows):
                targets = model.state_permutation[
                    [operators.truth(word[: i + 1])[x] for x in xs]
                ]
                targets = (targets + 1) % 16
                terms.append(_class_ce(row.clamp_min(1e-25).log(), targets))
            old = torch.stack(terms).mean()
        else:
            old = operators.loss(
                model, "dense", seed, aux_phase * boundary + local, batch_size, boundary
            )
        cases, _ = training(seed, step, "variable")
        if len(cases) > batch_size:
            cases = random.Random(f"v95-rehearsal-{seed}-{step}").sample(
                cases, batch_size
            )
        # Both control arms use the same inputs and cost; labels are deterministically wrong.
        scores = model.base([r["prompt"] for r in cases])
        labels = scores.new_tensor(
            [ACTIONS.index(r["target"]) for r in cases], dtype=torch.long
        )
        if replay_decision == 2:
            labels = (labels + 1) % len(ACTIONS)
        rehearsal = _class_ce(scores, labels)
        if replay_decision == 0:
            rehearsal = rehearsal.detach() * 0
        value = (value + old + rehearsal) / 3
    return value


def evaluate(model, variant, seed, tiny):
    _parts(variant)
    return operators.evaluate(model, "dense", seed, tiny)


def probe(model, variant, seed, tiny):
    _parts(variant)
    model.eval()
    with torch.no_grad():
        return _reference(model.base, tiny)


def _reference(base, tiny):
    if not tiny:
        return decision.reference(base, "byte_value")
    from gauntlet.v3.benchmarks import (
        build_v3_fresh_decision_panel,
        score_decision_predictions,
    )

    panel = build_v3_fresh_decision_panel(pairs_per_stake=1)

    def predict(rows):
        return [
            ACTIONS[i]
            for i in decision.choices(base, "byte_value", [x["prompt"] for x in rows])
        ]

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


def restore_probe(model, boundary_state_dict, seed, tiny):
    """Compare endpoint decision scores after temporary boundary component swaps."""
    if not hasattr(model.base, "actions"):
        raise ValueError("Decision local readout base.actions is absent")
    current = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if set(current) != set(boundary_state_dict):
        raise ValueError("Boundary state does not match model")
    prior_mode = model.training
    results = {}
    try:
        model.eval()
        for name, prefixes in {
            "endpoint": (),
            "local": ("base.actions.",),
            "shared": ("base.core.",),
            "joint": ("base.actions.", "base.core."),
            "maps": ("maps.",),
            "projection": ("to_map.",),
            "operator_joint": ("maps.", "to_map."),
        }.items():
            state = {
                k: boundary_state_dict[k] if k.startswith(prefixes) else v
                for k, v in current.items()
            }
            model.load_state_dict(state, strict=True)
            with torch.no_grad():
                results[name] = {
                    "decision": _reference(model.base, tiny),
                    "operator": operators.evaluate(model, "dense", seed, tiny),
                    "readouts": _operator_readouts(model, seed),
                }
        # Permute learned local maps without changing the checkpoint.
        state = dict(current)
        keys = ["maps.0", "maps.1", "maps.2"]
        for i, key in enumerate(keys):
            state[key] = current[keys[(i + 1) % len(keys)]]
        model.load_state_dict(state, strict=True)
        with torch.no_grad():
            results["sham"] = {
                "operator": operators.evaluate(model, "dense", seed, tiny),
                "readouts": _operator_readouts(model, seed),
            }
    finally:
        model.load_state_dict(current, strict=True)
        model.train(prior_mode)
    return results


def _operator_readouts(model, seed):
    """Evaluate component-isolated transition matrices with soft and discrete propagation."""
    h = model.contextual(["apply " + op for op in model.symbols])
    local = torch.stack(list(model.maps))
    projected = model.to_map(h).reshape(3, 16, 16)
    xs = list(range(16))
    output = {}
    for name, logits in {
        "local_only": local,
        "projection_only": projected,
        "combined": local + projected,
    }.items():
        maps = logits.softmax(-1)
        soft_ok = hard_ok = count = 0
        for word in (*operators.A, *operators.B, *operators.PANELS["cross"]):
            soft = model.initial(xs)
            hard = soft
            for op in word:
                matrix = maps["GTU".index(op)]
                soft = soft @ matrix
                hard = torch.nn.functional.one_hot((hard @ matrix).argmax(-1), 16).to(
                    soft.dtype
                )
            target = model.state_permutation[[operators.truth(word)[x] for x in xs]]
            soft_ok += int((soft.argmax(-1) == target).sum())
            hard_ok += int((hard.argmax(-1) == target).sum())
            count += len(xs)
        output[name] = {
            "count": count,
            "soft_correct": soft_ok,
            "discrete_correct": hard_ok,
        }
    return output


def replay_decision(result, tiny):
    from gauntlet.v3.benchmarks import (
        build_v3_fresh_decision_panel,
        score_decision_predictions,
    )

    panel = build_v3_fresh_decision_panel(pairs_per_stake=1 if tiny else 8)
    if result["benchmark_digest"] != panel["digest"]:
        raise ValueError("Decision panel mismatch")
    scores = score_decision_predictions(
        panel["cases"],
        result["actions"],
        format_cases=panel["format_cases"],
        format_predictions=result["format_actions"],
    )
    for label in ("by_split", "by_stake"):
        if result["scores_" + label] != scores[label]:
            raise ValueError("Decision replay mismatch")
    return scores["by_split"]
