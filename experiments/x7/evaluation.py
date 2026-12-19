"""X7 paired endpoint and five genuinely distinct learning-mode measurements."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn

from experiments.x6.eval import evaluate_x6_policy_cases, is_x6_case_exact
from experiments.x6.objectives import prepack_x6_batches, compute_x6_objective_losses
from experiments.x6.tasks import build_x6_split, make_case, render_latent_to_case
from .tasks import (
    X7_22_FAMILIES,
    build_x7_paired_panel,
    analyze_x7_failures,
    audit_x7_split_independence,
)


def _acc(rows: Sequence[Mapping[str, Any]]) -> float | None:
    return sum(int(bool(r["correct"])) for r in rows) / len(rows) if rows else None


def _prompt_at(case: Mapping[str, Any], renderer_id: int) -> str:
    if int(renderer_id) == int(case.get("renderer_id", renderer_id)):
        return str(case["prompt"])
    rendered = render_latent_to_case(
        case["latent_world"],
        case_id=str(case["case_id"]),
        split=str(case["split"]),
        motif_id=int(case["motif_id"]),
        instance_index=int(case["instance_index"]),
        rng_namespace=str(case["rng_namespace"]),
        renderer_id=int(renderer_id),
        pair_group_id=str(case["pair_group_id"]),
        pair_relation=str(case["pair_relation"]),
        entity_bijection=case["entity_map"]["forward"],
        inverse_bijection=case["entity_map"]["inverse"],
    )
    return str(rendered["prompt"])


def _demo_case(case: Mapping[str, Any], count: int) -> dict[str, Any]:
    """Re-render an induction case after deleting public demonstrations, retaining query/gold."""
    c = deepcopy(dict(case))
    latent = deepcopy(c["latent_world"])
    if (
        str(latent.get("family", c.get("family"))) == "C01_NOVEL_OP_INDUCTION"
        and "demos" in latent
    ):
        latent["demos"] = list(latent["demos"][: max(0, int(count))])
        return render_latent_to_case(
            latent,
            case_id=str(c["case_id"]),
            split=str(c["split"]),
            motif_id=int(c["motif_id"]),
            instance_index=int(c["instance_index"]),
            rng_namespace=str(c["rng_namespace"]),
            renderer_id=int(c["renderer_id"]),
            pair_group_id=str(c["pair_group_id"]),
            pair_relation=str(c["pair_relation"]),
            entity_bijection=c["entity_map"]["forward"],
            inverse_bijection=c["entity_map"]["inverse"],
        )
    return c


def _icl_panel(seed: int, n: int, demo_count: int) -> list[dict[str, Any]]:
    """Fresh public modular-rule demonstrations with query-disjoint instances."""
    import random

    # Distinct functions over F17, with no duplicate parameterizations.
    def rule(h, x, y):
        op, a, b = h
        return ((a * x + y + b) if op == "affine" else x * y + b) % 17

    bank = [("affine", a, b) for a in range(17) for b in range(17)] + [
        ("product", 0, b) for b in range(17)
    ]
    rows = []
    for i in range(n):
        rng = random.Random(f"induction/{seed}/{i}")
        h = rng.choice(bank)
        args = rng.sample([(x, y) for x in range(17) for y in range(17)], 17)
        qx, qy = args[-1]
        points = [(x, y, rule(h, x, y)) for x, y in args[:demo_count]]
        demos = [f"({x},{y})->{z}" for x, y, z in points]
        compatible = sum(all(rule(g, x, y) == z for x, y, z in points) for g in bank)
        prompt = f"TYPE=OPZ17 ; DEMOS={','.join(demos)} ; ASK=({qx},{qy}) ; TOOLS=Q=0,R=0,C=1,B=4"
        cid = f"x7-icl-s{seed}-d{demo_count}-i{i}"
        answer = str(rule(h, qx, qy))
        rows.append(
            dict(
                case_id=cid,
                family="C01_NOVEL_OP_INDUCTION",
                pair_group_id=cid,
                renderer_id=0,
                prompt=prompt,
                private_gold=dict(
                    gold_op="ANSWER",
                    gold_arg=answer,
                    typed_target="ANSWER:" + answer,
                    resolved_answer=answer,
                ),
                public_rule_id=f"rule-{seed}-{i}",
                demonstrations=demos,
                demo_count=demo_count,
                compatible_hypothesis_count=compatible,
                rule_identified=compatible == 1,
            )
        )
    return rows


def _reset(model: nn.Module) -> None:
    if hasattr(model, "reset_episode"):
        model.reset_episode()


def _pairs_for(
    split: str,
    seed: int,
    per_family: int,
    renderers: tuple[int, int] | None,
    families: Sequence[str] | None,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    return build_x7_paired_panel(split, seed, per_family, renderers, families)


@torch.no_grad()
def evaluate_panel(
    model: nn.Module,
    split: str = "dev",
    seed: int = 0,
    per_family: int = 16,
    *,
    batch_size: int = 32,
    device: str = "cpu",
    renderers: tuple[int, int] | None = None,
    families: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Four-view paired evaluation with individual outcomes, support and family strata.

    For standard dev split, each world is scored under both distinct renderers.
    Confirmation and OOD each use two distinct public renderings.
    """
    pairs = _pairs_for(split, seed, per_family, renderers, families)
    cases = [c for pair in pairs for c in pair]
    renderer_ids = tuple(
        renderers
        or (
            (0, 1)
            if split in ("dev", "train", "dev_audit")
            else (2, 3)
            if split in ("confirm", "confirmation")
            else (0, 3)
        )
    )
    views = []
    if any(
        _prompt_at(c, renderer_ids[0]) == _prompt_at(c, renderer_ids[1]) for c in cases
    ):
        raise ValueError("Four-view panel has duplicate public renderer bytes")
    for rid in renderer_ids:
        views.append(
            evaluate_x6_policy_cases(
                model,
                cases,
                batch_size=batch_size,
                device=device,
                renderer_override=rid,
            )
        )
    records = []
    joint: list[int] = []
    for gi, (a, b) in enumerate(pairs):
        idx = gi * 2
        four_raw = [view[idx] for view in views] + [view[idx + 1] for view in views]
        four_cases = [a for _ in views] + [b for _ in views]
        four = []
        renderer_sequence = list(renderer_ids) + list(renderer_ids)
        for row, case, rid in zip(four_raw, four_cases, renderer_sequence):
            exact = bool(
                is_x6_case_exact(
                    row["pred_op"],
                    row["pred_arg"],
                    case,
                    require_strict=True,
                    strict_valid=bool(row["strict_grammar_valid"]),
                )
            )
            four.append(
                {
                    "case_id": row["case_id"],
                    "renderer_id": row["renderer_id"],
                    "prompt": _prompt_at(case, rid),
                    "pred_op": row["pred_op"],
                    "pred_arg": row["pred_arg"],
                    "raw_text": row["raw_text"],
                    "strict_grammar_valid": row["strict_grammar_valid"],
                    "accepted_operations": ["ANSWER", "QUERY", "RETRIEVE", "ABSTAIN"],
                    "expected": case["private_gold"]["typed_target"],
                    "correct": exact,
                }
            )
        ok = [int(r["correct"]) for r in four]
        # Same world consistency compares only renderer views of that world.
        world_a_consistent = (four[0]["pred_op"], four[0]["pred_arg"]) == (
            four[1]["pred_op"],
            four[1]["pred_arg"],
        )
        world_b_consistent = (four[2]["pred_op"], four[2]["pred_arg"]) == (
            four[3]["pred_op"],
            four[3]["pred_arg"],
        )
        support = (
            "answerable"
            if a["private_gold"].get("gold_op") == "ANSWER"
            else "requires_action_or_abstention"
        )
        pred_a = (four[0]["pred_op"], four[0]["pred_arg"])
        pred_b = (four[2]["pred_op"], four[2]["pred_arg"])
        record = {
            "pair_group_id": a["pair_group_id"],
            "family": a["family"],
            "support": support,
            "outcomes": four,
            "individual_correct": ok,
            "four_view_joint": bool(all(ok)),
            "within_world_renderer_consistency": {
                "base": world_a_consistent,
                "edited": world_b_consistent,
            },
            "semantic_intervention_correct": bool(
                four[0]["correct"] and four[2]["correct"]
            ),
            "public_prompts_by_renderer": {
                str(rid): [_prompt_at(a, rid), _prompt_at(b, rid)]
                for rid in renderer_ids
            },
            "gold_targets": [
                a["private_gold"]["typed_target"],
                b["private_gold"]["typed_target"],
            ],
        }
        records.append(record)
        joint.append(int(all(ok)))
    strata: dict[str, dict[str, Any]] = {}
    for label, getter in (
        ("family", lambda r: r["family"]),
        ("support", lambda r: r["support"]),
    ):
        vals = {}
        for k in sorted({getter(r) for r in records}):
            selected = [r for r in records if getter(r) == k]
            vals[k] = {
                "n": len(selected),
                "joint_correct": sum(int(r["four_view_joint"]) for r in selected),
                "four_view_joint_rate": sum(int(r["four_view_joint"]) for r in selected)
                / len(selected),
            }
        strata[label] = vals
    return {
        "schema": "elendril-x7-panel-v1",
        "split": split,
        "seed": int(seed),
        "families": list(families or X7_22_FAMILIES),
        "pairs": len(pairs),
        "worlds": len(cases),
        "view_renderers": list(renderer_ids),
        "distinct_renderer_views": len(set(renderer_ids)) == 2,
        "four_view_joint": {
            "n": len(joint),
            "correct": sum(joint),
            "rate": _acc([{"correct": x} for x in joint]),
        },
        "marginal_accuracy": (
            sum(int(r["correct"]) for rec in records for r in rec["outcomes"])
            / max(1, 4 * len(records))
        ),
        "strata": strata,
        "records": records,
        "failure_analysis": analyze_x7_failures(
            [
                {
                    "correct": all(r["individual_correct"]),
                    "family": r["family"],
                    "support": r["support"],
                    "diagnostic": "unclassified"
                    if not all(r["individual_correct"])
                    else "success",
                }
                for r in records
            ]
        ),
    }


def _adapt_copy(
    model: nn.Module,
    cases: Sequence[Mapping[str, Any]],
    *,
    updates: int,
    lr: float,
    device: str,
) -> tuple[nn.Module, list[float]]:
    """Clone and perform a bounded, real byte-level CE update; original weights stay untouched."""
    clone = deepcopy(model).to(device)
    clone.train()
    params = [p for p in clone.parameters() if p.requires_grad]
    if not params or not cases:
        return clone, []
    opt = torch.optim.AdamW(params, lr=float(lr), weight_decay=0.0)
    losses: list[float] = []
    for step in range(max(0, min(int(updates), 16))):
        sub = [cases[step % len(cases)]]
        packed = prepack_x6_batches(
            [{"cases": sub}], max_length=getattr(clone, "max_ctx", 640), device=device
        )[0]
        opt.zero_grad(set_to_none=True)
        out = compute_x6_objective_losses(clone, packed, objective="B1-PureCE")
        loss = out["total_loss_t"]
        if not torch.isfinite(loss):
            raise ValueError("Non-finite parameter-adaptation loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(float(loss.detach().cpu()))
    clone.eval()
    return clone, losses


def evaluate_x7_five_learning_modes(
    model: nn.Module,
    *,
    device: str = "cpu",
    seed: int = 0,
    panel_size: int = 16,
    adaptation_steps: int = 4,
    adaptation_lr: float = 1e-5,
) -> dict[str, Any]:
    """Five independent endpoints: frozen ICL, recurrent state, weight update,
    information acquisition/internalization, and cross-domain transfer.
    Includes reset/no-feedback/shuffled/irrelevant/no-update controls.
    """
    n = max(4, int(panel_size))
    result: dict[str, Any] = {
        "schema": "elendril-x7-learning-modes-v1",
        "seed": int(seed),
    }
    # M1: same frozen checkpoint, fresh independent queries as demonstration count varies.
    icl_curve = {}
    identifiability = {}
    icl_counts = (0, 1, 2, 4, 8, 16)
    for demos in icl_counts:
        subset = _icl_panel(seed, n, demos)
        icl_curve[str(demos)] = _acc(
            evaluate_x6_policy_cases(model, subset, batch_size=32, device=device)
        )
        identifiability[str(demos)] = {
            "n_identified": sum(int(c["rule_identified"]) for c in subset),
            "n": len(subset),
            "compatible_hypotheses": [c["compatible_hypothesis_count"] for c in subset],
        }
    result["mode1_frozen_icl"] = {
        "demonstrations": list(icl_counts),
        "accuracy_curve": icl_curve,
        "weights_unchanged": True,
        "n_per_point": n,
        "rule_instances": n,
        "queries_disjoint_from_demonstrations": True,
        "demonstration_identifiability": identifiability,
    }

    from .adaptation import memory_panel, internalization_panel

    result["mode2_persistent_state"] = memory_panel(model, seed, n)

    # M3: actual cloned model updates, matched no-update + unrelated-family update controls.
    adapt_train = build_x6_split(
        split="train",
        per_family=max(1, min(16, n)),
        families=("C01_NOVEL_OP_INDUCTION",),
        rng_namespace=f"x7_adapt_{seed}",
        start_index=53000 + seed * 100,
    )
    adapt_test = build_x6_split(
        split="ood_transfer",
        per_family=n,
        families=("C01_NOVEL_OP_INDUCTION",),
        rng_namespace=f"x7_adapt_eval_{seed}",
        start_index=54000 + seed * 100,
    )
    clone, losses = _adapt_copy(
        model, adapt_train, updates=adaptation_steps, lr=adaptation_lr, device=device
    )
    no_update = deepcopy(model).to(device).eval()
    unrelated = build_x6_split(
        split="train",
        per_family=max(1, min(16, n)),
        families=("C05_RELATIONAL_GRAPH_CF",),
        rng_namespace=f"x7_unrelated_{seed}",
        start_index=55000 + seed * 100,
    )
    unrelated_copy, _ = _adapt_copy(
        model, unrelated, updates=adaptation_steps, lr=adaptation_lr, device=device
    )
    result["mode3_parameter_adaptation"] = {
        "before_accuracy": _acc(
            evaluate_x6_policy_cases(model, adapt_test, batch_size=32, device=device)
        ),
        "after_accuracy": _acc(
            evaluate_x6_policy_cases(clone, adapt_test, batch_size=32, device=device)
        ),
        "no_update_accuracy": _acc(
            evaluate_x6_policy_cases(
                no_update, adapt_test, batch_size=32, device=device
            )
        ),
        "unrelated_update_accuracy": _acc(
            evaluate_x6_policy_cases(
                unrelated_copy, adapt_test, batch_size=32, device=device
            )
        ),
        "steps": len(losses),
        "loss_curve": losses,
        "train_n": len(adapt_train),
        "test_n": len(adapt_test),
        "sample_efficiency": {
            str(k): _acc(
                evaluate_x6_policy_cases(
                    _adapt_copy(
                        model,
                        adapt_train[:k],
                        updates=min(k, adaptation_steps),
                        lr=adaptation_lr,
                        device=device,
                    )[0],
                    adapt_test,
                    batch_size=32,
                    device=device,
                )
            )
            for k in sorted({1, min(4, len(adapt_train)), len(adapt_train)})
        },
    }

    del clone, no_update, unrelated_copy
    result["mode4_information_internalization"] = internalization_panel(
        model, device, seed, n
    )
    # M5: acquire arithmetic operation in graph notation, assess in natural-language family;
    # matched unrelated data controls whether transfer comes from relevant operation exposure.
    source = build_x6_split(
        split="train",
        per_family=max(1, min(16, n)),
        families=("C07_HIERARCHICAL_LISTOPS",),
        rng_namespace=f"x7_transfer_source_{seed}",
        start_index=57000 + seed * 100,
    )
    target = build_x6_split(
        split="ood_transfer",
        per_family=n,
        families=("C10_LANGUAGE_MATH_TRANSFER",),
        rng_namespace=f"x7_transfer_target_{seed}",
        start_index=58000 + seed * 100,
    )
    source_model, source_losses = _adapt_copy(
        model, source, updates=adaptation_steps, lr=adaptation_lr, device=device
    )
    transfer_unrelated = build_x6_split(
        split="train",
        per_family=max(1, min(16, n)),
        families=("C05_RELATIONAL_GRAPH_CF",),
        rng_namespace=f"x7_transfer_unrelated_{seed}",
        start_index=59000 + seed * 100,
    )
    control_model, control_losses = _adapt_copy(
        model,
        transfer_unrelated,
        updates=adaptation_steps,
        lr=adaptation_lr,
        device=device,
    )
    result["mode5_cross_domain_transfer"] = {
        "before_accuracy": _acc(
            evaluate_x6_policy_cases(model, target, batch_size=32, device=device)
        ),
        "relevant_acquisition_accuracy": _acc(
            evaluate_x6_policy_cases(source_model, target, batch_size=32, device=device)
        ),
        "unrelated_experience_accuracy": _acc(
            evaluate_x6_policy_cases(
                control_model, target, batch_size=32, device=device
            )
        ),
        "source_n": len(source),
        "target_n": len(target),
        "control_source_n": len(transfer_unrelated),
        "relevant_update_steps": len(source_losses),
        "control_update_steps": len(control_losses),
    }
    return result


@torch.no_grad()
def evaluate_x7_l0_l5_profile(
    model: nn.Module,
    *,
    exposed_cases: Sequence[Mapping[str, Any]],
    exposure_receipts: Sequence[Mapping[str, Any]],
    device: str = "cpu",
    per_level: int = 32,
    seed: int = 0,
) -> dict[str, Any]:
    """Diagnostic ladder with L0 gated on evidence that these exact cases were trained.

    A receipt qualifies only when it names the exact case IDs; requested/planned
    batches without observed exposure do not count as L0.
    """
    observed = set()
    for receipt in exposure_receipts:
        vals = receipt.get("case_ids", receipt.get("exposed_case_ids", ()))
        observed.update(map(str, vals))
    l0_cases = [c for c in exposed_cases if str(c.get("case_id")) in observed]
    dev = build_x6_split(
        split="dev",
        per_family=per_level,
        families=(
            "C01_NOVEL_OP_INDUCTION",
            "C02_FST_RULE_COMPOSITION",
            "C05_RELATIONAL_GRAPH_CF",
            "C06_OPEN_WORLD_DEDUCTION",
        ),
        rng_namespace=f"x7_l1_{seed}",
        start_index=61000 + seed * 100,
    )
    l1 = evaluate_x6_policy_cases(model, dev, batch_size=32, device=device)
    l2 = evaluate_x6_policy_cases(
        model, dev, batch_size=32, device=device, renderer_override=2
    )
    l3_cases = [
        make_case(
            fam,
            motif_id=i % 4,
            instance_index=62000 + seed * 100 + i,
            rng_namespace=f"x7_l3_{seed}",
            split="dev",
            withhold_compound=True,
        )
        for fam in (
            "C02_FST_RULE_COMPOSITION",
            "C04_COMPOSITIONAL_SCAN",
            "C07_HIERARCHICAL_LISTOPS",
        )
        for i in range(int(per_level))
    ]
    l3 = evaluate_x6_policy_cases(model, l3_cases, batch_size=32, device=device)
    l4 = _icl_panel(seed, max(16, per_level), 2)
    l4_rows = evaluate_x6_policy_cases(model, l4, batch_size=32, device=device)
    l5_cases = build_x6_split(
        split="ood_transfer",
        per_family=per_level,
        families=(
            "C03_GRID_TRANSFORM_ARC",
            "C05_RELATIONAL_GRAPH_CF",
            "C10_LANGUAGE_MATH_TRANSFER",
        ),
        rng_namespace=f"x7_l5_{seed}",
        start_index=63000 + seed * 100,
    )
    l5 = evaluate_x6_policy_cases(
        model, l5_cases, batch_size=32, device=device, renderer_override=0
    )
    return {
        "schema": "elendril-x7-l0-l5-v1",
        "L0_actual_exposure": {
            "status": "SCORED" if l0_cases else "NOT_QUALIFIED",
            "n": len(l0_cases),
            "accuracy": _acc(
                evaluate_x6_policy_cases(model, l0_cases, batch_size=32, device=device)
            )
            if l0_cases
            else None,
            "matched_case_ids": sorted(str(c["case_id"]) for c in l0_cases),
        },
        "L1_familiar_operation_new_instances": {"n": len(l1), "accuracy": _acc(l1)},
        "L2_unfamiliar_representation": {
            "n": len(l2),
            "accuracy": _acc(l2),
            "renderer_id": 2,
        },
        "L3_unseen_composition": {"n": len(l3), "accuracy": _acc(l3)},
        "L4_few_shot_rule_acquisition": {
            "n": len(l4_rows),
            "accuracy": _acc(l4_rows),
            "demonstrations": 2,
        },
        "L5_cross_domain_transfer": {"n": len(l5), "accuracy": _acc(l5)},
        "split_independence": audit_x7_split_independence(
            {"exposed": exposed_cases, "L1": dev, "L3": l3_cases, "L5": l5_cases}
        ),
    }


__all__ = [
    "evaluate_panel",
    "evaluate_x7_five_learning_modes",
    "evaluate_x7_l0_l5_profile",
]
