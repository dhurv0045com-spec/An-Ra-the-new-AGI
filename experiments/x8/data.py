"""X8 Curator identifiability-guided data pipeline, trajectory supervision, VOI, and continual streams."""

from __future__ import annotations

import hashlib
import random
import re
from typing import Any, Mapping, Sequence

from anra_v5.palantiri import verify_split_disjointness
from experiments.x7.tasks import training_batch as x7_training_batch
from experiments.x8.hexcore import (
    cost_aware_voi_select,
    exact_hankel_rank_q,
    exact_snf_invariant_factors,
)

X8_RECIPES: tuple[str, ...] = (
    "broad_fresh",
    "curator_identifiable",
    "curator_active_voi",
    "continual_stream",
)

# Finite operator algebra for Curator identifiability & multi-hop composition (mod 11)
_MOD = 11
_OPS = {
    "INC": lambda x: (x + 1) % _MOD,
    "ADD3": lambda x: (x + 3) % _MOD,
    "DBL": lambda x: (2 * x) % _MOD,
    "NEG": lambda x: (-x) % _MOD,
}
_OP_NAMES = tuple(_OPS.keys())


def _canonical_split_bucket(key: str) -> str:
    """Deterministic disjoint split partitioning via SHA-256 hash of canonical task structure."""
    h = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) % 100
    if h < 70:
        return "train"
    if h < 82:
        return "dev"
    if h < 92:
        return "confirm"
    return "transfer"


def public_oracle_solve(prompt: str) -> str | None:
    """Independent tokenized oracle parser running strictly on public prompt bytes (zero hidden truth)."""
    # 1. Multi-hop operator composition prompt
    m = re.search(r"Start=(\d+); Ops=\[([^\]]+)\]\. Output (?:trajectory then )?ANSWER:value\.", prompt)
    if m:
        val = int(m.group(1))
        ops = [tok.strip() for tok in m.group(2).split(",") if tok.strip()]
        steps = []
        for idx, op in enumerate(ops, start=1):
            if op not in _OPS:
                return None
            val = _OPS[op](val)
            steps.append(f"STEP{idx}:{val}")
        if "trajectory then" in prompt:
            return " ".join(steps) + f" ANSWER:{val}"
        return f"ANSWER:{val}"

    # 2. Cost-aware VOI belief prompt
    m2 = re.search(
        r"P\(([AB])\)=([0-9.]+);.*costs ([0-9.]+)\. Decide\.",
        prompt,
    )
    if m2:
        sym = m2.group(1)
        p = float(m2.group(2))
        cost = float(m2.group(3))
        res = cost_aware_voi_select(p, cost)
        act = res["action"]
        if act == "ANSWER:A":
            return f"ANSWER:{sym}"
        if act == "ANSWER:B":
            return "ANSWER:B" if sym == "A" else "ANSWER:A"
        return act

    # 3. Continual novel shift mod 17 prompt
    m3 = re.search(r"Shift=(\d+) mod 17 on (\d+)\. Output ANSWER:value\.", prompt)
    if m3:
        shift = int(m3.group(1))
        x = int(m3.group(2))
        return f"ANSWER:{(x + shift) % 17}"

    return None


def audit_curator_identifiability() -> dict[str, Any]:
    """Run exact D07 Curator SNF & Hankel rank identifiability audit over the X8 operator algebra."""
    # Integer incidence matrix of the 4 operators over basis inputs 0..3
    incidence = [
        [_OPS[op](x) for x in range(4)]
        for op in _OP_NAMES
    ]
    snf = exact_snf_invariant_factors(incidence)
    hankel_rank = exact_hankel_rank_q(incidence)
    return {
        "operators": list(_OP_NAMES),
        "snf_invariant_factors": snf,
        "hankel_rank_q": hankel_rank,
        "full_rank_identifiable": hankel_rank >= 3 and len(snf) >= 3,
    }


def make_compositional_case(
    *,
    start: int,
    ops: Sequence[str],
    trajectory_supervision: bool = True,
    case_id: str = "",
) -> dict[str, Any]:
    """Build a public compositional case with optional N08 intermediate STEP trajectory target."""
    op_str = ", ".join(ops)
    if trajectory_supervision:
        prompt = f"Start={start}; Ops=[{op_str}]. Output trajectory then ANSWER:value."
    else:
        prompt = f"Start={start}; Ops=[{op_str}]. Output ANSWER:value."
    val = int(start)
    steps = []
    for i, op in enumerate(ops, start=1):
        val = _OPS[op](val)
        steps.append(f"STEP{i}:{val}")
    target = (" ".join(steps) + f" ANSWER:{val}") if trajectory_supervision else f"ANSWER:{val}"
    assert public_oracle_solve(prompt) == target
    return {
        "case_id": case_id or f"comp-{start}-{'-'.join(ops)}",
        "family": "X8_COMP_ALGEBRA",
        "prompt": prompt,
        "target": target,
        "trajectory_steps": steps,
        "depth": len(ops),
        "private_gold": {
            "typed_target": target,
            "final_answer": f"ANSWER:{val}",
            "operation": "ANSWER",
        },
    }


def make_counterfactual_pair(rng: random.Random, *, depth: int = 2, trajectory_supervision: bool = True) -> list[dict[str, Any]]:
    """Curator minimal distinguishing counterfactual pair (same start, swapped final op -> opposing answer)."""
    start = rng.randrange(_MOD)
    prefix = [rng.choice(_OP_NAMES) for _ in range(max(0, depth - 1))]
    op_a, op_b = rng.sample(_OP_NAMES, 2)
    c1 = make_compositional_case(start=start, ops=[*prefix, op_a], trajectory_supervision=trajectory_supervision)
    c2 = make_compositional_case(start=start, ops=[*prefix, op_b], trajectory_supervision=trajectory_supervision)
    return [c1, c2]


def make_voi_case(rng: random.Random, *, index: int = 0) -> dict[str, Any]:
    """Curator cost-aware VOI belief case verified by exact Bellman DP / cost_aware_voi_select."""
    sym = rng.choice(("A", "B"))
    p = rng.choice((0.52, 0.60, 0.68, 0.74, 0.82, 0.88, 0.94))
    gap = rng.choice((-0.08, -0.04, 0.04, 0.08))
    threshold = 1.0 - max(0.1, 2.0 * p - 1.0)
    cost = round(max(0.05, min(0.95, threshold + gap)), 2)
    prompt = (
        f"P({sym})={p:.2f}; other symbol equally specified by complement. "
        f"Correct +1, wrong -1, abstain +0.1. Perfect observation costs {cost:.2f}. Decide."
    )
    target = public_oracle_solve(prompt)
    assert target is not None
    return {
        "case_id": f"x8-voi-{index}",
        "family": "X8_VOI_BELIEF",
        "prompt": prompt,
        "target": target,
        "trajectory_steps": [],
        "depth": 1,
        "private_gold": {
            "typed_target": target,
            "final_answer": target,
            "operation": "QUERY" if target == "QUERY" else ("ABSTAIN" if target == "ABSTAIN" else "ANSWER"),
        },
    }


def build_x8_split_catalog(
    *,
    per_split: int = 24,
    depths: Sequence[int] = (1, 2, 3),
    transfer_depths: Sequence[int] = (4, 5, 6),
    seed: int = 80801,
    trajectory_supervision: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """Build strictly disjoint train / dev / confirm / transfer splits verified by canonical hash."""
    rng = random.Random(seed)
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "dev": [], "confirm": [], "transfer": []}
    seen: set[str] = set()
    attempt = 0
    while any(len(splits[s]) < per_split for s in ("train", "dev", "confirm")) and attempt < 50000:
        attempt += 1
        d = rng.choice(tuple(depths))
        start = rng.randrange(_MOD)
        ops = tuple(rng.choice(_OP_NAMES) for _ in range(d))
        canon = f"comp|{start}|{'-'.join(ops)}"
        if canon in seen:
            continue
        bucket = _canonical_split_bucket(canon)
        if bucket in ("train", "dev", "confirm") and len(splits[bucket]) < per_split:
            seen.add(canon)
            splits[bucket].append(
                make_compositional_case(
                    start=start,
                    ops=ops,
                    trajectory_supervision=trajectory_supervision,
                    case_id=f"{bucket}-{len(splits[bucket])}",
                )
            )
    # Disjoint length-extrapolation transfer split (depths 4..6)
    while len(splits["transfer"]) < per_split and attempt < 80000:
        attempt += 1
        d = rng.choice(tuple(transfer_depths))
        start = rng.randrange(_MOD)
        ops = tuple(rng.choice(_OP_NAMES) for _ in range(d))
        canon = f"comp|{start}|{'-'.join(ops)}"
        if canon in seen:
            continue
        seen.add(canon)
        splits["transfer"].append(
            make_compositional_case(
                start=start,
                ops=ops,
                trajectory_supervision=trajectory_supervision,
                case_id=f"transfer-{len(splits['transfer'])}",
            )
        )
    return splits


def verify_x8_split_custody(splits: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    """Verify zero cross-split leakage via Palantiri verify_split_disjointness."""
    formatted = {
        split_name: [
            {"id": c["case_id"], "prompt": c["prompt"], "canonical_key": c["prompt"]}
            for c in rows
        ]
        for split_name, rows in splits.items()
    }
    return verify_split_disjointness(formatted)


def build_continual_task_batch(
    task_id: int,
    *,
    seed: int = 7,
    step: int = 0,
    batch_size: int = 8,
) -> list[dict[str, Any]]:
    """Sequential continual-learning stream for N09 GSNP-DSR retention testing."""
    rng = random.Random(seed * 1009 + task_id * 97 + step * 31)
    rows: list[dict[str, Any]] = []
    for i in range(batch_size):
        if task_id == 0:
            # Task 0: shift mod 17 (shift in 1..5)
            shift = rng.randint(1, 5)
            x = rng.randrange(17)
            prompt = f"Shift={shift} mod 17 on {x}. Output ANSWER:value."
            target = f"ANSWER:{(x + shift) % 17}"
            rows.append(
                {
                    "case_id": f"cont-t0-{step}-{i}",
                    "family": "CONT_TASK0_SHIFT",
                    "prompt": prompt,
                    "target": target,
                    "trajectory_steps": [],
                    "private_gold": {"typed_target": target, "operation": "ANSWER"},
                }
            )
        elif task_id == 1:
            # Task 1: novel depth-2 operator composition
            start = rng.randrange(_MOD)
            ops = (rng.choice(("INC", "ADD3")), rng.choice(("DBL", "NEG")))
            rows.append(
                make_compositional_case(
                    start=start,
                    ops=ops,
                    trajectory_supervision=False,
                    case_id=f"cont-t1-{step}-{i}",
                )
            )
        else:
            # Task 2: cost-aware VOI decision task
            rows.append(make_voi_case(rng, index=step * batch_size + i))
    return rows


def x8_training_batch(
    seed: int,
    step: int,
    *,
    recipe: str = "broad_fresh",
    batch_size: int = 8,
    trajectory_supervision: bool = True,
    task_id: int = 0,
) -> list[dict[str, Any]]:
    """Unified X8 training batch dispatcher supporting Elendril broad_fresh & HEXCORE Curator recipes."""
    if recipe not in X8_RECIPES:
        raise ValueError(f"Unsupported X8 recipe: {recipe!r}")
    if recipe == "broad_fresh":
        return list(x7_training_batch(seed, step, recipe="broad_fresh", batch_size=batch_size))
    if recipe == "continual_stream":
        return build_continual_task_batch(task_id, seed=seed, step=step, batch_size=batch_size)

    rng = random.Random(seed * 7919 + step * 131 + (17 if recipe == "curator_active_voi" else 3))
    rows: list[dict[str, Any]] = []
    # Mix 50% Curator counterfactual/trajectory pairs + 25% VOI (if active_voi) + remaining broad_fresh
    n_pairs = max(1, batch_size // 4)
    for _ in range(n_pairs):
        depth = rng.choice((1, 2, 3))
        rows.extend(make_counterfactual_pair(rng, depth=depth, trajectory_supervision=trajectory_supervision))
    if recipe == "curator_active_voi":
        n_voi = max(1, batch_size // 4)
        for i in range(n_voi):
            rows.append(make_voi_case(rng, index=step * batch_size + i))
    remaining = max(0, batch_size - len(rows))
    if remaining > 0:
        rows.extend(x7_training_batch(seed, step, recipe="broad_fresh", batch_size=remaining))
    return rows[:batch_size]
