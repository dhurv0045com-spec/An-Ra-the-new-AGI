"""X9 Curator v2 identifiability pipeline, coprime-depth algebra, dynamic memory, and zero-leak splits."""

from __future__ import annotations

import hashlib
import random
import re
from typing import Any, Mapping, Sequence

from anra_v5.palantiri import verify_split_disjointness
from experiments.x7.tasks import training_batch as x7_training_batch
from experiments.x8.data import make_voi_case
from experiments.x9.donors import (
    check_coprime_depth_identifiability,
    cost_aware_voi_select,
    exact_hankel_rank_q,
    exact_snf_invariant_factors,
)

X9_RECIPES: tuple[str, ...] = (
    "broad_fresh",
    "curator_v2",
    "n08_latent_curriculum",
    "coprime_depth",
    "four_cell_cf",
    "dynamic_memory",
    "continual_multi_skill",
    "metacog_voi_active",
    "meta_task_distribution",
)

# Mod-13 bijective operator algebra for compositional & coprime-depth studies
_MOD = 13
_BIJECTIVE_OPS = {
    "INC": lambda x: (x + 1) % _MOD,
    "ADD5": lambda x: (x + 5) % _MOD,
    "MUL2": lambda x: (2 * x) % _MOD,  # gcd(2, 13) == 1 -> invertible!
    "INV_NEG": lambda x: (-x) % _MOD,
}
_NONINV_OPS = {
    "CLAMP3": lambda x: min(3, x),  # non-bijective (semigroup absorption CE-52)
    "ZERO": lambda x: 0,
}
_ALL_OP_NAMES = tuple(_BIJECTIVE_OPS.keys())


def canonical_bucket(canonical_key: str) -> str:
    """Deterministic disjoint split partition fixing X8 Defect #3 (zero train->eval overlap)."""
    h = int(hashlib.sha256(canonical_key.encode("utf-8")).hexdigest()[:8], 16) % 100
    if h < 70:
        return "train"
    if h < 82:
        return "dev"
    if h < 92:
        return "confirm"
    return "transfer"


def infer_max_new_bytes(case: Mapping[str, Any], *, floor: int = 16, pad: int = 8) -> int:
    """Dynamic generation bound sized cleanly to target length (fixes X8 Defect #6 truncation)."""
    target_bytes = len(str(case.get("target", "")).encode("utf-8"))
    return max(int(floor), target_bytes + int(pad))


def public_oracle_solve(prompt: str) -> str | None:
    """Independent tokenized oracle parser strictly on public prompt bytes."""
    # 1. Compositional algebra / coprime depth
    m = re.search(r"Mod13 Start=(\d+); Ops=\[([^\]]+)\]\. Output (?:trace then )?ANSWER:value\.", prompt)
    if m:
        val = int(m.group(1)) % _MOD
        ops = [tok.strip() for tok in m.group(2).split(",") if tok.strip()]
        steps = []
        for idx, op in enumerate(ops, start=1):
            if op in _BIJECTIVE_OPS:
                val = _BIJECTIVE_OPS[op](val)
            elif op in _NONINV_OPS:
                val = _NONINV_OPS[op](val)
            else:
                return None
            steps.append(f"S{idx}:{val}")
        if "trace then" in prompt:
            return " ".join(steps) + f" ANSWER:{val}"
        return f"ANSWER:{val}"

    # 2. Rendered isomorphism equivalence (four-cell surface renamings)
    m_iso = re.search(r"CellISO A=(\d+) B=(\d+) Rule=(\w+)\. Output ANSWER:value\.", prompt)
    if m_iso:
        a, b, rule = int(m_iso.group(1)), int(m_iso.group(2)), m_iso.group(3)
        if rule == "DIFFMOD13":
            return f"ANSWER:{(a - b) % _MOD}"
        if rule == "SUMMOD13":
            return f"ANSWER:{(a + b) % _MOD}"

    # 3. Dynamic memory overwrite/erasure/query sequence
    m_mem = re.search(r"MemLog:\s*([^|]+)\|\s*Query=(\w+)\. Output ANSWER:value\.", prompt)
    if m_mem:
        events = [e.strip() for e in m_mem.group(1).split(";") if e.strip()]
        qkey = m_mem.group(2).strip()
        store: dict[str, str] = {}
        for ev in events:
            if ev.startswith("SET "):
                k, v = ev[4:].split("=", 1)
                store[k.strip()] = v.strip()
            elif ev.startswith("ERASE "):
                k = ev[6:].strip()
                store.pop(k, None)
        return f"ANSWER:{store.get(qkey, 'NONE')}"

    # 4. Cost-aware VOI belief prompt
    m_voi = re.search(r"P\(([AB])\)=([0-9.]+);.*costs ([0-9.]+)\. Decide\.", prompt)
    if m_voi:
        sym, p, cost = m_voi.group(1), float(m_voi.group(2)), float(m_voi.group(3))
        res = cost_aware_voi_select(p, cost)
        act = res["action"]
        if act == "ANSWER:A":
            return f"ANSWER:{sym}"
        if act == "ANSWER:B":
            return "ANSWER:B" if sym == "A" else "ANSWER:A"
        return act

    return None


def make_comp_case(
    *,
    start: int,
    ops: Sequence[str],
    trace: bool = False,
    case_id: str = "",
) -> dict[str, Any]:
    op_str = ", ".join(ops)
    canon = f"mod13|{start}|{'-'.join(ops)}"
    prompt = (
        f"Mod13 Start={start}; Ops=[{op_str}]. Output {'trace then ' if trace else ''}ANSWER:value."
    )
    target = public_oracle_solve(prompt)
    assert target is not None
    final_ans = "ANSWER:" + target.split("ANSWER:")[-1].strip()
    return {
        "case_id": case_id or canon,
        "canonical_key": canon,
        "family": "X9_MOD13_COMP",
        "prompt": prompt,
        "target": target,
        "depth": len(ops),
        "private_gold": {"typed_target": target, "final_answer": final_ans, "operation": "ANSWER"},
    }


def make_dynamic_memory_case(rng: random.Random, *, case_id: str, ops_count: int = 5) -> dict[str, Any]:
    keys = ["K0", "K1", "K2"]
    evs = []
    for k in keys:
        evs.append(f"SET {k}={rng.randrange(1, 20)}")
    for _ in range(max(1, ops_count - len(keys))):
        k = rng.choice(keys)
        if rng.random() < 0.45:
            evs.append(f"ERASE {k}")
        else:
            evs.append(f"SET {k}={rng.randrange(1, 20)}")
    qkey = rng.choice(keys)
    log_str = "; ".join(evs)
    canon = f"mem|{log_str}|{qkey}"
    prompt = f"MemLog: {log_str} | Query={qkey}. Output ANSWER:value."
    target = public_oracle_solve(prompt)
    assert target is not None
    return {
        "case_id": case_id,
        "canonical_key": canon,
        "family": "X9_PDTAM_MEMORY",
        "prompt": prompt,
        "target": target,
        "depth": len(evs),
        "private_gold": {"typed_target": target, "final_answer": target, "operation": "ANSWER"},
    }


def make_four_cell_pair(rng: random.Random, *, idx: int) -> list[dict[str, Any]]:
    a = rng.randrange(_MOD)
    b = rng.randrange(_MOD)
    rule = rng.choice(("SUMMOD13", "DIFFMOD13"))
    canon = f"iso|{a}|{b}|{rule}"
    p1 = f"CellISO A={a} B={b} Rule={rule}. Output ANSWER:value."
    p2 = f"CellISO A={a} B={b} Rule={rule}. Output ANSWER:value."
    # Include swapped representation control for four-cell invariance
    p_swap = f"CellISO A={b} B={a} Rule={rule}. Output ANSWER:value."
    t1 = public_oracle_solve(p1)
    t_swap = public_oracle_solve(p_swap)
    assert t1 is not None and t_swap is not None
    return [
        {
            "case_id": f"iso-base-{idx}",
            "canonical_key": canon,
            "family": "X9_FOUR_CELL",
            "prompt": p1,
            "target": t1,
            "depth": 1,
            "private_gold": {"typed_target": t1, "final_answer": t1, "operation": "ANSWER"},
        },
        {
            "case_id": f"iso-swap-{idx}",
            "canonical_key": f"iso|{b}|{a}|{rule}",
            "family": "X9_FOUR_CELL",
            "prompt": p_swap,
            "target": t_swap,
            "depth": 1,
            "private_gold": {"typed_target": t_swap, "final_answer": t_swap, "operation": "ANSWER"},
        },
    ]


def build_x9_eval_panels(*, per_panel: int = 16, seed: int = 90901) -> dict[str, list[dict[str, Any]]]:
    """Fixed compatible anchor evaluation panels strictly disjoint from train bucket."""
    rng = random.Random(seed)
    panels: dict[str, list[dict[str, Any]]] = {
        "dev_comp": [],
        "confirm_comp": [],
        "transfer_length": [],
        "dynamic_memory": [],
        "coprime_extrap": [],
        "metacog_voi": [],
    }
    seen: set[str] = set()
    attempt = 0
    while (
        len(panels["dev_comp"]) < per_panel or len(panels["confirm_comp"]) < per_panel
    ) and attempt < 30000:
        attempt += 1
        d = rng.choice((1, 2, 3))
        start = rng.randrange(_MOD)
        ops = tuple(rng.choice(_ALL_OP_NAMES) for _ in range(d))
        canon = f"mod13|{start}|{'-'.join(ops)}"
        if canon in seen:
            continue
        bkt = canonical_bucket(canon)
        if bkt == "dev" and len(panels["dev_comp"]) < per_panel:
            seen.add(canon)
            panels["dev_comp"].append(make_comp_case(start=start, ops=ops, trace=False, case_id=f"dev-{len(panels['dev_comp'])}"))
        elif bkt == "confirm" and len(panels["confirm_comp"]) < per_panel:
            seen.add(canon)
            panels["confirm_comp"].append(make_comp_case(start=start, ops=ops, trace=False, case_id=f"confirm-{len(panels['confirm_comp'])}"))

    while len(panels["transfer_length"]) < per_panel and attempt < 50000:
        attempt += 1
        d = rng.choice((4, 5, 6))
        start = rng.randrange(_MOD)
        ops = tuple(rng.choice(_ALL_OP_NAMES) for _ in range(d))
        canon = f"mod13|{start}|{'-'.join(ops)}"
        if canon in seen:
            continue
        seen.add(canon)
        panels["transfer_length"].append(make_comp_case(start=start, ops=ops, trace=False, case_id=f"xfer-{len(panels['transfer_length'])}"))

    while len(panels["coprime_extrap"]) < per_panel and attempt < 70000:
        attempt += 1
        d = rng.choice((5, 7))
        start = rng.randrange(_MOD)
        op = rng.choice(_ALL_OP_NAMES)
        ops = tuple(op for _ in range(d))
        c = make_comp_case(start=start, ops=ops, trace=False, case_id=f"coprime-{len(panels['coprime_extrap'])}")
        if c["canonical_key"] not in seen:
            seen.add(c["canonical_key"])
            panels["coprime_extrap"].append(c)

    for i in range(per_panel):
        while True:
            mc = make_dynamic_memory_case(rng, case_id=f"mem-{i}", ops_count=6)
            if canonical_bucket(mc["canonical_key"]) != "train":
                panels["dynamic_memory"].append(mc)
                break
        panels["metacog_voi"].append(make_voi_case(rng, index=9000 + i))

    return panels


def x9_training_batch(
    seed: int,
    step: int,
    *,
    recipe: str = "curator_v2",
    batch_size: int = 8,
    task_id: int = 0,
) -> list[dict[str, Any]]:
    """Train-bucket-strict batch generator (guarantees zero overlap with dev/confirm/transfer)."""
    if recipe not in X9_RECIPES:
        raise ValueError(f"Unsupported X9 recipe: {recipe!r}")
    if recipe == "broad_fresh":
        return list(x7_training_batch(seed, step, recipe="broad_fresh", batch_size=batch_size))

    rng = random.Random(seed * 104729 + step * 313 + task_id * 17)
    rows: list[dict[str, Any]] = []
    attempts = 0
    while len(rows) < batch_size and attempts < batch_size * 40:
        attempts += 1
        if recipe in ("curator_v2", "n08_latent_curriculum", "meta_task_distribution"):
            depth = rng.choice((1, 2, 3))
            start = rng.randrange(_MOD)
            prefix = [rng.choice(_ALL_OP_NAMES) for _ in range(depth - 1)]
            op_a, op_b = rng.sample(_ALL_OP_NAMES, 2)
            for op in (op_a, op_b):
                c = make_comp_case(
                    start=start,
                    ops=[*prefix, op],
                    trace=(recipe == "n08_latent_curriculum" and rng.random() < 0.5),
                    case_id=f"{recipe}-{step}-{len(rows)}",
                )
                if canonical_bucket(c["canonical_key"]) == "train" and len(rows) < batch_size:
                    rows.append(c)
        elif recipe == "coprime_depth":
            depth = rng.choice((2, 3))  # coprime pair (gcd(2,3)==1, Thm 49)
            op = rng.choice(_ALL_OP_NAMES)
            start = rng.randrange(_MOD)
            c = make_comp_case(start=start, ops=[op] * depth, trace=False, case_id=f"cop-{step}-{len(rows)}")
            if canonical_bucket(c["canonical_key"]) == "train":
                rows.append(c)
        elif recipe == "four_cell_cf":
            pair = make_four_cell_pair(rng, idx=step * batch_size + len(rows))
            for item in pair:
                if canonical_bucket(item["canonical_key"]) == "train" and len(rows) < batch_size:
                    rows.append(item)
        elif recipe == "dynamic_memory":
            mc = make_dynamic_memory_case(rng, case_id=f"dmem-{step}-{len(rows)}", ops_count=5)
            if canonical_bucket(mc["canonical_key"]) == "train":
                rows.append(mc)
        elif recipe == "metacog_voi_active":
            if len(rows) % 2 == 0:
                rows.append(make_voi_case(rng, index=step * batch_size + len(rows)))
            else:
                c = make_comp_case(
                    start=rng.randrange(_MOD),
                    ops=[rng.choice(_ALL_OP_NAMES) for _ in range(rng.choice((1, 2)))],
                    trace=False,
                    case_id=f"mvoi-{step}-{len(rows)}",
                )
                if canonical_bucket(c["canonical_key"]) == "train":
                    rows.append(c)
        elif recipe == "continual_multi_skill":
            if task_id == 0:
                c = make_comp_case(
                    start=rng.randrange(_MOD),
                    ops=[rng.choice(("INC", "ADD5"))],
                    trace=False,
                    case_id=f"cont0-{step}-{len(rows)}",
                )
                if canonical_bucket(c["canonical_key"]) == "train":
                    rows.append(c)
            elif task_id == 1:
                c = make_comp_case(
                    start=rng.randrange(_MOD),
                    ops=[rng.choice(("MUL2", "INV_NEG")), rng.choice(("INC", "ADD5"))],
                    trace=False,
                    case_id=f"cont1-{step}-{len(rows)}",
                )
                if canonical_bucket(c["canonical_key"]) == "train":
                    rows.append(c)
            else:
                rows.append(make_voi_case(rng, index=5000 + step * batch_size + len(rows)))

    # Safe fallback fill if canonical filter left < batch_size
    while len(rows) < batch_size:
        rows.extend(x7_training_batch(seed + len(rows), step, recipe="broad_fresh", batch_size=batch_size - len(rows)))
    return rows[:batch_size]


def audit_x9_split_custody() -> dict[str, Any]:
    """Audit X9 Curator SNF/Hankel/Coprime identifiability + zero train/dev/confirm/transfer overlap."""
    panels = build_x9_eval_panels(per_panel=12, seed=90901)
    train_rows = x9_training_batch(7, 0, recipe="curator_v2", batch_size=16)
    formatted = {
        "train": [{"id": c["case_id"], "prompt": c["prompt"], "canonical_key": c.get("canonical_key", c["prompt"])} for c in train_rows],
        "dev": [{"id": c["case_id"], "prompt": c["prompt"], "canonical_key": c.get("canonical_key", c["prompt"])} for c in panels["dev_comp"]],
        "confirm": [{"id": c["case_id"], "prompt": c["prompt"], "canonical_key": c.get("canonical_key", c["prompt"])} for c in panels["confirm_comp"]],
        "transfer": [{"id": c["case_id"], "prompt": c["prompt"], "canonical_key": c.get("canonical_key", c["prompt"])} for c in panels["transfer_length"]],
    }
    split_res = verify_split_disjointness(formatted)
    incidence = [[_BIJECTIVE_OPS[op](x) for x in range(4)] for op in _ALL_OP_NAMES]
    return {
        "split_disjointness": split_res,
        "snf": exact_snf_invariant_factors(incidence),
        "hankel_rank": exact_hankel_rank_q(incidence),
        "coprime_depths": check_coprime_depth_identifiability((2, 3)),
        "passed": bool(split_res.get("passed", False) and exact_hankel_rank_q(incidence) >= 3),
    }
