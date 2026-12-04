"""HEX-V3: Identifiable, Shortcut-Proof Multi-Regime Benchmark Suite + Exact Public Oracle."""
from __future__ import annotations

import hashlib
import math
import random
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from anra_v5.palantiri import Palantiri
from anra_v5.planthir.contracts import detect_truth_leaks

ALL_EXECUTION_FAMILIES = ("automata", "register_alu", "pointer_graph", "dyck_stack")
DEFAULT_STATES = list(range(65, 81))  # ASCII 'A'..'P' (16 states)
DEFAULT_OPS = list(range(97, 105))    # ASCII 'a'..'h' (8 operators)
REGIME_I_DEFAULT_CFG = {"vocab": 24, "states": 4, "ops": 4, "distractors": (20, 21, 22), "query": 23}

# Delimiter & prompt markers strictly within single-byte ASCII without truth leak words
BOS_TOK = 2
SEP_TOK = 124    # '|'
QUERY_TOK = 63   # '?'
RENDER_SEPS = (44, 59)  # ',' and ';'


def public_oracle_solve(tokens: Sequence[int]) -> Dict[str, Any]:
    """Independent zero-leakage symbolic oracle reading only visible prompt tokens.

    Format: [BOS, (src, op, dst, sep)..., SEP, start_state, op_1, ..., op_L, QUERY]
    Returns:
      - target: unique exact final state if identifiable, else None
      - feasible: list of legal final states
      - identifiable: bool (len(feasible) == 1 and not conflict)
      - conflict: bool
      - intermediate_states: deterministic trajectory if identifiable
    """
    if SEP_TOK not in tokens or QUERY_TOK not in tokens:
        return {"target": None, "feasible": list(DEFAULT_STATES), "identifiable": False, "conflict": False, "intermediate_states": []}
    sep_idx = tokens.index(SEP_TOK)
    q_idx = tokens.index(QUERY_TOK)
    edges: Dict[Tuple[int, int], int] = {}
    conflict = False

    # Parse 4-tuples (src, op, dst, rsep) prior to SEP_TOK
    pos = 1 if (tokens and tokens[0] == BOS_TOK) else 0
    while pos + 3 < sep_idx:
        src, op, dst, dsep = tokens[pos], tokens[pos + 1], tokens[pos + 2], tokens[pos + 3]
        if dsep in RENDER_SEPS and 65 <= src <= 80 and 65 <= dst <= 80 and 97 <= op <= 122:
            key = (src, op)
            if key in edges and edges[key] != dst:
                conflict = True
            edges[key] = dst
            pos += 4
        else:
            pos += 1

    if sep_idx + 1 >= q_idx:
        return {"target": None, "feasible": list(DEFAULT_STATES), "identifiable": False, "conflict": conflict, "intermediate_states": []}

    start = tokens[sep_idx + 1]
    op_seq = tokens[sep_idx + 2 : q_idx]
    feasible = {start}
    traj: List[set[int]] = [set(feasible)]
    for op in op_seq:
        nxt: set[int] = set()
        unknown = False
        for s in feasible:
            if (s, op) in edges:
                nxt.add(edges[(s, op)])
            else:
                unknown = True
        feasible = set(DEFAULT_STATES) if unknown else nxt
        if not feasible:
            conflict = True
        traj.append(set(feasible))

    identifiable = (len(feasible) == 1) and not conflict
    return {
        "target": next(iter(feasible)) if identifiable else None,
        "feasible": sorted(feasible),
        "identifiable": identifiable,
        "conflict": conflict,
        "intermediate_states": [next(iter(s)) for s in traj] if identifiable else [],
    }


def _split_seed(split: str, world_id: int) -> int:
    digest = hashlib.sha256(f"hexv3:{split}:{world_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def _build_transition_table(family: str, rng: random.Random, num_states: int = 8, num_ops: int = 4) -> Dict[Tuple[int, int], int]:
    """Construct clean deterministic state machine per family with disjoint RNG worlds."""
    states = DEFAULT_STATES[:num_states]
    ops = DEFAULT_OPS[:num_ops]
    table: Dict[Tuple[int, int], int] = {}

    if family == "automata":
        for op in ops:
            perm = list(states)
            rng.shuffle(perm)
            # Mix bijection with occasional 2-to-1 merge on half the ops
            if (op % 2 == 1) and num_states >= 4:
                perm[-1] = perm[0]
            for s, ns in zip(states, perm):
                table[(s, op)] = ns
    elif family == "register_alu":
        # Modular arithmetic + affine shifts over Z_N
        for idx, op in enumerate(ops):
            shift = rng.randrange(1, num_states)
            mult = 1 if idx % 2 == 0 else rng.choice([c for c in range(1, num_states) if math.gcd(c, num_states) == 1] or [1])
            for s_idx, s in enumerate(states):
                ns_idx = (mult * s_idx + shift) % num_states
                table[(s, op)] = states[ns_idx]
    elif family == "pointer_graph":
        # Out-degree 1 functional pointer hops per label
        for op in ops:
            targets = [rng.choice(states) for _ in states]
            # Keep cycles rich so depth L > 4 stays nontrivial
            if len(set(targets)) < max(2, num_states // 2):
                perm = list(states)
                rng.shuffle(perm)
                targets = perm
            for s, ns in zip(states, targets):
                table[(s, op)] = ns
    elif family == "dyck_stack":
        # Bounded counter / bounded stack height transitions randomized per world RNG
        ops_shuffled = list(ops)
        rng.shuffle(ops_shuffled)
        shift2 = rng.choice((2, 3))
        xor_mask = rng.choice((1, 2, 3))
        delta_choices = [1, -1, 0, shift2]
        rng.shuffle(delta_choices)
        for op, delta in zip(ops_shuffled, delta_choices):
            wrap_mode = rng.random() < 0.35
            for s_idx, s in enumerate(states):
                if delta == 0:
                    ns_idx = (s_idx ^ xor_mask) % num_states
                elif wrap_mode:
                    ns_idx = (s_idx + delta) % num_states
                else:
                    ns_idx = max(0, min(num_states - 1, s_idx + delta))
                table[(s, op)] = states[ns_idx]
    else:
        raise ValueError(f"Unknown family: {family}")
    return table


def _canonical_table_signature(family: str, table: Dict[Tuple[int, int], int], start: int, op_seq: Sequence[int]) -> str:
    items = ",".join(f"{s}:{o}->{t}" for (s, o), t in sorted(table.items()))
    q = f"{start}:" + "-".join(map(str, op_seq))
    return hashlib.sha256(f"{family}|{items}|{q}".encode("utf-8")).hexdigest()[:24]


def _render_case(
    table: Dict[Tuple[int, int], int],
    start: int,
    op_seq: Sequence[int],
    renderer: int,
    rng: random.Random,
    family: str,
    world_variant: int,
    depth: int,
) -> Dict[str, Any]:
    rsep = RENDER_SEPS[renderer % len(RENDER_SEPS)]
    items = list(table.items())
    if renderer % 2 == 1:
        items.reverse()
        # Deterministic shuffle breaking last-row order dependence while keeping table identical
        rng_r = random.Random(rng.randrange(1 << 30))
        rng_r.shuffle(items)

    # Compute exact intermediate trajectory
    traj = [start]
    cur = start
    for op in op_seq:
        cur = table[(cur, op)]
        traj.append(cur)

    # Ensure last clause destination never equals final answer (kills last-row copy shortcuts at 0%!)
    if len(items) > 1 and items[-1][1] == cur:
        for swap_i, (_, d_cand) in enumerate(items[:-1]):
            if d_cand != cur:
                items[swap_i], items[-1] = items[-1], items[swap_i]
                break

    tokens: List[int] = [BOS_TOK]
    for (src, op), dst in items:
        tokens.extend([src, op, dst, rsep])
    tokens.append(SEP_TOK)
    tokens.append(start)
    tokens.extend(op_seq)
    tokens.append(QUERY_TOK)
    oracle = public_oracle_solve(tokens)
    assert oracle["identifiable"] and oracle["target"] == cur, "Generated execution case failed public-oracle verification!"

    return {
        "family": family,
        "world_variant": world_variant,
        "renderer": renderer,
        "depth": depth,
        "input_ids": tokens,
        "target": cur,
        "intermediate_states": traj,
        "canonical_sig": _canonical_table_signature(family, table, start, op_seq),
    }


def build_incontext_4view_family(
    family: str,
    split: str,
    world_id: int,
    depth: int,
    num_states: int = 8,
    num_ops: int = 4,
) -> Dict[str, Any]:
    """Generate a 4-view crossed (world_edit x renderer) family that is 100% public-oracle identifiable.

    World 1 edits an edge *along the traversed query path* so target(w0) != target(w1), giving
    constant-answer and world-blind predictors a strict 0.0% 4-view joint accuracy ceiling.
    """
    rng = random.Random(_split_seed(split, world_id))
    table0 = _build_transition_table(family, rng, num_states=num_states, num_ops=num_ops)
    states = DEFAULT_STATES[:num_states]
    ops = DEFAULT_OPS[:num_ops]
    start = rng.choice(states)
    op_seq = [rng.choice(ops) for _ in range(depth)]

    # Trace w0
    cur0 = start
    path_edges: List[Tuple[int, int]] = []
    for op in op_seq:
        path_edges.append((cur0, op))
        cur0 = table0[(cur0, op)]

    # Edit a traversed edge on w1 guaranteeing target(w1) != target(w0)
    table1 = dict(table0)
    edit_step = rng.randrange(len(path_edges))
    edit_key = path_edges[edit_step]
    orig_dst = table1[edit_key]
    for cand_dst in [s for s in states if s != orig_dst]:
        table1[edit_key] = cand_dst
        cur1 = start
        for op in op_seq:
            cur1 = table1[(cur1, op)]
        if cur1 != cur0:
            break

    views = [
        _render_case(table0, start, op_seq, 0, rng, family, 0, depth),
        _render_case(table0, start, op_seq, 1, rng, family, 0, depth),
        _render_case(table1, start, op_seq, 0, rng, family, 1, depth),
        _render_case(table1, start, op_seq, 1, rng, family, 1, depth),
    ]
    return {
        "family": family,
        "split": split,
        "world_id": world_id,
        "depth": depth,
        "target_w0": views[0]["target"],
        "target_w1": views[2]["target"],
        "views": views,
    }


def sample_execution_dataset(
    split: str,
    families: Sequence[str] = ALL_EXECUTION_FAMILIES,
    depths: Sequence[int] = (1, 2, 3),
    worlds_per_cell: int = 8,
    num_states: int = 8,
    num_ops: int = 4,
    start_world_id: int = 0,
) -> List[Dict[str, Any]]:
    """Build crossed (family x depth) 4-view families preventing depth-condition aliasing & collisions."""
    families_out: List[Dict[str, Any]] = []
    seen_sigs: set[str] = set()
    wid = start_world_id
    for depth in depths:
        for fam in families:
            collected = 0
            while collected < worlds_per_cell:
                candidate = build_incontext_4view_family(
                    fam,
                    split=split,
                    world_id=wid,
                    depth=depth,
                    num_states=num_states,
                    num_ops=num_ops,
                )
                wid += 1
                sig_pair = (candidate["views"][0]["canonical_sig"], candidate["views"][2]["canonical_sig"])
                key_str = f"{sig_pair[0]}|{sig_pair[1]}"
                if key_str in seen_sigs:
                    continue
                seen_sigs.add(key_str)
                families_out.append(candidate)
                collected += 1
    return families_out


SPLIT_WORLD_RANGES = {
    "train": (0, 5_000_000),
    "dev": (5_000_000, 7_000_000),
    "confirm": (7_000_000, 9_000_000),
}


def stream_execution_batch(
    split: str,
    batch_size: int,
    families: Sequence[str] = ALL_EXECUTION_FAMILIES,
    depths: Sequence[int] = (1, 2, 3),
    rng: Optional[random.Random] = None,
    num_states: int = 8,
    num_ops: int = 4,
    device: Optional[torch.device] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stream fresh procedural 4-view execution episodes from split-disjoint world ID ranges."""
    lo, hi = SPLIT_WORLD_RANGES[split]
    local_rng = rng or random.Random()
    rows: List[Dict[str, Any]] = []
    while len(rows) < batch_size:
        fam_name = local_rng.choice(families)
        depth = local_rng.choice(depths)
        wid = local_rng.randrange(lo, hi)
        fam = build_incontext_4view_family(fam_name, split=split, world_id=wid, depth=depth, num_states=num_states, num_ops=num_ops)
        for v in fam["views"]:
            rows.append(v)
            if len(rows) >= batch_size:
                break
    return collate_execution_batch(rows[:batch_size], device or torch.device("cpu"))


def collate_execution_batch(
    rows: Sequence[Dict[str, Any]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad variable-length byte/symbol prompts cleanly with PAD=0."""
    max_len = max(len(r["input_ids"]) for r in rows)
    tokens = torch.zeros(len(rows), max_len, dtype=torch.long, device=device)
    targets = torch.tensor([int(r["target"]) for r in rows], dtype=torch.long, device=device)
    lengths = torch.tensor([len(r["input_ids"]) for r in rows], dtype=torch.long, device=device)
    for i, r in enumerate(rows):
        ids = r["input_ids"]
        tokens[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
    return tokens, targets, lengths


def detect_diagonal_schedule(records: Sequence[Dict[str, Any]]) -> bool:
    """Detect Hitchhiker Y6-style depth-condition aliasing (returns True if degenerate diagonal aliasing exists)."""
    by_fam: Dict[str, set[int]] = {}
    for r in records:
        by_fam.setdefault(r["family"], set()).add(int(r["depth"]))
    if len(by_fam) <= 1:
        return False
    depth_sets = [frozenset(v) for v in by_fam.values()]
    return len(set(depth_sets)) > 1 and all(len(d) == 1 for d in depth_sets)


def build_fixed_monoid_batch(
    batch_size: int = 32,
    depth: int = 2,
    anchor_l0: bool = True,
    varied_distractors: bool = True,
    rng_seed: int = 0,
    device: Optional[torch.device] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Regime I: Generalized Point-7 fixed 4-state monoid with configurable anchors & distractor slots."""
    rng = random.Random(rng_seed)
    # Fixed 4-state monoid (cycle, swap, irreversible 2-to-1 merge, transposition)
    ops_table = {
        4: [1, 2, 3, 0],
        5: [1, 0, 2, 3],
        6: [0, 0, 2, 3],  # irreversible merge
        7: [0, 2, 1, 3],
    }
    distractors = (20, 21, 22)
    rows: List[List[int]] = []
    labels: List[int] = []

    for idx in range(batch_size):
        s0 = rng.randrange(4)
        eff_depth = 0 if (anchor_l0 and depth <= 2 and idx % 5 == 0) else depth
        chosen_ops = [rng.choice([4, 5, 6, 7]) for _ in range(eff_depth)]
        cur = s0
        for op in chosen_ops:
            cur = ops_table[op][cur]

        seq = [s0]
        for op in chosen_ops:
            if varied_distractors and rng.random() < 0.4:
                seq.append(rng.choice(distractors))
            elif (not varied_distractors) and len(seq) in (1, 3):
                seq.append(rng.choice(distractors))
            seq.append(op)
        seq.append(23)  # QUERY
        rows.append(seq)
        labels.append(cur)

    max_len = max(len(r) for r in rows)
    dev = device or torch.device("cpu")
    x = torch.zeros(batch_size, max_len, dtype=torch.long, device=dev)
    y = torch.tensor(labels, dtype=torch.long, device=dev)
    for i, r in enumerate(rows):
        x[i, : len(r)] = torch.tensor(r, dtype=torch.long, device=dev)
    return x, y


def build_epistemic_voi_episode(
    seed: int = 0,
    query_cost: float = 0.25,
    reliability: float = 0.90,
    ambiguous: bool = True,
) -> Dict[str, Any]:
    """Regime III: Pair incomplete state observation with Palantiri exact finite-horizon Bellman DP."""
    rng = random.Random(seed)
    states_pool = [0, 1, 2, 3]
    true_state = rng.choice(states_pool)
    feasible = [true_state, (true_state + 1) % 4] if ambiguous else [true_state]
    belief = {s: (1.0 / len(feasible) if s in feasible else 0.0) for s in states_pool}

    # Exact Bellman DP via Palantiri over belief states: ("init", "obs_s0", "obs_s1", "done")
    s0, s1 = feasible[0], feasible[-1]
    dp_states = ["init", "obs0", "obs1", "done"]
    actions = ["ANSWER", "QUERY", "ABSTAIN"]

    def trans(st: str, act: str) -> Dict[str, float]:
        if st == "done" or act in ("ANSWER", "ABSTAIN"):
            return {"done": 1.0}
        if st == "init" and act == "QUERY":
            # Observation matching feasible[0] occurs w.p. 0.5 in uniform binary ambiguity
            return {"obs0": 0.5, "obs1": 0.5} if len(feasible) == 2 else {"obs0": 1.0}
        return {"done": 1.0}

    def reward(st: str, act: str, nst: str) -> float:
        if st == "done":
            return 0.0
        if act == "ABSTAIN":
            return 0.0
        if act == "QUERY":
            return -query_cost if st == "init" else -1.0
        if act == "ANSWER":
            if st == "init":
                return 1.0 / len(feasible)
            # After noisy channel reliability
            return reliability if len(feasible) == 2 else 1.0
        return 0.0

    dp_res = Palantiri.solve_bellman_dp(
        dp_states,
        actions,
        trans,
        reward,
        terminal_fn=lambda s: s == "done",
        horizon=2,
        gamma=1.0,
        initial_state="init",
    )
    return {
        "true_state": true_state,
        "feasible": feasible,
        "belief": belief,
        "query_cost": query_cost,
        "reliability": reliability,
        "dp_optimal_action": dp_res["optimal_first_action"],
        "dp_optimal_value": float(dp_res["optimal_value"]),
    }


def build_geometry_dynamics_task(
    regime: str,
    dim: int = 4,
    num_ops: int = 4,
    train_depth: int = 2,
    test_depth: int = 12,
    n_train: int = 128,
    n_test: int = 128,
    seed: int = 0,
) -> Dict[str, Any]:
    """Regime IV: Clean mathematical/dynamical systems isolating geometry inductive biases & limits."""
    gen = torch.Generator().manual_seed(seed)
    ops: List[torch.Tensor] = []

    if regime == "discrete_merge":
        for k in range(num_ops):
            m = torch.zeros(dim, dim)
            targets = torch.randint(0, dim, (dim,), generator=gen)
            if k == 0 and dim >= 2:
                targets[1] = targets[0]  # explicit 2-to-1 merge
            for col in range(dim):
                m[targets[col], col] = 1.0
            ops.append(m)
    elif regime == "so_rotation":
        for _ in range(num_ops):
            a = torch.randn(dim, dim, generator=gen)
            q, _ = torch.linalg.qr(a)
            if torch.det(q) < 0:
                q[:, 0] *= -1.0
            ops.append(q)
    elif regime == "mixed_dual_cone":
        dp = max(2, dim // 2)
        ds = dim - dp
        for k in range(num_ops):
            a = torch.randn(dp, dp, generator=gen)
            q, _ = torch.linalg.qr(a)
            s = torch.zeros(ds, ds)
            t = torch.randint(0, ds, (ds,), generator=gen)
            if k == 0 and ds >= 2:
                t[1] = t[0]
            for c in range(ds):
                s[t[c], c] = 1.0
            m = torch.zeros(dim, dim)
            m[:dp, :dp] = q
            m[dp:, dp:] = s
            ops.append(m)
    elif regime == "signed_merge_ce16":
        for _ in range(num_ops):
            m = torch.zeros(dim, dim)
            for col in range(dim):
                row = int(torch.randint(0, max(1, dim // 2), (1,), generator=gen).item())
                sign = 1.0 if col % 2 == 0 else -1.0
                m[row, col] = sign
            ops.append(m)
    elif regime == "non_normal_jordan":
        for k in range(num_ops):
            j = 0.85 * torch.eye(dim)
            for idx in range(dim - 1):
                j[idx, idx + 1] = 2.0 + 0.25 * k
            ops.append(j)
    else:
        raise ValueError(f"Unknown dynamics regime: {regime}")

    def _roll(n: int, depth: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if regime == "discrete_merge":
            idx0 = torch.randint(0, dim, (n,), generator=gen)
            x0 = torch.zeros(n, dim)
            x0[torch.arange(n), idx0] = 1.0
        else:
            x0 = torch.randn(n, dim, generator=gen)
            x0 = x0 / x0.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        seq = torch.randint(0, num_ops, (n, depth), generator=gen)
        cur = x0.clone()
        for t in range(depth):
            for i in range(n):
                cur[i] = ops[int(seq[i, t].item())] @ cur[i]
        return x0, seq, cur

    x_tr, s_tr, y_tr = _roll(n_train, train_depth)
    x_te, s_te, y_te = _roll(n_test, test_depth)
    return {"regime": regime, "ops": ops, "train": (x_tr, s_tr, y_tr), "test": (x_te, s_te, y_te)}


def build_continual_retention_tasks(
    regime: str = "orthogonal_low_rank",
    in_dim: int = 32,
    num_tasks: int = 3,
    classes_per_task: int = 4,
    n_samples: int = 192,
    seed: int = 0,
) -> List[Dict[str, Any]]:
    """Regime V: Sequential tasks testing Memoryless DSR across orthogonal vs correlated geometries."""
    gen = torch.Generator().manual_seed(seed)
    tasks: List[Dict[str, Any]] = []
    if regime == "orthogonal_low_rank":
        basis, _ = torch.linalg.qr(torch.randn(in_dim, in_dim, generator=gen))
        sub_dim = max(4, min(6, in_dim // num_tasks))
        for t in range(num_tasks):
            block = basis[:, t * sub_dim : (t + 1) * sub_dim]
            z = torch.randn(n_samples, sub_dim, generator=gen)
            w_true = torch.randn(sub_dim, classes_per_task, generator=gen)
            y = (z @ w_true).argmax(dim=-1) + t * classes_per_task
            x = z @ block.t()
            tasks.append({"task_id": t, "x": x, "y": y, "num_classes": num_tasks * classes_per_task})
    elif regime == "moderate_overlap":
        # Partial low-rank subspace sharing controlled 25% directional overlap across tasks
        basis, _ = torch.linalg.qr(torch.randn(in_dim, in_dim, generator=gen))
        sub_dim = max(4, min(6, in_dim // max(2, num_tasks)))
        shared_dim = max(1, sub_dim // 3)
        shared_block = basis[:, :shared_dim]
        rem_dim = sub_dim - shared_dim
        for t in range(num_tasks):
            priv_start = shared_dim + t * rem_dim
            priv_block = basis[:, priv_start : priv_start + rem_dim]
            comb = torch.cat([shared_block, priv_block], dim=1)
            z = torch.randn(n_samples, comb.shape[1], generator=gen)
            w_true = torch.randn(comb.shape[1], classes_per_task, generator=gen)
            y = (z @ w_true).argmax(dim=-1) + t * classes_per_task
            x = z @ comb.t()
            tasks.append({"task_id": t, "x": x, "y": y, "num_classes": num_tasks * classes_per_task})
    elif regime == "correlated_high_rank":
        # Shared high-rank background subspace + task-specific directional signal
        shared = torch.randn(in_dim, in_dim, generator=gen) * 0.20
        for t in range(num_tasks):
            sig = torch.randn(in_dim, classes_per_task, generator=gen)
            z = torch.randn(n_samples, in_dim, generator=gen)
            logits = (z @ sig)
            y = logits.argmax(dim=-1) + t * classes_per_task
            x = z / z.norm(dim=-1, keepdim=True).clamp(min=1e-6) + 0.05 * (z @ shared)
            tasks.append({"task_id": t, "x": x, "y": y, "num_classes": num_tasks * classes_per_task})
    else:
        raise ValueError(f"Unknown continual regime: {regime}")
    return tasks


def audit_benchmark_integrity(worlds_per_cell: int = 4) -> Dict[str, Any]:
    """Run Palantiri Truth Firewall, oracle, shortcut ceiling, split disjointness, and Bellman DP audits."""
    train = sample_execution_dataset("train", depths=(1, 2, 3), worlds_per_cell=worlds_per_cell, start_world_id=0)
    dev = sample_execution_dataset("dev", depths=(1, 2, 3), worlds_per_cell=worlds_per_cell, start_world_id=10000)
    confirm = sample_execution_dataset("confirm", depths=(4, 8), worlds_per_cell=worlds_per_cell, start_world_id=20000)

    truth_leaks = 0
    oracle_exact = 0
    total_views = 0
    constant_joint = 0
    last_row_joint = 0
    total_families = 0

    all_sigs: Dict[str, set[str]] = {"train": set(), "dev": set(), "confirm": set()}
    for split_name, split_data in (("train", train), ("dev", dev), ("confirm", confirm)):
        for fam in split_data:
            total_families += 1
            const_ok = True
            last_ok = True
            for v in fam["views"]:
                total_views += 1
                txt = bytes(v["input_ids"]).decode("latin1", errors="ignore")
                if detect_truth_leaks(txt):
                    truth_leaks += 1
                res = public_oracle_solve(v["input_ids"])
                if res["identifiable"] and res["target"] == v["target"]:
                    oracle_exact += 1
                all_sigs[split_name].add(v["canonical_sig"])
                if v["target"] != 65:
                    const_ok = False
                # Last fact dst is located right before SEP_TOK - 2 (..., src, op, dst, rsep, SEP, ...)
                sep_i = v["input_ids"].index(SEP_TOK)
                last_dst = v["input_ids"][sep_i - 2] if sep_i >= 2 else -1
                if v["target"] != last_dst:
                    last_ok = False
            if const_ok:
                constant_joint += 1
            if last_ok:
                last_row_joint += 1

    overlap_td = len(all_sigs["train"] & all_sigs["dev"])
    overlap_tc = len(all_sigs["train"] & all_sigs["confirm"])
    overlap_dc = len(all_sigs["dev"] & all_sigs["confirm"])

    voi_ambig = build_epistemic_voi_episode(seed=7, query_cost=0.10, reliability=0.95, ambiguous=True)
    voi_certain = build_epistemic_voi_episode(seed=7, query_cost=0.10, reliability=0.95, ambiguous=False)
    voi_expensive = build_epistemic_voi_episode(seed=7, query_cost=0.70, reliability=0.95, ambiguous=True)

    diag_train = detect_diagonal_schedule([v for f in train for v in f["views"]])
    passed = (
        truth_leaks == 0
        and oracle_exact == total_views
        and constant_joint == 0
        and last_row_joint == 0
        and overlap_td == 0
        and overlap_tc == 0
        and overlap_dc == 0
        and not diag_train
        and voi_ambig["dp_optimal_action"] == "QUERY"
        and voi_certain["dp_optimal_action"] == "ANSWER"
        and voi_expensive["dp_optimal_action"] == "ANSWER"
    )
    return {
        "passed": passed,
        "truth_leaks": truth_leaks,
        "oracle_exact": oracle_exact,
        "total_views": total_views,
        "constant_4view_joint": constant_joint,
        "last_row_4view_joint": last_row_joint,
        "split_overlaps": {"train_dev": overlap_td, "train_confirm": overlap_tc, "dev_confirm": overlap_dc},
        "diagonal_schedule_aliasing": diag_train,
        "bellman_voi_actions": {
            "ambig_cheap": voi_ambig["dp_optimal_action"],
            "certain_cheap": voi_certain["dp_optimal_action"],
            "ambig_expensive": voi_expensive["dp_optimal_action"],
        },
    }
