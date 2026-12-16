#!/usr/bin/env python3
"""
HEXCORE Gen C-V10 (§3): Curator v3 — Anti-Memorization Continuous Generators,
Canonical OOD Split Firewall & Competence-Frontier Curriculum.

Eliminates §0 Defect #4 (small discrete grids causing lookup memorization):
  - Every generator spans >> 10^5 unique underlying parameter/structure tuples.
  - §3.1.1 Algebraic & Group Composition: variable modulus M in [5, 97] (unseen moduli held out),
           variable operator sets/arities, train depths d in [1, 4] -> OOD depths d in [5, 10].
  - §3.1.2 Continuous VOI Decision: continuous (p, cost, r_correct, r_wrong, r_abstain) with
           p in [0.05, 0.99], cost in [0.01, 1.25], near-threshold (|Delta U| in [0.01, 0.04])
           and clear-margin cases, randomized surface phrasings, disjoint held-out (p_eff, cost) OOD.
  - §3.1.3 Stateful World / Program Execution: variable key namespaces (never fixed K0/K1/K2!),
           lengths 5..64 ops, branching conditionals, multi-hop pointer dereferencing, overwrites & erasures.
  - §3.2   Symbol- & Format-Invariant Canonical Hash Firewall guaranteeing STRICT 0 overlap across
           train / dev / confirm / ood_transfer, plus Competence-Frontier Active Curriculum (25%-75%)
           paired ALWAYS with a mandatory same-task-family uniform random baseline!
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple


# ===========================================================================
# §3.2 Symbol- & Format-Invariant Canonical Hashing Firewall
# ===========================================================================
def canonical_hash(family: str, canonical_structure: Any) -> str:
    """
    Computes a strictly symbol-invariant & format-invariant canonical SHA-256 signature.
    All surface variable names, key aliases, whitespace, and phrasing templates MUST be
    stripped before calling `canonical_hash` so renamed duplicates collide on the exact hash!
    """
    payload = json.dumps({"f": family, "s": canonical_structure}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class CanonicalOODFirewall:
    """
    Enforces strict ZERO canonical-hash overlap across `train`, `dev`, `confirm`, and `ood_transfer`.
    """

    def __init__(self) -> None:
        self.splits: Dict[str, Set[str]] = {
            "train": set(),
            "dev": set(),
            "confirm": set(),
            "ood_transfer": set(),
        }
        self._all_seen: Dict[str, str] = {}

    def register(self, split: str, c_hash: str) -> bool:
        """Returns True if cleanly registered without cross-split leakage, False if already claimed."""
        if split not in self.splits:
            raise ValueError(f"Invalid split: {split}")
        if c_hash in self._all_seen:
            return False
        self._all_seen[c_hash] = split
        self.splits[split].add(c_hash)
        return True

    def verify_zero_overlap(self) -> Dict[str, Any]:
        names = list(self.splits.keys())
        overlaps: Dict[str, int] = {}
        total_overlap = 0
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                ov = len(self.splits[names[i]] & self.splits[names[j]])
                overlaps[f"{names[i]}_x_{names[j]}"] = ov
                total_overlap += ov
        return {
            "counts": {k: len(v) for k, v in self.splits.items()},
            "pairwise_overlaps": overlaps,
            "total_cross_split_overlap": total_overlap,
            "firewall_clean": total_overlap == 0,
        }


# ===========================================================================
# §3.1.1 High-Entropy Algebraic & Group Composition Generator (>> 10^6 tuples)
# ===========================================================================
ALL_MODULI = [m for m in range(5, 98)]  # 93 distinct moduli (never fixed Mod13!)
OOD_MODULI = {m for m in ALL_MODULI if m % 7 == 0 or m in {79, 83, 89, 97}}  # 17 held-out unseen moduli
TRAIN_MODULI = [m for m in ALL_MODULI if m not in OOD_MODULI]

OP_TYPES = ("add_c", "mul_a", "aff_ab", "sq_add", "sub_c")


def _apply_alg_op(x: int, op: Tuple[str, int, int], M: int) -> int:
    kind, a, b = op
    if kind == "add_c":
        return (x + a) % M
    if kind == "mul_a":
        return (x * a) % M
    if kind == "aff_ab":
        return (a * x + b) % M
    if kind == "sq_add":
        return (x * x + a) % M
    if kind == "sub_c":
        return (x - a) % M
    raise ValueError(kind)


def sample_algebraic_episode(rng: random.Random, *, ood: bool = False) -> Dict[str, Any]:
    """
    Train: M in TRAIN_MODULI (76 moduli), depth d in [1, 4], ops in {add_c, mul_a, aff_ab, sub_c}.
    OOD:   M in OOD_MODULI (17 unseen moduli) OR unseen depth d in [5, 10] OR unseen op `sq_add`.
    Underlying distinct tuple space >> 10^8!
    """
    if ood:
        M = rng.choice(sorted(OOD_MODULI))
        depth = rng.randint(5, 10)
        allowed_ops = OP_TYPES  # Includes unseen sq_add composition!
    else:
        M = rng.choice(TRAIN_MODULI)
        depth = rng.randint(1, 4)
        allowed_ops = ("add_c", "mul_a", "aff_ab", "sub_c")

    x0 = rng.randrange(M)
    ops = []
    cur = x0
    for _ in range(depth):
        kind = rng.choice(allowed_ops)
        a = rng.randrange(1, M)
        b = rng.randrange(M) if kind == "aff_ab" else 0
        ops.append((kind, a, b))
        cur = _apply_alg_op(cur, (kind, a, b), M)

    # Randomize surface operator symbols so canonical_hash strips symbol aliases!
    sym_pool = [f"OP_{rng.randrange(100, 999)}" for _ in range(depth)]
    prompt = f"MOD={M} | INIT={x0} | " + " ; ".join(
        f"{sym}:{k}({a},{b})" for sym, (k, a, b) in zip(sym_pool, ops)
    )
    c_hash = canonical_hash("algebraic_comp", {"M": M, "x0": x0, "ops": ops})
    return {
        "family": "algebraic_comp",
        "depth": depth,
        "ood": ood,
        "modulus": M,
        "canonical_hash": c_hash,
        "prompt": prompt,
        "target": cur,
        "canonical_tuple": (M, x0, tuple(ops)),
    }


# ===========================================================================
# §3.1.2 Continuous VOI Decision Generator (>> 10^7 tuples, Disjoint OOD)
# ===========================================================================
VOI_PHRASINGS_TRAIN = (
    "Prior P(A)={p:.4f}. Query costs {c:.4f} (reliability {q:.2f}). Payoffs: +{rc:.2f}/-{rw:.2f}, abstain +{ra:.2f}.",
    "Belief A={p:.4f}; sensor fee={c:.4f} (acc={q:.2f}); win=+{rc:.2f}, loss=-{rw:.2f}, pass=+{ra:.2f}.",
    "Estimate P(A)={p:.4f} | fee={c:.4f} | q={q:.2f} | R=+{rc:.2f}, W=-{rw:.2f}, Abs=+{ra:.2f}.",
)
VOI_PHRASINGS_OOD = (
    "Unseen template -> odds P(option_1)={p:.4f}; oracle price {c:.4f} (q={q:.2f}); reward +{rc:.2f}, penalty -{rw:.2f}, defer +{ra:.2f}.",
    "Decision slate: confidence={p:.4f}, audit_fee={c:.4f}, audit_acc={q:.2f}, payoffs=(+{rc:.2f}, -{rw:.2f}, +{ra:.2f}).",
)


def exact_voi_action_and_margin(
    p: float, cost: float, q: float, rc: float, rw: float, ra: float
) -> Tuple[str, float, Dict[str, float]]:
    """Computes exact Bayes expected utilities for ANSWER:A, ANSWER:B, ABSTAIN, and QUERY(sensor)."""
    u_a = p * rc - (1.0 - p) * rw
    u_b = (1.0 - p) * rc - p * rw
    u_abs = ra

    # Exact post-query expected utility for reliability q sensor
    p_z1 = p * q + (1.0 - p) * (1.0 - q)
    p_z0 = 1.0 - p_z1
    p1 = (p * q) / max(1e-12, p_z1)
    p0 = (p * (1.0 - q)) / max(1e-12, p_z0)
    v1 = max(p1 * rc - (1.0 - p1) * rw, (1.0 - p1) * rc - p1 * rw, ra)
    v0 = max(p0 * rc - (1.0 - p0) * rw, (1.0 - p0) * rc - p0 * rw, ra)
    u_q = p_z1 * v1 + p_z0 * v0 - cost

    utils = {"ANSWER:A": u_a, "ANSWER:B": u_b, "ABSTAIN": u_abs, "QUERY": u_q}
    ranked = sorted(utils.items(), key=lambda kv: kv[1], reverse=True)
    best_act = ranked[0][0]
    margin = ranked[0][1] - ranked[1][1]
    return best_act, margin, utils


def sample_continuous_voi_episode(
    rng: random.Random, *, ood: bool = False, near_threshold: bool = False
) -> Dict[str, Any]:
    """
    Continuous (p, cost, r_correct, r_wrong, r_abstain) across:
      p in [0.05, 0.99], cost in [0.01, 1.25], q in {0.80, 0.90, 0.96, 1.00}.
    OOD holds out disjoint (p_eff, cost) quadrant: p_eff in [0.68, 0.84] & cost in [0.35, 0.72]
    PLUS unseen surface phrasings!
    """
    for _ in range(300):
        if ood:
            p_eff = round(rng.uniform(0.68, 0.84), 4)
            p = p_eff if rng.random() < 0.5 else round(1.0 - p_eff, 4)
            cost = round(rng.uniform(0.35, 0.72), 4)
        else:
            p = round(rng.uniform(0.05, 0.99), 4)
            cost = round(rng.uniform(0.01, 1.25), 4)
            p_eff = max(p, 1.0 - p)
            # Exclude OOD quadrant cleanly from train/dev!
            if 0.68 <= p_eff <= 0.84 and 0.35 <= cost <= 0.72:
                continue

        q = rng.choice((0.80, 0.90, 0.96, 1.00))
        rc = round(rng.uniform(0.60, 2.50), 3)
        rw = round(rng.uniform(0.60, 2.50), 3)
        ra = round(rng.uniform(0.05, 0.45 * rc), 3)
        act, margin, utils = exact_voi_action_and_margin(p, cost, q, rc, rw, ra)
        if near_threshold and not (0.01 <= margin <= 0.04):
            continue
        if (not near_threshold) and margin < 0.04:
            continue

        tmpl = rng.choice(VOI_PHRASINGS_OOD if ood else VOI_PHRASINGS_TRAIN)
        prompt = tmpl.format(p=p, c=cost, q=q, rc=rc, rw=rw, ra=ra)
        # Canonical hash strips phrasing template and quantizes continuous params cleanly
        c_hash = canonical_hash(
            "continuous_voi",
            {"p": round(p, 4), "c": round(cost, 4), "q": q, "rc": rc, "rw": rw, "ra": ra},
        )
        return {
            "family": "continuous_voi",
            "depth": 2 if near_threshold else 1,
            "ood": ood,
            "near_threshold": near_threshold,
            "canonical_hash": c_hash,
            "prompt": prompt,
            "target": act,
            "margin": round(margin, 5),
            "params": {"p": p, "cost": cost, "q": q, "rc": rc, "rw": rw, "ra": ra},
            "utilities": {k: round(v, 5) for k, v in utils.items()},
        }
    raise RuntimeError("Failed to sample continuous VOI episode")


# ===========================================================================
# §3.1.3 Stateful World / Program Execution Generator (Dynamic Namespaces, 5..64 ops)
# ===========================================================================
KEY_PREFIXES = ("alpha", "bravo", "cobalt", "delta", "ember", "frost", "gamma", "helios", "ion", "jade", "krypton", "lumen")


def sample_stateful_program_episode(rng: random.Random, *, ood: bool = False) -> Dict[str, Any]:
    """
    Variable key namespaces (NEVER fixed K0/K1/K2!), lengths 5..64 ops,
    supports SET, OVERWRITE, ERASE (tombstone), BRANCH_IF_EQ, and multi-hop DEREF (pointer chains)!
    """
    n_ops = rng.randint(33, 64) if ood else rng.randint(5, 32)
    n_keys = rng.randint(6, 12)
    # Random dynamic key namespace per episode
    ns_tag = rng.randrange(100, 999)
    keys = [f"{rng.choice(KEY_PREFIXES)}_{ns_tag}_{i}" for i in range(n_keys)]
    # Canonical key IDs strip surface namespace names so renamed duplicates have IDENTICAL hash!
    canon_key = {k: i for i, k in enumerate(keys)}
    val_pool = [f"V{i}" for i in range(1, 20)]

    mem: Dict[str, Optional[str]] = {}
    ptr: Dict[str, str] = {}
    ops_text: List[str] = []
    canon_ops: List[Tuple[Any, ...]] = []

    for step in range(n_ops):
        op_kind = rng.choices(
            ("SET", "OVERWRITE", "ERASE", "BRANCH_SET", "PTR_LINK"),
            weights=(35, 25, 15, 15, 10),
        )[0]
        k = rng.choice(keys)
        if op_kind == "SET" or (op_kind == "OVERWRITE" and not mem):
            v = rng.choice(val_pool)
            mem[k] = v
            ops_text.append(f"SET {k}={v}")
            canon_ops.append(("SET", canon_key[k], v))
        elif op_kind == "OVERWRITE":
            live_k = rng.choice(list(mem.keys()))
            v = rng.choice(val_pool)
            mem[live_k] = v
            ops_text.append(f"SET {live_k}={v}")
            canon_ops.append(("SET", canon_key[live_k], v))
        elif op_kind == "ERASE":
            live = [kk for kk, vv in mem.items() if vv is not None]
            target_k = rng.choice(live) if live else k
            mem[target_k] = None
            ops_text.append(f"ERASE {target_k}")
            canon_ops.append(("ERASE", canon_key[target_k]))
        elif op_kind == "BRANCH_SET":
            cond_k = rng.choice(keys)
            cmp_v = rng.choice(val_pool)
            dst_k = rng.choice(keys)
            new_v = rng.choice(val_pool)
            if mem.get(cond_k) == cmp_v:
                mem[dst_k] = new_v
            ops_text.append(f"IF {cond_k}=={cmp_v} THEN SET {dst_k}={new_v}")
            canon_ops.append(("IF", canon_key[cond_k], cmp_v, canon_key[dst_k], new_v))
        else:  # PTR_LINK (multi-hop pointer dereferencing!)
            src_k, dst_k = rng.sample(keys, 2)
            ptr[src_k] = dst_k
            ops_text.append(f"LINK {src_k}->{dst_k}")
            canon_ops.append(("LINK", canon_key[src_k], canon_key[dst_k]))

    # Query either direct key or 2-hop pointer dereference
    q_k = rng.choice(keys)
    visited = set()
    cur_k = q_k
    hops = 0
    while cur_k in ptr and cur_k not in visited and hops < 3:
        visited.add(cur_k)
        cur_k = ptr[cur_k]
        hops += 1
    ans = mem.get(cur_k)
    target = "ERASED_NONE" if ans is None else ans

    c_hash = canonical_hash("stateful_world", {"ops": canon_ops, "q": canon_key[q_k]})
    return {
        "family": "stateful_world",
        "depth": n_ops,
        "ood": ood,
        "hops": hops,
        "canonical_hash": c_hash,
        "prompt": " ; ".join(ops_text) + f" | DEREF {q_k}?",
        "target": target,
    }


# ===========================================================================
# §3.2 Competence-Frontier Active Curriculum + Mandatory Uniform Control
# ===========================================================================
class CuratorV3FrontierSampler:
    """
    Tracks rolling EMA competence per (family, depth_bucket) and oversamples the
    [25%, 75%] competence frontier (avoiding already-mastered >85% and unlearnable <15% buckets).
    Always exposes `sample_uniform_control()` over the EXACT same task family!
    """

    def __init__(self, buckets: Sequence[str], ema_alpha: float = 0.2):
        self.buckets = list(buckets)
        self.ema_alpha = ema_alpha
        self.competence: Dict[str, float] = {b: 0.50 for b in self.buckets}
        self._seen: Dict[str, int] = {b: 0 for b in self.buckets}

    def update(self, bucket: str, accuracy: float) -> None:
        if self._seen.get(bucket, 0) == 0:
            self.competence[bucket] = accuracy
        else:
            prev = self.competence.get(bucket, 0.50)
            self.competence[bucket] = (1.0 - self.ema_alpha) * prev + self.ema_alpha * accuracy
        self._seen[bucket] = self._seen.get(bucket, 0) + 1

    def frontier_weights(self) -> Dict[str, float]:
        weights = {}
        for b in self.buckets:
            c = self.competence[b]
            if 0.25 <= c <= 0.75:
                # Peak weight right at the 50% learning frontier!
                w = 1.0 + 3.0 * (1.0 - 4.0 * abs(c - 0.50))
            else:
                w = 0.25  # Floor prevents catastrophic forgetting of mastered buckets
            weights[b] = max(0.25, w)
        Z = sum(weights.values())
        return {b: w / Z for b, w in weights.items()}

    def sample_frontier_bucket(self, rng: random.Random) -> str:
        ws = self.frontier_weights()
        bs = list(ws.keys())
        ps = [ws[b] for b in bs]
        return rng.choices(bs, weights=ps, k=1)[0]

    def sample_uniform_control_bucket(self, rng: random.Random) -> str:
        """Mandatory §3.2 same-task-family uniform random control."""
        return rng.choice(self.buckets)
