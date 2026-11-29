"""Scaled transformation environments & HEXCORE-Curator minimal curriculum oracle."""

from __future__ import annotations

from itertools import product
import random
from typing import Any

import torch

from research.xfactor_discovery_001.algebra_analyzer import (
    analyze_ambient_centralizer,
    analyze_kernel_image,
    analyze_parikh_gauge,
)
from research.xfactor_discovery_001.environments import (
    DataSplit,
    TransformationSystem,
    get_environment,
)


def build_scaled_environments() -> dict[str, TransformationSystem]:
    s4_natural = get_environment("s4_natural")
    c4_cycle = get_environment("c4_cycle")

    s5_natural = TransformationSystem(
        name="s5_natural",
        description="Natural action of S_5 on 5 states (k=4 > L=2, trivial ambient centralizer)",
        state_size=5,
        alphabet=("a", "b", "c", "d"),
        operators={
            "a": (1, 2, 3, 4, 0),  # 5-cycle
            "b": (1, 0, 2, 3, 4),  # (0 1)
            "c": (0, 2, 1, 3, 4),  # (1 2)
            "d": (4, 3, 2, 1, 0),  # reversal involution
        },
        is_group=True,
        abstract_group="S_5 (natural)",
    )

    aperiodic_n8 = TransformationSystem(
        name="aperiodic_n8",
        description="8-state irreversible aperiodic monoid (clamped shifts + double merges)",
        state_size=8,
        alphabet=("a", "b", "c", "d"),
        operators={
            "a": (1, 2, 3, 4, 5, 6, 7, 7),
            "b": (0, 0, 1, 2, 3, 4, 5, 6),
            "c": (0, 0, 2, 2, 4, 5, 6, 7),
            "d": (0, 1, 2, 3, 4, 4, 6, 6),
        },
        is_group=False,
        abstract_group="Aperiodic(n=8)",
    )

    mixed_n8 = TransformationSystem(
        name="mixed_n8",
        description="8-state mixed invertible bijections (a,c,d) + rank-6 projection (b)",
        state_size=8,
        alphabet=("a", "b", "c", "d"),
        operators={
            "a": (1, 2, 3, 4, 5, 6, 7, 0),  # rank-8 cycle
            "b": (0, 0, 2, 3, 4, 4, 6, 7),  # rank-6 merge {0,1}->0, {4,5}->4
            "c": (1, 0, 3, 2, 5, 4, 7, 6),  # rank-8 pair-swap
            "d": (0, 2, 1, 4, 3, 6, 5, 7),  # rank-8 inner swap
        },
        is_group=False,
        abstract_group="Mixed(n=8)",
    )

    return {
        "s4_natural": s4_natural,
        "s5_natural": s5_natural,
        "c4_cycle": c4_cycle,
        "aperiodic_n8": aperiodic_n8,
        "mixed_n8": mixed_n8,
    }


def make_len2_words(env: TransformationSystem, sabotage: bool = False) -> list[tuple[str, ...]]:
    if sabotage and env.name == "mixed_n8":
        # `a` ONLY appears immediately before rank-6 projection `b`
        words = [("a", "b"), ("b",), ("c",), ("d",)]
        for s1 in ("b", "c", "d"):
            for s2 in ("b", "c", "d"):
                words.append((s1, s2))
        return words
    return list(product(env.alphabet, repeat=2))


def sample_words_of_length(
    env: TransformationSystem, length: int, max_words: int = 64, seed: int = 123
) -> list[tuple[str, ...]]:
    total = len(env.alphabet) ** length
    if total <= max_words:
        return list(product(env.alphabet, repeat=length))
    rng = random.Random(seed + 97 * length)
    seen: set[tuple[str, ...]] = set()
    out: list[tuple[str, ...]] = []
    while len(out) < max_words:
        w = tuple(rng.choice(env.alphabet) for _ in range(length))
        if w not in seen:
            seen.add(w)
            out.append(w)
    return out


def words_to_tensor_obs(
    env: TransformationSystem,
    words: list[tuple[str, ...]],
    device: torch.device,
) -> dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Group (x, word_ids, y) tensors by word length for fast vectorized GPU ops."""
    sym_idx = {s: i for i, s in enumerate(env.alphabet)}
    grouped: dict[int, list[tuple[int, list[int], int]]] = {}
    for w in words:
        w_ids = [sym_idx[s] for s in w]
        L = len(w)
        bucket = grouped.setdefault(L, [])
        for x in range(env.state_size):
            bucket.append((x, w_ids, env.apply_word(w, x)))

    out: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for L, items in grouped.items():
        xs = torch.tensor([t[0] for t in items], dtype=torch.long, device=device)
        ws = torch.tensor([t[1] for t in items], dtype=torch.long, device=device)
        ys = torch.tensor([t[2] for t in items], dtype=torch.long, device=device)
        out[L] = (xs, ws, ys)
    return out


def hexcore_curator_augment(
    env: TransformationSystem, initial_words: list[tuple[str, ...]]
) -> tuple[list[tuple[str, ...]], list[tuple[str, ...]], dict[str, Any]]:
    """Automated minimal algebraic curriculum oracle.

    Diagnoses Parikh-SNF torsion/nullity, ambient centralizer g-torsion, and
    kernel-image separation, then injects the shortest word(s) Delta W* needed
    to eliminate algebraic gauge & kernel obstructions.
    """
    cur_words = list(dict.fromkeys(initial_words))
    added: list[tuple[str, ...]] = []

    def _audit(words: list[tuple[str, ...]]) -> dict[str, Any]:
        obs = [(x, w, env.apply_word(w, x)) for w in words for x in range(env.state_size)]
        sp = DataSplit(
            name="curator_tmp",
            env_name=env.name,
            train_words=words,
            train_obs=obs,
            test_unseen_len2=[],
            test_len3=[],
            test_len4=[],
        )
        p_ed = analyze_parikh_gauge(words, env.alphabet, learned_ed=True)
        p_fix = analyze_parikh_gauge(words, env.alphabet, learned_ed=False)
        cent = analyze_ambient_centralizer(env, {len(w) for w in words})
        ki = analyze_kernel_image(env, sp)
        return {"p_ed": p_ed, "p_fix": p_fix, "cent": cent, "ki": ki}

    info = _audit(cur_words)
    candidates = [(s,) for s in env.alphabet] + list(product(env.alphabet, repeat=2))

    # Iteratively fix any kernel-image, centralizer, or Parikh-SNF obstruction
    for _ in range(len(env.alphabet) + 2):
        p_ed, p_fix, cent, ki = info["p_ed"], info["p_fix"], info["cent"], info["ki"]
        need_ki = not ki["kernel_image_identifiable"]
        need_cent = cent.get("has_centralizer_obstruction", False)
        need_parikh = (
            p_ed["continuous_scale_nullity"] > 0
            or bool(p_ed["torsion_factors"])
            or p_fix["continuous_scale_nullity"] > 0
            or bool(p_fix["torsion_factors"])
        )
        if not (need_ki or need_cent or need_parikh):
            break

        best_w: tuple[str, ...] | None = None
        best_score: tuple[int, int, int, int] | None = None
        cur_set = set(cur_words)

        for cand in candidates:
            if cand in cur_set:
                continue
            trial_info = _audit(cur_words + [cand])
            t_ki_bad = (
                len(trial_info["ki"]["uncovered_inputs"])
                + sum(len(v) for v in trial_info["ki"]["unseparated_outputs"].values())
            )
            t_cent_bad = int(trial_info["cent"].get("g_torsion_count", 1))
            t_parikh_bad = (
                trial_info["p_ed"]["continuous_scale_nullity"]
                + len(trial_info["p_ed"]["torsion_factors"])
                + trial_info["p_fix"]["continuous_scale_nullity"]
                + len(trial_info["p_fix"]["torsion_factors"])
            )
            score = (len(cand), t_ki_bad, t_cent_bad, t_parikh_bad)
            if best_score is None or score < best_score:
                best_score = score
                best_w = cand

        if best_w is None:
            break
        cur_words.append(best_w)
        added.append(best_w)
        info = _audit(cur_words)

    return cur_words, added, {
        "final_snf_ed": info["p_ed"]["snf_invariant_factors"],
        "final_nullity_ed": info["p_ed"]["continuous_scale_nullity"],
        "final_snf_fixed": info["p_fix"]["snf_invariant_factors"],
        "final_g_torsion": info["cent"].get("g_torsion_count"),
        "final_ki_identifiable": info["ki"]["kernel_image_identifiable"],
    }
