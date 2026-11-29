"""Zero-retraining inference on unfamiliar composite tasks from m demonstrations.

Given frozen learned operators {M_a} (and optional E, D) and ONLY m input-output
demonstrations {(x_i, y_i)} of an unseen composite operation w_new of length L,
infers w_new and predicts all remaining states x in X with ZERO weight updates.
"""

from __future__ import annotations

from itertools import product
import math
from typing import Any

from .environments import TransformationSystem
from .learners import TrainedModel, mat_eye, mat_mul, mat_vec


def _compose_matrix_word(model: TrainedModel, word: tuple[str, ...]) -> list[list[float]]:
    n = model.state_size
    assert model.operators is not None
    M = mat_eye(n)
    if not model.fixed_ed and model.E is not None:
        M = mat_mul(model.E, M)
    for sym in word:
        M = mat_mul(model.operators[sym], M)
    if not model.fixed_ed and model.D is not None:
        M = mat_mul(model.D, M)
    return M


def _round_operator_map(M: list[list[float]]) -> tuple[int, ...]:
    n = len(M)
    return tuple(max(range(n), key=lambda r: M[r][c]) for c in range(n))


def infer_composition_zero_retrain(
    model: TrainedModel,
    demos: list[tuple[int, int]],
    target_length: int,
    mode: str = "continuous_soft",
) -> tuple[str, ...] | None:
    """Infer an unseen word of length `target_length` from `demos` without retraining.

    Modes:
    - `continuous_soft`: scores candidate compositions w in Sigma^L using the
      frozen continuous matrices (MSE + NLL tie-breaker).
    - `rounded_mitm`: rounds each learned M_a to a discrete map X -> X and runs
      exact meet-in-the-middle search in O(k^{L/2}).
    """
    if model.operators is None:
        return None
    alpha = model.alphabet
    n = model.state_size

    if mode == "rounded_mitm":
        disc_ops = {sym: _round_operator_map(model.operators[sym]) for sym in alpha}
        half1 = target_length // 2
        half2 = target_length - half1
        words1 = list(product(alpha, repeat=half1))
        words2 = list(product(alpha, repeat=half2))

        def _apply_disc(w: tuple[str, ...], x: int) -> int:
            cur = x
            for s in w:
                cur = disc_ops[s][cur]
            return cur

        # Forward images on demo inputs
        fwd_table: dict[tuple[int, ...], tuple[str, ...]] = {}
        for w1 in words1:
            sig = tuple(_apply_disc(w1, x) for x, _ in demos)
            if sig not in fwd_table:
                fwd_table[sig] = w1

        # Backward match on demo targets
        for w2 in words2:
            # Build map from each state -> output under w2
            w2_map = tuple(_apply_disc(w2, s) for s in range(n))
            for sig1, w1 in fwd_table.items():
                if all(w2_map[sig1[idx]] == demos[idx][1] for idx in range(len(demos))):
                    return w1 + w2
        return None

    # Continuous matrix composition search (exact over Sigma^L for small L <= 4, k <= 4)
    best_word: tuple[str, ...] | None = None
    best_loss = float("inf")
    for w in product(alpha, repeat=target_length):
        M_w = _compose_matrix_word(model, w)
        loss = 0.0
        for x, y in demos:
            # Column x of M_w is prediction for one-hot e_x
            for i in range(n):
                tgt = 1.0 if i == y else 0.0
                diff = M_w[i][x] - tgt
                loss += diff * diff
        if loss < best_loss:
            best_loss = loss
            best_word = w
    return best_word


def evaluate_zero_retrain_curve(
    model: TrainedModel,
    env: TransformationSystem,
    test_words: list[tuple[str, ...]],
    demo_counts: tuple[int, ...] = (1, 2, 3, 4),
    mode: str = "continuous_soft",
) -> dict[str, Any]:
    """Measure held-out state prediction accuracy given m demos of unseen words."""
    n = env.state_size
    results: dict[str, dict[str, float]] = {}
    for m in demo_counts:
        if m >= n:
            continue
        heldout_correct = 0
        heldout_total = 0
        exact_word_match = 0
        for w in test_words:
            true_map = env.compose_word_map(w)
            demos = [(x, true_map[x]) for x in range(m)]
            inferred = infer_composition_zero_retrain(model, demos, len(w), mode=mode)
            if inferred == w:
                exact_word_match += 1
            for x in range(m, n):
                if inferred is None:
                    pred = 0
                else:
                    out = model.predict_probs(inferred, x)
                    pred = max(range(n), key=lambda idx: out[idx])
                if pred == true_map[x]:
                    heldout_correct += 1
                heldout_total += 1
        results[f"m={m}"] = {
            "heldout_state_acc": round(heldout_correct / max(1, heldout_total), 4),
            "exact_word_recovery_rate": round(exact_word_match / max(1, len(test_words)), 4),
        }
    return results
