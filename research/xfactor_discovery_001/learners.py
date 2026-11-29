"""Six learning & architectural paradigms (A1-A6) in pure Python 3.11.

All gradient-based models use fast analytical matrix backpropagation over
small state spaces (n <= 6) with zero external dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Any

from .algebra_analyzer import solve_exact_version_space
from .environments import DataSplit, TransformationSystem


# ---------------------------------------------------------------------------
# Pure-Python Small-Matrix Linear Algebra & Jacobi Singular Values
# ---------------------------------------------------------------------------

def mat_zeros(rows: int, cols: int) -> list[list[float]]:
    return [[0.0] * cols for _ in range(rows)]


def mat_eye(n: int) -> list[list[float]]:
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def mat_copy(A: list[list[float]]) -> list[list[float]]:
    return [row[:] for row in A]


def mat_mul(A: list[list[float]], B: list[list[float]]) -> list[list[float]]:
    r, m, c = len(A), len(A[0]), len(B[0])
    out = [[0.0] * c for _ in range(r)]
    for i in range(r):
        ai = A[i]
        oi = out[i]
        for k in range(m):
            aik = ai[k]
            if aik == 0.0:
                continue
            bk = B[k]
            for j in range(c):
                oi[j] += aik * bk[j]
    return out


def mat_vec(A: list[list[float]], v: list[float]) -> list[float]:
    return [sum(row[j] * v[j] for j in range(len(v))) for row in A]


def vec_outer_add(G: list[list[float]], a: list[float], b: list[float]) -> None:
    """G += a @ b^T in-place."""
    for i, ai in enumerate(a):
        if ai == 0.0:
            continue
        gi = G[i]
        for j, bj in enumerate(b):
            gi[j] += ai * bj


def matT_vec(A: list[list[float]], v: list[float]) -> list[float]:
    cols = len(A[0])
    out = [0.0] * cols
    for i, vi in enumerate(v):
        if vi == 0.0:
            continue
        ai = A[i]
        for j in range(cols):
            out[j] += ai[j] * vi
    return out


def frob_norm_sq(A: list[list[float]]) -> float:
    return sum(v * v for row in A for v in row)


def singular_values_jacobi(A: list[list[float]], max_sweeps: int = 40) -> list[float]:
    """Compute exact singular values of small matrix A via Jacobi on A^T A."""
    m = len(A)
    n = len(A[0])
    # Compute G = A^T A (symmetric n x n)
    G = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            s = sum(A[r][i] * A[r][j] for r in range(m))
            G[i][j] = s
            G[j][i] = s

    for _ in range(max_sweeps):
        # Find largest off-diagonal
        max_val = 0.0
        p, q = 0, 1
        for i in range(n):
            for j in range(i + 1, n):
                av = abs(G[i][j])
                if av > max_val:
                    max_val = av
                    p, q = i, j
        if max_val < 1e-13:
            break
        app, aqq, apq = G[p][p], G[q][q], G[p][q]
        tau = (aqq - app) / (2.0 * apq)
        t = (1.0 / (abs(tau) + math.sqrt(1.0 + tau * tau))) * (1.0 if tau >= 0 else -1.0)
        c = 1.0 / math.sqrt(1.0 + t * t)
        s = t * c
        G[p][p] = app - t * apq
        G[q][q] = aqq + t * apq
        G[p][q] = 0.0
        G[q][p] = 0.0
        for r in range(n):
            if r != p and r != q:
                grp, grq = G[r][p], G[r][q]
                G[r][p] = c * grp - s * grq
                G[p][r] = G[r][p]
                G[r][q] = s * grp + c * grq
                G[q][r] = G[r][q]

    svs = sorted((math.sqrt(max(0.0, G[i][i])) for i in range(n)), reverse=True)
    return svs


def col_softmax(Theta: list[list[float]], temp: float = 1.0) -> list[list[float]]:
    n = len(Theta)
    m = len(Theta[0])
    M = mat_zeros(n, m)
    inv_t = 1.0 / max(temp, 1e-6)
    for j in range(m):
        mx = max(Theta[i][j] * inv_t for i in range(n))
        exps = [math.exp(Theta[i][j] * inv_t - mx) for i in range(n)]
        s = sum(exps)
        for i in range(n):
            M[i][j] = exps[i] / s
    return M


def softmax_vec(logits: list[float]) -> list[float]:
    mx = max(logits)
    exps = [math.exp(v - mx) for v in logits]
    s = sum(exps)
    return [e / s for e in exps]


def _adam_step(
    params: dict[str, list[list[float]]],
    grads: dict[str, list[list[float]]],
    m_state: dict[str, list[list[float]]],
    v_state: dict[str, list[list[float]]],
    step: int,
    lr: float,
    weight_decay: float = 0.0,
    wd_keys: set[str] | None = None,
) -> None:
    b1, b2, eps = 0.9, 0.999, 1e-8
    b1_corr = 1.0 - b1 ** step
    b2_corr = 1.0 - b2 ** step
    for key, W in params.items():
        G = grads[key]
        M = m_state[key]
        V = v_state[key]
        apply_wd = weight_decay > 0.0 and (wd_keys is None or key in wd_keys)
        for i in range(len(W)):
            wi, gi, mi, vi = W[i], G[i], M[i], V[i]
            for j in range(len(wi)):
                g = gi[j] + (weight_decay * wi[j] if apply_wd else 0.0)
                m_new = b1 * mi[j] + (1.0 - b1) * g
                v_new = b2 * vi[j] + (1.0 - b2) * (g * g)
                mi[j] = m_new
                vi[j] = v_new
                m_hat = m_new / b1_corr
                v_hat = v_new / b2_corr
                wi[j] -= lr * m_hat / (math.sqrt(v_hat) + eps)


# ---------------------------------------------------------------------------
# Unified Model Result Container
# ---------------------------------------------------------------------------

@dataclass
class TrainedModel:
    paradigm: str
    algorithm: str
    env_name: str
    split_name: str
    seed: int
    alphabet: tuple[str, ...]
    state_size: int
    fixed_ed: bool
    E: list[list[float]] | None
    D: list[list[float]] | None
    operators: dict[str, list[list[float]]] | None
    mlp_weights: dict[str, Any] | None
    train_loss_final: float
    extra: dict[str, Any]

    def predict_probs(self, word: tuple[str, ...], x: int) -> list[float]:
        if self.paradigm == "A1_monolithic_mlp":
            return _mlp_forward_probs(self.mlp_weights, self.state_size, self.alphabet, word, x)
        assert self.operators is not None
        n = self.state_size
        vec = [0.0] * n
        vec[x] = 1.0
        if not self.fixed_ed and self.E is not None:
            vec = mat_vec(self.E, vec)
        for sym in word:
            vec = mat_vec(self.operators[sym], vec)
        if not self.fixed_ed and self.D is not None:
            vec = mat_vec(self.D, vec)
        return vec


def evaluate_model(model: TrainedModel, env: TransformationSystem, split: DataSplit) -> dict[str, Any]:
    """Evaluate training, unseen len2, len3, len4 accuracy and gauge/rank diagnostics."""
    n = env.state_size

    def _eval_obs(obs_list: list[tuple[int, tuple[str, ...], int]]) -> tuple[float, float]:
        if not obs_list:
            return 1.0, 0.0
        correct = 0
        mse_sum = 0.0
        for x, w, y in obs_list:
            out = model.predict_probs(w, x)
            pred = max(range(n), key=lambda idx: out[idx])
            if pred == y:
                correct += 1
            for i in range(n):
                tgt = 1.0 if i == y else 0.0
                diff = out[i] - tgt
                mse_sum += diff * diff
        return correct / len(obs_list), mse_sum / (2.0 * len(obs_list))

    def _eval_words(words: list[tuple[str, ...]]) -> tuple[float, float]:
        if not words:
            return float("nan"), float("nan")
        obs = [(x, w, env.apply_word(w, x)) for w in words for x in range(n)]
        return _eval_obs(obs)

    train_acc, train_mse = _eval_obs(split.train_obs)
    unseen2_acc, unseen2_mse = _eval_words(split.test_unseen_len2)
    len3_acc, len3_mse = _eval_words(split.test_len3)
    len4_acc, len4_mse = _eval_words(split.test_len4)

    # Operator diagnostics
    op_frob_rms = None
    op_min_sv = None
    op_col_sum_err = None
    op_neg_mass = None
    if model.operators is not None:
        total_frob_sq = 0.0
        min_sv = float("inf")
        col_err = 0.0
        neg_mass = 0.0
        k = len(model.alphabet)
        for sym in model.alphabet:
            M = model.operators[sym]
            total_frob_sq += frob_norm_sq(M)
            svs = singular_values_jacobi(M)
            if svs[-1] < min_sv:
                min_sv = svs[-1]
            for j in range(n):
                csum = sum(M[i][j] for i in range(n))
                col_err += abs(csum - 1.0)
                for i in range(n):
                    if M[i][j] < 0.0:
                        neg_mass += abs(M[i][j])
        op_frob_rms = math.sqrt(total_frob_sq / (k * n))
        op_min_sv = min_sv
        op_col_sum_err = col_err / (k * n)
        op_neg_mass = neg_mass / (k * n)

    converged = train_acc == 1.0 and train_mse < 0.08
    return {
        "train_acc": round(train_acc, 4),
        "train_mse": round(train_mse, 6),
        "unseen_len2_acc": None if math.isnan(unseen2_acc) else round(unseen2_acc, 4),
        "len3_acc": round(len3_acc, 4),
        "len3_mse": round(len3_mse, 6),
        "len4_acc": round(len4_acc, 4),
        "len4_mse": round(len4_mse, 6),
        "converged_train": converged,
        "op_frob_rms": None if op_frob_rms is None else round(op_frob_rms, 6),
        "op_min_sv": None if op_min_sv is None else round(op_min_sv, 6),
        "op_col_sum_err": None if op_col_sum_err is None else round(op_col_sum_err, 6),
        "op_neg_mass": None if op_neg_mass is None else round(op_neg_mass, 6),
    }


# ---------------------------------------------------------------------------
# A1: Monolithic MLP Baseline
# ---------------------------------------------------------------------------

def _mlp_encode(n: int, alphabet: tuple[str, ...], word: tuple[str, ...], x: int, max_len: int = 4) -> list[float]:
    k = len(alphabet)
    sym_idx = {s: i for i, s in enumerate(alphabet)}
    vec = [0.0] * (n + max_len * (k + 1))
    vec[x] = 1.0
    offset = n
    for pos in range(max_len):
        if pos < len(word):
            vec[offset + sym_idx[word[pos]]] = 1.0
        else:
            vec[offset + k] = 1.0  # PAD slot
        offset += k + 1
    return vec


def _mlp_forward_probs(wdict: dict[str, Any] | None, n: int, alphabet: tuple[str, ...], word: tuple[str, ...], x: int) -> list[float]:
    assert wdict is not None
    inp = _mlp_encode(n, alphabet, word, x, max_len=wdict["max_len"])
    W1, b1, W2, b2 = wdict["W1"], wdict["b1"], wdict["W2"], wdict["b2"]
    h = [math.tanh(sum(W1[i][j] * inp[j] for j in range(len(inp))) + b1[i][0]) for i in range(len(W1))]
    logits = [sum(W2[i][j] * h[j] for j in range(len(h))) + b2[i][0] for i in range(len(W2))]
    return softmax_vec(logits)


def train_a1_monolithic_mlp(
    env: TransformationSystem,
    split: DataSplit,
    seed: int = 0,
    steps: int = 450,
    lr: float = 0.03,
    hidden: int = 32,
) -> TrainedModel:
    rng = random.Random(seed)
    n = env.state_size
    max_len = 4
    in_dim = n + max_len * (len(env.alphabet) + 1)
    s1 = math.sqrt(2.0 / (in_dim + hidden))
    s2 = math.sqrt(2.0 / (hidden + n))
    params = {
        "W1": [[rng.gauss(0.0, s1) for _ in range(in_dim)] for _ in range(hidden)],
        "b1": [[0.0] for _ in range(hidden)],
        "W2": [[rng.gauss(0.0, s2) for _ in range(hidden)] for _ in range(n)],
        "b2": [[0.0] for _ in range(n)],
    }
    m_st = {k: mat_zeros(len(v), len(v[0])) for k, v in params.items()}
    v_st = {k: mat_zeros(len(v), len(v[0])) for k, v in params.items()}

    encoded = [(_mlp_encode(n, env.alphabet, w, x, max_len), y) for x, w, y in split.train_obs]
    inv_b = 1.0 / len(encoded)
    final_loss = 0.0

    for step in range(1, steps + 1):
        grads = {k: mat_zeros(len(v), len(v[0])) for k, v in params.items()}
        W1, b1, W2, b2 = params["W1"], params["b1"], params["W2"], params["b2"]
        loss_sum = 0.0
        for inp, y in encoded:
            h = [math.tanh(sum(W1[i][j] * inp[j] for j in range(in_dim)) + b1[i][0]) for i in range(hidden)]
            logits = [sum(W2[i][j] * h[j] for j in range(hidden)) + b2[i][0] for i in range(n)]
            probs = softmax_vec(logits)
            loss_sum -= math.log(max(probs[y], 1e-12))
            dlogits = [probs[i] - (1.0 if i == y else 0.0) for i in range(n)]
            for i in range(n):
                dl = dlogits[i] * inv_b
                grads["b2"][i][0] += dl
                g_w2i = grads["W2"][i]
                for j in range(hidden):
                    g_w2i[j] += dl * h[j]
            dh = [sum(W2[i][j] * dlogits[i] for i in range(n)) * inv_b for j in range(hidden)]
            for i in range(hidden):
                dz = dh[i] * (1.0 - h[i] * h[i])
                grads["b1"][i][0] += dz
                g_w1i = grads["W1"][i]
                for j in range(in_dim):
                    g_w1i[j] += dz * inp[j]
        _adam_step(params, grads, m_st, v_st, step, lr=lr)
        final_loss = loss_sum * inv_b

    return TrainedModel(
        paradigm="A1_monolithic_mlp",
        algorithm="adam_ce",
        env_name=env.name,
        split_name=split.name,
        seed=seed,
        alphabet=env.alphabet,
        state_size=n,
        fixed_ed=True,
        E=None,
        D=None,
        operators=None,
        mlp_weights={**params, "max_len": max_len},
        train_loss_final=round(final_loss, 6),
        extra={},
    )


# ---------------------------------------------------------------------------
# A2 (Linear Modular), A3 (Simplex Modular), A4 (Homotopy Modular)
# ---------------------------------------------------------------------------

def _init_linear_params(
    n: int,
    alphabet: tuple[str, ...],
    fixed_ed: bool,
    rng: random.Random,
    init_scale: float,
    near_identity: bool = False,
) -> dict[str, list[list[float]]]:
    params: dict[str, list[list[float]]] = {}
    for sym in alphabet:
        if near_identity:
            M = [[(1.0 if i == j else 0.0) + rng.gauss(0.0, init_scale) for j in range(n)] for i in range(n)]
        else:
            M = [[rng.gauss(0.0, init_scale) for _ in range(n)] for _ in range(n)]
        params[f"M_{sym}"] = M
    if not fixed_ed:
        params["E"] = [[(1.0 if i == j else 0.0) + rng.gauss(0.0, 0.05) for j in range(n)] for i in range(n)]
        params["D"] = [[(1.0 if i == j else 0.0) + rng.gauss(0.0, 0.05) for j in range(n)] for i in range(n)]
    return params


def train_a2_linear_modular(
    env: TransformationSystem,
    split: DataSplit,
    algorithm: str = "L1_adam",
    seed: int = 0,
    fixed_ed: bool = True,
    steps: int = 1500,
    lr: float = 0.05,
    weight_decay: float = 0.0,
    gauge_anchor_mu: float = 0.03,
    init_scale: float = 0.5,
    force_sign_flip_init: bool = False,
) -> TrainedModel:
    """Train A2 unconstrained linear modular operators with L1/L2/L3 algorithms."""
    rng = random.Random(seed)
    n = env.state_size
    params = _init_linear_params(n, env.alphabet, fixed_ed, rng, init_scale=init_scale)
    if force_sign_flip_init:
        for sym in env.alphabet:
            true_M = env.to_matrix(env.operators[sym])
            params[f"M_{sym}"] = [[-true_M[i][j] + rng.gauss(0.0, 0.05) for j in range(n)] for i in range(n)]

    m_st = {k: mat_zeros(n, n) for k in params}
    v_st = {k: mat_zeros(n, n) for k in params}
    inv_b = 1.0 / len(split.train_obs)
    final_loss = 0.0

    for step in range(1, steps + 1):
        grads = {k: mat_zeros(n, n) for k in params}
        loss_sum = 0.0

        for x, word, y in split.train_obs:
            # Forward cache
            states: list[list[float]] = []
            h = [0.0] * n
            h[x] = 1.0
            if not fixed_ed:
                states.append(h)
                h = mat_vec(params["E"], h)
            for sym in word:
                states.append(h)
                h = mat_vec(params[f"M_{sym}"], h)
            if not fixed_ed:
                states.append(h)
                out = mat_vec(params["D"], h)
            else:
                out = h

            # MSE loss: 0.5 * ||out - e_y||^2
            d_out = [out[i] - (1.0 if i == y else 0.0) for i in range(n)]
            loss_sum += 0.5 * sum(v * v for v in d_out)
            g_h = [v * inv_b for v in d_out]

            ptr = len(states) - 1
            if not fixed_ed:
                h_pre_d = states[ptr]
                ptr -= 1
                vec_outer_add(grads["D"], g_h, h_pre_d)
                g_h = matT_vec(params["D"], g_h)

            for sym in reversed(word):
                h_in = states[ptr]
                ptr -= 1
                vec_outer_add(grads[f"M_{sym}"], g_h, h_in)
                g_h = matT_vec(params[f"M_{sym}"], g_h)

            if not fixed_ed:
                e_in = states[ptr]
                vec_outer_add(grads["E"], g_h, e_in)

        # L3 gauge-invariant spectral/column-sum anchor (NO zero shrinkage!)
        if algorithm == "L3_gauge_balanced" and gauge_anchor_mu > 0.0:
            for sym in env.alphabet:
                M = params[f"M_{sym}"]
                G = grads[f"M_{sym}"]
                for j in range(n):
                    col_sum = sum(M[i][j] for i in range(n))
                    col_sq = sum(M[i][j] * M[i][j] for i in range(n))
                    d_sum = 2.0 * gauge_anchor_mu * (col_sum - 1.0)
                    d_sq = 4.0 * gauge_anchor_mu * (col_sq - 1.0)
                    for i in range(n):
                        G[i][j] += d_sum + d_sq * M[i][j]
                        if M[i][j] < 0.0:
                            G[i][j] += 2.0 * gauge_anchor_mu * M[i][j]

        wd = weight_decay if algorithm == "L2_adam_wd" else 0.0
        _adam_step(params, grads, m_st, v_st, step, lr=lr, weight_decay=wd)
        final_loss = loss_sum * inv_b
        if step >= 400 and final_loss < 1e-6 and algorithm != "L2_adam_wd":
            break

    ops = {sym: mat_copy(params[f"M_{sym}"]) for sym in env.alphabet}
    return TrainedModel(
        paradigm="A2_linear_modular",
        algorithm=algorithm,
        env_name=env.name,
        split_name=split.name,
        seed=seed,
        alphabet=env.alphabet,
        state_size=n,
        fixed_ed=fixed_ed,
        E=None if fixed_ed else mat_copy(params["E"]),
        D=None if fixed_ed else mat_copy(params["D"]),
        operators=ops,
        mlp_weights=None,
        train_loss_final=round(final_loss, 6),
        extra={"weight_decay": weight_decay},
    )


def train_a3_simplex_modular(
    env: TransformationSystem,
    split: DataSplit,
    seed: int = 0,
    steps: int = 1500,
    lr: float = 0.1,
    temp_start: float = 1.0,
    temp_end: float = 0.25,
) -> TrainedModel:
    """A3 column-stochastic simplex architecture (architecturally kills scale & sign gauges)."""
    rng = random.Random(seed)
    n = env.state_size
    thetas = {
        f"T_{sym}": [[rng.gauss(0.0, 0.5) for _ in range(n)] for _ in range(n)]
        for sym in env.alphabet
    }
    m_st = {k: mat_zeros(n, n) for k in thetas}
    v_st = {k: mat_zeros(n, n) for k in thetas}
    inv_b = 1.0 / len(split.train_obs)
    final_loss = 0.0

    for step in range(1, steps + 1):
        frac = (step - 1) / max(1, steps - 1)
        temp = temp_start + (temp_end - temp_start) * frac
        inv_t = 1.0 / temp
        Ms = {sym: col_softmax(thetas[f"T_{sym}"], temp=temp) for sym in env.alphabet}
        grads_M = {sym: mat_zeros(n, n) for sym in env.alphabet}
        loss_sum = 0.0

        for x, word, y in split.train_obs:
            states: list[list[float]] = []
            h = [0.0] * n
            h[x] = 1.0
            for sym in word:
                states.append(h)
                h = mat_vec(Ms[sym], h)
            prob_y = max(h[y], 1e-12)
            loss_sum -= math.log(prob_y)
            g_h = [0.0] * n
            g_h[y] = -inv_b / prob_y
            for sym, h_in in zip(reversed(word), reversed(states)):
                vec_outer_add(grads_M[sym], g_h, h_in)
                g_h = matT_vec(Ms[sym], g_h)

        # Softmax Jacobian per column: dTheta_ij = (M_ij / temp) * (gM_ij - sum_r M_rj gM_rj)
        grads_T: dict[str, list[list[float]]] = {}
        for sym in env.alphabet:
            M = Ms[sym]
            gM = grads_M[sym]
            gT = mat_zeros(n, n)
            for j in range(n):
                dot = sum(M[r][j] * gM[r][j] for r in range(n))
                for i in range(n):
                    gT[i][j] = (M[i][j] * inv_t) * (gM[i][j] - dot)
            grads_T[f"T_{sym}"] = gT

        _adam_step(thetas, grads_T, m_st, v_st, step, lr=lr)
        final_loss = loss_sum * inv_b

    ops = {sym: col_softmax(thetas[f"T_{sym}"], temp=temp_end) for sym in env.alphabet}
    return TrainedModel(
        paradigm="A3_simplex_modular",
        algorithm="softmax_ce_anneal",
        env_name=env.name,
        split_name=split.name,
        seed=seed,
        alphabet=env.alphabet,
        state_size=n,
        fixed_ed=True,
        E=None,
        D=None,
        operators=ops,
        mlp_weights=None,
        train_loss_final=round(final_loss, 6),
        extra={},
    )


def train_a4_homotopy_modular(
    env: TransformationSystem,
    split: DataSplit,
    seed: int = 0,
    steps: int = 1500,
    lr: float = 0.05,
    beta_max: float = 0.35,
    entropy_mu: float = 0.03,
    init_mode: str = "random",
) -> TrainedModel:
    """A4 Smooth-to-Simplex Homotopy Continuation.

    Phase 1 (0..35%): smooth unconstrained linear basin entry (high R_opt).
    Phase 2 (35..75%): smooth ramp of non-negativity, column-sum=1, and column-norm=1 penalties.
    Phase 3 (75..100%): simplex projection + temperature-sharpened cross-entropy polish.
    """
    rng = random.Random(seed)
    n = env.state_size
    params = _init_linear_params(n, env.alphabet, fixed_ed=True, rng=rng, init_scale=0.5)
    if init_mode == "negative_bias":
        for sym in env.alphabet:
            true_M = env.to_matrix(env.operators[sym])
            params[f"M_{sym}"] = [[-0.8 * true_M[i][j] + rng.gauss(0.0, 0.1) for j in range(n)] for i in range(n)]

    m_st = {k: mat_zeros(n, n) for k in params}
    v_st = {k: mat_zeros(n, n) for k in params}
    inv_b = 1.0 / len(split.train_obs)

    p1_end = int(0.35 * steps)
    p2_end = int(0.75 * steps)
    final_loss = 0.0

    # Phases 1 & 2: smooth linear space -> simplex homotopy
    for step in range(1, p2_end + 1):
        grads = {k: mat_zeros(n, n) for k in params}
        loss_sum = 0.0
        for x, word, y in split.train_obs:
            states: list[list[float]] = []
            h = [0.0] * n
            h[x] = 1.0
            for sym in word:
                states.append(h)
                h = mat_vec(params[f"M_{sym}"], h)
            d_out = [h[i] - (1.0 if i == y else 0.0) for i in range(n)]
            loss_sum += 0.5 * sum(v * v for v in d_out)
            g_h = [v * inv_b for v in d_out]
            for sym, h_in in zip(reversed(word), reversed(states)):
                vec_outer_add(grads[f"M_{sym}"], g_h, h_in)
                g_h = matT_vec(params[f"M_{sym}"], g_h)

        if step > p1_end:
            prog = (step - p1_end) / max(1, p2_end - p1_end)
            beta = beta_max * prog
            ent = entropy_mu * prog
            for sym in env.alphabet:
                M = params[f"M_{sym}"]
                G = grads[f"M_{sym}"]
                for j in range(n):
                    col_sum = sum(M[i][j] for i in range(n))
                    col_sq = sum(M[i][j] * M[i][j] for i in range(n))
                    d_sum = 2.0 * beta * (col_sum - 1.0)
                    # Push col_sq toward 1 (sharpening toward discrete corner)
                    d_sq = -2.0 * ent * M[0][j]  # dummy overridden below
                    for i in range(n):
                        g_pen = d_sum + 4.0 * ent * (col_sq - 1.0) * M[i][j]
                        if M[i][j] < 0.0:
                            g_pen += 2.0 * beta * M[i][j]
                        G[i][j] += g_pen

        _adam_step(params, grads, m_st, v_st, step, lr=lr)
        final_loss = loss_sum * inv_b

    # Phase 3: Project onto positive simplex logits & polish
    thetas: dict[str, list[list[float]]] = {}
    temp3 = 0.25
    for sym in env.alphabet:
        M = params[f"M_{sym}"]
        T = mat_zeros(n, n)
        for j in range(n):
            col = [max(1e-3, M[i][j]) for i in range(n)]
            s = sum(col)
            for i in range(n):
                T[i][j] = temp3 * math.log(col[i] / s)
        thetas[f"T_{sym}"] = T

    m_p3 = {k: mat_zeros(n, n) for k in thetas}
    v_p3 = {k: mat_zeros(n, n) for k in thetas}
    p3_steps = max(1, steps - p2_end)
    for step in range(1, p3_steps + 1):
        Ms = {sym: col_softmax(thetas[f"T_{sym}"], temp=temp3) for sym in env.alphabet}
        grads_M = {sym: mat_zeros(n, n) for sym in env.alphabet}
        loss_sum = 0.0
        for x, word, y in split.train_obs:
            states = []
            h = [0.0] * n
            h[x] = 1.0
            for sym in word:
                states.append(h)
                h = mat_vec(Ms[sym], h)
            prob_y = max(h[y], 1e-12)
            loss_sum -= math.log(prob_y)
            g_h = [0.0] * n
            g_h[y] = -inv_b / prob_y
            for sym, h_in in zip(reversed(word), reversed(states)):
                vec_outer_add(grads_M[sym], g_h, h_in)
                g_h = matT_vec(Ms[sym], g_h)

        grads_T = {}
        inv_t = 1.0 / temp3
        for sym in env.alphabet:
            M = Ms[sym]
            gM = grads_M[sym]
            gT = mat_zeros(n, n)
            for j in range(n):
                dot = sum(M[r][j] * gM[r][j] for r in range(n))
                for i in range(n):
                    gT[i][j] = (M[i][j] * inv_t) * (gM[i][j] - dot)
            grads_T[f"T_{sym}"] = gT
        _adam_step(thetas, grads_T, m_p3, v_p3, step, lr=0.05)
        final_loss = loss_sum * inv_b

    ops = {sym: col_softmax(thetas[f"T_{sym}"], temp=temp3) for sym in env.alphabet}
    return TrainedModel(
        paradigm="A4_homotopy_modular",
        algorithm="homotopy_smooth_to_simplex",
        env_name=env.name,
        split_name=split.name,
        seed=seed,
        alphabet=env.alphabet,
        state_size=n,
        fixed_ed=True,
        E=None,
        D=None,
        operators=ops,
        mlp_weights=None,
        train_loss_final=round(final_loss, 6),
        extra={"init_mode": init_mode},
    )


# ---------------------------------------------------------------------------
# A5: Exact Symbolic CSP Synthesizer
# ---------------------------------------------------------------------------

def train_a5_csp_symbolic(
    env: TransformationSystem,
    split: DataSplit,
    seed: int = 0,
    bijection_only: bool | None = None,
) -> TrainedModel:
    vs = solve_exact_version_space(
        env, split.train_obs, bijection_only=bijection_only, max_solutions=128
    )
    sols = vs["solutions"]
    if sols:
        chosen = sols[seed % len(sols)]
        ops = {sym: env.to_matrix(tuple(chosen[sym])) for sym in env.alphabet}
    else:
        ops = {sym: mat_eye(env.state_size) for sym in env.alphabet}
    return TrainedModel(
        paradigm="A5_csp_symbolic",
        algorithm="exact_csp",
        env_name=env.name,
        split_name=split.name,
        seed=seed,
        alphabet=env.alphabet,
        state_size=env.state_size,
        fixed_ed=True,
        E=None,
        D=None,
        operators=ops,
        mlp_weights=None,
        train_loss_final=0.0 if sols else 1.0,
        extra={
            "version_space_size": vs["num_solutions"],
            "uniquely_identifiable": vs["uniquely_identifiable"],
        },
    )


# ---------------------------------------------------------------------------
# A6: Discrete Evolutionary / Simulated-Annealing Monoid Search
# ---------------------------------------------------------------------------

def train_a6_evolutionary_monoid(
    env: TransformationSystem,
    split: DataSplit,
    seed: int = 0,
    max_evals: int = 4500,
    lam: int = 12,
) -> TrainedModel:
    """Non-gradient discrete (1+lambda)-ES with SA restarts over general X^X maps."""
    rng = random.Random(seed)
    n = env.state_size
    alpha = env.alphabet
    obs = split.train_obs
    inv_obs = 1.0 / len(obs)

    def score_candidate(cand: dict[str, list[int]]) -> tuple[float, float]:
        hits = 0
        for x, w, y in obs:
            cur = x
            for sym in w:
                cur = cand[sym][cur]
            if cur == y:
                hits += 1
        acc = hits * inv_obs
        # Tiny rank/diversity tie-breaker (does not override exact training match!)
        img_diversity = sum(len(set(cand[s])) for s in alpha) / (len(alpha) * n)
        return acc, acc + 1e-4 * img_diversity

    best_cand = {s: [rng.randrange(n) for _ in range(n)] for s in alpha}
    best_acc, best_fit = score_candidate(best_cand)
    evals = 1

    cur_cand = {s: v[:] for s, v in best_cand.items()}
    cur_acc, cur_fit = best_acc, best_fit
    stagnant = 0

    while evals < max_evals and best_acc < 1.0:
        offspring = []
        for _ in range(lam):
            child = {s: v[:] for s, v in cur_cand.items()}
            # Mutate 1 or 2 entries
            n_mut = 1 if rng.random() < 0.7 else 2
            for _m in range(n_mut):
                s = rng.choice(alpha)
                pos = rng.randrange(n)
                child[s][pos] = rng.randrange(n)
            c_acc, c_fit = score_candidate(child)
            evals += 1
            offspring.append((c_fit, c_acc, child))
            if evals >= max_evals:
                break

        offspring.sort(key=lambda t: t[0], reverse=True)
        top_fit, top_acc, top_child = offspring[0]
        if top_fit > cur_fit:
            cur_cand, cur_acc, cur_fit = top_child, top_acc, top_fit
            stagnant = 0
            if top_fit > best_fit:
                best_cand, best_acc, best_fit = {s: v[:] for s, v in top_child.items()}, top_acc, top_fit
        else:
            stagnant += 1
            # Occasional restart or sideways move to escape discrete plateaus
            if stagnant > 35:
                cur_cand = {s: [rng.randrange(n) for _ in range(n)] for s in alpha}
                cur_acc, cur_fit = score_candidate(cur_cand)
                evals += 1
                stagnant = 0
            elif rng.random() < 0.15:
                cur_fit, cur_acc, cur_cand = top_fit, top_acc, top_child

    ops = {sym: env.to_matrix(tuple(best_cand[sym])) for sym in alpha}
    return TrainedModel(
        paradigm="A6_evolutionary_monoid",
        algorithm="discrete_1_plus_lambda_es",
        env_name=env.name,
        split_name=split.name,
        seed=seed,
        alphabet=alpha,
        state_size=n,
        fixed_ed=True,
        E=None,
        D=None,
        operators=ops,
        mlp_weights=None,
        train_loss_final=round(1.0 - best_acc, 6),
        extra={"evals_used": evals, "discrete_ops": best_cand},
    )
