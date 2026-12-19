"""Paired synthetic Magneto probes. Calibration labels are available only in training."""
import math
import numpy as np


def _memory(rng, n):
    errors = {k: [] for k in ("projective", "additive")}
    for _ in range(n):
        d = 12
        keys = np.linalg.qr(rng.normal(size=(d, 2)))[0].T
        vals = rng.normal(size=(3, d))
        queries = keys + rng.normal(scale=.005, size=keys.shape)
        for method in errors:
            s = np.zeros((d, d))
            for k, v in zip((keys[0], keys[1], keys[0]), vals):
                if method == "projective":
                    s = s @ (np.eye(d) - np.outer(k, k))
                s += np.outer(v, k)
            k = keys[1]
            if method == "projective":
                s = s @ (np.eye(d) - np.outer(k, k))
            else:
                s -= np.outer(vals[1], k)
            errors[method].append([float(np.linalg.norm(s @ queries[0] - vals[2])),
                                   float(np.linalg.norm(s @ queries[1]))])
    return {k: {"overwrite_l2": float(np.mean(v, axis=0)[0]),
                "erase_l2": float(np.mean(v, axis=0)[1])} for k, v in errors.items()}


def _snap(a):
    return np.eye(a.shape[0])[:, a.argmax(axis=0)]


def _lifting(rng, repeats, words):
    d, D, L = 4, 12, 64
    ops = np.stack([np.eye(d)[:, [1, 2, 3, 0]], np.eye(d)[:, [1, 0, 2, 3]],
                    np.eye(d)[:, [0, 0, 2, 2]]])
    scores = {k: [] for k in ("transpose", "calibrated_ridge_snap")}
    for _ in range(repeats):
        u = np.linalg.qr(rng.normal(size=(D, d)))[0]
        v = np.linalg.qr(rng.normal(size=(d, d)))[0]
        E = u @ np.diag(np.geomspace(1, 6, d)) @ v.T
        # A labeled calibration set of canonical states and observed embeddings.
        z = rng.normal(size=(d, 128))
        x = E @ z + rng.normal(scale=.005, size=(D, 128))
        encoder = x @ np.linalg.pinv(z)
        decoder = np.linalg.pinv(encoder)
        eplus = np.linalg.pinv(E)
        def observe(a):
            return E @ a @ eplus + rng.normal(scale=.005, size=(D, D))
        q2 = observe(ops[0] @ ops[0])
        q3 = observe(ops[0] @ ops[0] @ ops[0])
        qgh = observe(ops[0] @ ops[1])
        qgt = observe(ops[0] @ ops[2])
        gn = q3 @ q2.T
        naive = [gn, gn.T @ qgh, gn.T @ qgt]
        a, b, c, f = [decoder @ q @ encoder for q in (q2, q3, qgh, qgt)]
        inv = np.linalg.solve(a.T @ a + .001 * np.eye(d), a.T)
        g = _snap(b @ inv)
        fitted = [g, _snap(g.T @ c), _snap(g.T @ f)]
        symbols = rng.integers(0, 3, size=(words, L))
        starts = rng.integers(0, d, size=words)
        truth = starts.copy()
        for t in range(L):
            truth = ops[symbols[:, t], :, truth].argmax(axis=1)
        for name, matrices, state, readout in [
            ("transpose", naive, E[:, starts].copy(), eplus),
            ("calibrated_ridge_snap", fitted, np.eye(d)[:, starts].copy(), np.eye(d))]:
            mats = np.stack(matrices)
            for t in range(L):
                state = np.einsum("nij,jn->in", mats[symbols[:, t]], state)
                # Positive rescaling avoids overflow and preserves argmax.
                state /= np.maximum(np.linalg.norm(state, axis=0), 1e-30)
            scores[name].append(float(np.mean((readout @ state).argmax(axis=0) == truth)))
    return {k: {"accuracy": float(np.mean(v)), "replicate_accuracy": v} for k, v in scores.items()}


def _homomorphism(rng):
    # Fine states occur in duplicate pairs. Both operators send each pair to
    # the canonical representative of its destination class.
    pi = np.repeat(np.eye(3), 2, axis=1)
    lift = np.eye(6)[:, [0, 2, 4]]
    core = [np.eye(3)[:, [1, 2, 0]], np.eye(3)[:, [1, 0, 2]]]
    fine = [lift @ t @ pi for t in core]
    blocks = [np.kron(np.eye(3), f.T) - np.kron(c, np.eye(6))
              for c, f in zip(core, fine)]
    A = np.concatenate(blocks)
    nullity = int(18 - np.linalg.matrix_rank(A))
    # Scale and one disjoint-class anchor, as in M-THM-20.
    anchors = np.eye(18)[[0, 2]]
    sol = np.linalg.lstsq(np.vstack([A, anchors]), np.r_[np.zeros(A.shape[0]), 1., 0.], rcond=None)[0].reshape(3, 6)
    residual = float(np.linalg.norm(A @ sol.ravel()))
    x = np.eye(6)[:, rng.integers(0, 6, size=100)]
    y = pi @ x
    for _ in range(64):
        idx = int(rng.integers(2))
        x = fine[idx] @ x
        y = core[idx] @ y
    return {"unanchored_nullity": nullity, "intertwining_residual": residual,
            "heldout_l64_error": float(np.linalg.norm(sol @ x - y)),
            "anchor_count": 2}


def _voc(rng, n):
    # Independent calibration and evaluation. Rejection causes one fresh
    # independent generation. All policies share the same sampled outcomes.
    result = {}
    p = .9
    for label, qp, qm, cal_n, cost_v, cost_g in [
        ("uninformative", .5, .5, 400, .04, .04),
        ("informative", .9, .1, 400, .04, .04),
        ("few_shot", .9, .1, 6, .04, .04),
        ("near_boundary", .58, .42, 20, .01, .01),
    ]:
        hp = float(rng.binomial(cal_n, qp) / cal_n)
        hm = float(rng.binomial(cal_n, qm) / cal_n)
        radius = math.sqrt(math.log(2 / .05) / (2 * cal_n))
        def gain(a, b):
            return p * (1-p) * (a-b) - cost_v - (1 - p*a - (1-p)*b)*cost_g
        # Lower bound over the confidence rectangle, since net gain is linear.
        lcb = min(gain(a, b) for a in (max(0., hp-radius), min(1., hp+radius))
                  for b in (max(0., hm-radius), min(1., hm+radius)))
        correct = rng.random(n) < p
        accept = rng.random(n) < np.where(correct, qp, qm)
        retry = rng.random(n) < p
        verified = np.where(accept, correct, retry)
        policies = {"act": False, "plugin": gain(hp, hm) > 0, "lcb": lcb > 0,
                    "always_verify": True}
        rows = {}
        for policy, use in policies.items():
            acc = float(np.mean(verified if use else correct))
            cost = float(cost_v + np.mean(~accept)*cost_g) if use else 0.
            rows[policy] = {"verify": bool(use), "accuracy": acc, "mean_cost": cost,
                            "utility": acc-cost}
        result[label] = {"calibration_per_class": cal_n, "estimated_q": [hp, hm],
                         "net_gain_lcb": lcb, "policies": rows}
    return result


def _capacity(rng):
    # Orthogonal linear tasks with replay of observed training targets.
    d = 12
    basis = np.linalg.qr(rng.normal(size=(d, d)))[0]
    targets = [basis[:, :2] @ np.array([1., .5]),
               basis[:, 2:4] @ np.array([1., -.5]),
               basis[:, :2] @ np.array([.4, 1.]),
               basis[:, 4:6] @ np.array([1., .5])]
    train = rng.normal(size=(128, d))
    test = rng.normal(size=(128, d))
    ys = np.column_stack([train @ t for t in targets])
    test_ys = np.column_stack([test @ t for t in targets])
    reports = {}
    for mode in ("fixed", "shift_expand", "double"):
        U = basis[:, :2].copy()
        shifts, sizes, mse = [], [], []
        for t in range(len(targets)):
            # Least-squares preconditioning of the gradient estimates the
            # task direction from observed training pairs.
            direction = np.linalg.lstsq(train, ys[:, t], rcond=None)[0]
            residual = direction - U @ (U.T @ direction)
            ratio = float(residual @ residual / max(direction @ direction, 1e-20))
            shifts.append(ratio)
            capacity = U.shape[1]
            if ratio > .5 and mode != "fixed":
                new = min(d, capacity*2 if mode == "double" else math.ceil(1.4*capacity))
                for vec in np.column_stack([residual, np.eye(d)]).T:
                    v = vec - U @ (U.T @ vec)
                    norm = np.linalg.norm(v)
                    if norm > 1e-8:
                        U = np.column_stack([U, v/norm])
                    if U.shape[1] == new:
                        break
            # Refit all observed tasks using the same replay data.
            coef = np.linalg.lstsq(train @ U, ys[:, :t+1], rcond=None)[0]
            pred = test @ U @ coef
            sizes.append(U.shape[1])
            mse.append([float(x) for x in np.mean((pred-test_ys[:, :t+1])**2, axis=0)])
        reports[mode] = {"shift_ratios": shifts, "capacity": sizes, "seen_task_mse": mse}
    return reports


def run(seed: int, smoke: bool, device: str) -> dict:
    if device not in ("cpu", "auto"):
        raise ValueError("Magneto NumPy probes require cpu or auto")
    rng = np.random.default_rng(seed)
    return {"seed": seed, "device": "cpu", "evidence": {
                "memory": _memory(rng, 16 if smoke else 256),
                "lifting": _lifting(rng, 2 if smoke else 16, 32 if smoke else 256),
                "homomorphism": _homomorphism(rng),
                "voc": _voc(rng, 1000 if smoke else 50000),
                "capacity": _capacity(rng)},
            "controls": ["Paired synthetic inputs and held-out words across lifting methods",
                         "Calibration uses labeled synthetic latent probes, independent of test words",
                         "VoC policies share evaluation outcomes and independent calibration",
                         "Capacity methods share train and test designs"],
            "limits": ["Synthetic linear operators and orthogonal tasks; no neural training",
                       "Canonical calibration states and initial task subspace supplied",
                       "Snapping assumes known one-hot operator family",
                       "Noisy observations are simulated; results do not establish real-model transfer"]}
