"""DIA-87: Genuine Recursive Learning Improvement (G0 -> G1 -> G2 -> G3).

Tests whether a multi-generation verified recursive loop combining:
  1. DIA-79 ambient-width calibration gating (`w_null <= 0.15`),
  2. DIA-83 bit-packed `RANSAC-GF(2)` + split-half verification,
  3. Error-driven hard-example retention + 40% balanced anchor replay, and
  4. Verified `AbstractionLibrary` reuse (ablated separately in `verified_no_abs_ablation`)
beats `g0_ancestor`, compute-matched continued training (`g0_compute_matched`),
`random_curriculum`, `unverified_self_distill`, and `hard_only_curriculum` on
permanently isolated confirmation worlds.

Leaves all prior modules completely untouched. Deterministic (zero Python `hash()`).
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .calibrated_wide import width_adjusted_meta_bma
from .compositional_lib import (
    AbstractionLibrary,
    GroundedSubexpr,
    compositional_predict,
    ransac_gf2_discover,
)

RECURSIVE_ARMS = (
    "g0_ancestor",
    "g0_compute_matched",
    "random_curriculum",
    "unverified_self_distill",
    "hard_only_curriculum",
    "verified_no_abs_ablation",
    "verified_recursive_learner",
)


def _set_seed(seed: int) -> None:
    torch.manual_seed(int(seed) % (2**31 - 1))
    np.random.seed(int(seed) % (2**32 - 1))


def make_task(
    family: str,
    seed: int,
    *,
    d: int = 24,
    n_tr: int = 44,
    n_q: int = 48,
    noise: float = 0.10,
) -> dict[str, Any]:
    """Generate a single binary reasoning task without leaking family metadata to models."""
    rng = np.random.default_rng(int(seed))
    x_tr = rng.integers(0, 2, size=(n_tr, d), dtype=np.int8)
    x_q = rng.integers(0, 2, size=(n_q, d), dtype=np.int8)
    wires = tuple(int(w) for w in rng.choice(d, size=min(4, d), replace=False))
    inv = int(rng.integers(0, 2))

    def _eval(x: np.ndarray) -> np.ndarray:
        if family == "parity2":
            y = x[:, wires[0]] ^ x[:, wires[1]] ^ inv
        elif family == "parity3":
            y = x[:, wires[0]] ^ x[:, wires[1]] ^ x[:, wires[2]] ^ inv
        elif family == "parity4":
            y = x[:, wires[0]] ^ x[:, wires[1]] ^ x[:, wires[2]] ^ x[:, wires[3]] ^ inv
        elif family == "xor_pair_and":
            y = ((x[:, wires[0]] ^ x[:, wires[1]]) & x[:, wires[2]]) ^ inv
        elif family == "cascade":
            h = (x[:, wires[0]] ^ x[:, wires[1]]) ^ (x[:, wires[2]] & x[:, wires[3]])
            y = h ^ inv
        elif family == "linear_thresh":
            s = x[:, wires[0]] + x[:, wires[1]] + x[:, wires[2]]
            y = (s >= 2).astype(np.int8) ^ inv
        elif family == "noisy_parity3":
            y = x[:, wires[0]] ^ x[:, wires[1]] ^ x[:, wires[2]] ^ inv
        elif family == "fair_null":
            y = np.zeros(len(x), dtype=np.int8)  # overwritten below
        else:
            raise ValueError(f"Unknown family: {family}")
        return np.asarray(y, dtype=np.int8)

    if family == "fair_null":
        y_tr = rng.integers(0, 2, size=n_tr, dtype=np.int8)
        y_q = rng.integers(0, 2, size=n_q, dtype=np.int8)
    else:
        eff_noise = 0.16 if family == "noisy_parity3" else noise
        y_tr_clean = _eval(x_tr)
        flips = rng.random(n_tr) < eff_noise
        y_tr = (y_tr_clean ^ flips.astype(np.int8)).astype(np.int8)
        y_q = _eval(x_q)

    return {
        "family": family,
        "seed": int(seed),
        "d": d,
        "x_tr": x_tr,
        "y_tr": y_tr,
        "x_q": x_q,
        "y_q": y_q,
    }


def extract_episode_features(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute leak-free coordinate-level evidence features `(D, 6)` from `(x, y)` only."""
    xf = np.asarray(x, dtype=np.float32) * 2.0 - 1.0  # {-1, +1}
    yf = np.asarray(y, dtype=np.float32) * 2.0 - 1.0
    n, d = xf.shape
    denom = max(float(n), 1.0)
    # Single-feature correlation
    c1 = (xf.T @ yf) / denom
    abs_c1 = np.abs(c1)
    # Pairwise XOR correlation max and mean abs per feature
    c2_max = np.zeros(d, dtype=np.float32)
    c2_sum = np.zeros(d, dtype=np.float32)
    for j in range(d):
        prod = xf[:, j : j + 1] * xf  # (N, D)
        corr = np.abs((prod.T @ yf) / denom)
        corr[j] = 0.0
        c2_max[j] = float(corr.max())
        c2_sum[j] = float(corr.mean())
    # Best partner correlation of partner
    global_max1 = float(abs_c1.max())
    global_max2 = float(c2_max.max())
    feats = np.stack([
        abs_c1,
        np.full(d, global_max1, dtype=np.float32),
        c2_max,
        c2_sum,
        np.full(d, global_max2, dtype=np.float32),
        (c2_max - abs_c1),
    ], axis=1)
    return feats.astype(np.float32)


class RecursiveProposalNet(nn.Module):
    """Lightweight variable-width neural scorer ranking active coordinates + confidence gate."""

    def __init__(self, in_dim: int = 6, hidden: int = 48) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.wire_head = nn.Linear(hidden, 1)
        self.signal_head = nn.Linear(hidden, 1)

    def forward(self, feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """feats: `(..., D, 6)` -> wire_logits `(..., D)`, signal_logit `(...,)`."""
        h = self.net(feats)
        wire_logits = self.wire_head(h).squeeze(-1)
        pooled = h.max(dim=-2).values
        sig_logit = self.signal_head(pooled).squeeze(-1)
        return wire_logits, sig_logit


def _infer_wire_targets(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    """Self-discover approximate active-wire targets from `(x, y)` via statistical + GF(2) scan."""
    d = x.shape[1]
    res_gf2 = ransac_gf2_discover(x, y, n_trials=64, seed=int(x.sum()) + int(y.sum()) + 17)
    target = np.zeros(d, dtype=np.float32)
    if res_gf2.get("found", False) and float(res_gf2.get("log_bf", -1.0)) >= 4.0:
        for w in res_gf2.get("wires", ()):
            target[int(w)] = 1.0
        return target, 1.0
    feats = extract_episode_features(x, y)
    score = feats[:, 0] + 0.8 * feats[:, 2]
    top_k = np.argsort(score)[-3:]
    if float(score[top_k[-1]]) >= 0.45:
        for idx in top_k:
            if float(score[idx]) >= 0.30:
                target[int(idx)] = 1.0
        return target, 1.0 if float(target.sum()) > 0 else 0.0
    return target, 0.0


def _train_step_batch(
    model: RecursiveProposalNet,
    opt: torch.optim.Optimizer,
    episodes: list[dict[str, Any]],
    *,
    temperature: float = 1.0,
    seed: int = 0,
    n_updates: int = 160,
    weights: list[float] | None = None,
) -> float:
    """Train `RecursiveProposalNet` for exactly `n_updates` steps (fixed compute budget!)."""
    if not episodes:
        return 0.0
    rng = np.random.default_rng(int(seed))
    w_arr = np.ones(len(episodes), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    w_arr = np.maximum(w_arr, 1e-6)
    w_arr = w_arr / w_arr.sum()

    cached_f = [torch.from_numpy(ep["feats"]) for ep in episodes]
    cached_t = [torch.from_numpy(ep["wire_target"]) for ep in episodes]
    cached_s = [torch.tensor(float(ep["sig_target"]), dtype=torch.float32) for ep in episodes]

    model.train()
    last_loss = 0.0
    for _ in range(int(n_updates)):
        idx = int(rng.choice(len(episodes), p=w_arr))
        f = cached_f[idx]
        wt = cached_t[idx]
        st = cached_s[idx]
        wl, sl = model(f)
        loss_w = F.binary_cross_entropy_with_logits(wl / temperature, wt)
        loss_s = F.binary_cross_entropy_with_logits(sl / temperature, st)
        loss = loss_w + 0.5 * loss_s
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        last_loss = float(loss.detach().item())
    return last_loss


def _proposal_predict(
    model: RecursiveProposalNet,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_q: np.ndarray,
    *,
    use_abs_lib: bool = False,
    abs_lib: AbstractionLibrary | None = None,
    use_width_gate: bool = True,
    use_gf2: bool = True,
    k_sub: int = 16,
    abstain_null_thresh: float = 0.55,
    ep_seed: int = 87,
) -> dict[str, Any]:
    """Predict query probabilities using `RecursiveProposalNet` top-`k` subspace + shared inference core.

    `ambient_d = x_tr.shape[1]` is always passed to `width_adjusted_meta_bma` so post-selection
    double-dipping over the ambient `D=24` space is properly penalized.
    """
    ambient_d = x_tr.shape[1]
    k_eff = min(int(k_sub), ambient_d)
    feats = extract_episode_features(x_tr, y_tr)
    model.eval()
    with torch.no_grad():
        wl, sl = model(torch.from_numpy(feats))
        wire_prob = torch.sigmoid(wl).numpy()
        sig_prob = float(torch.sigmoid(sl).item())

    # Neural subspace selection: top-k wires sorted for deterministic indexing
    chosen = tuple(sorted(int(i) for i in np.argsort(wire_prob)[-k_eff:]))
    xs = x_tr[:, chosen]
    qs = x_q[:, chosen]

    wp = width_adjusted_meta_bma(xs, y_tr, qs, ambient_d=ambient_d, use_retrieval=False)
    w_null = float(wp["w_null"])
    probs = np.asarray(wp["p"], dtype=np.float64)
    source = "width_prior"

    if use_gf2 or (use_abs_lib and abs_lib is not None):
        if use_abs_lib and abs_lib is not None:
            cp = compositional_predict(xs, y_tr, qs, library=abs_lib, seed=ep_seed)
            probs_c = np.asarray(cp["p"], dtype=np.float64)
            src_c = str(cp.get("source", "bma"))
            if src_c.startswith(("ransac", "lib_reuse", "depth2")) or float(cp.get("log_bf", -1.0)) >= 4.0:
                probs = probs_c
                source = src_c
        elif use_gf2:
            gf = ransac_gf2_discover(xs, y_tr, n_trials=96, seed=ep_seed)
            if gf.get("found", False) and float(gf.get("log_bf", -1.0)) >= 4.0:
                wires = list(gf["wires"])
                par = np.bitwise_xor.reduce(qs[:, wires], axis=1)
                if gf["inv"]:
                    par = 1 - par
                eps = max(float(gf["eps_hat"]), 0.01)
                probs = np.where(par == 1, 1.0 - eps, eps)
                source = "ransac_gf2"

    # Epistemic abstention decision (shared across verified/baseline arms; uncalibrated only in unverified_self_distill)
    if use_width_gate:
        abstain = bool(w_null >= abstain_null_thresh and source == "width_prior")
    else:
        abstain = bool(sig_prob < 0.20 and w_null >= 0.88)

    if abstain:
        probs = np.full(len(x_q), 0.5, dtype=np.float64)
    return {
        "probs": np.clip(probs, 1e-4, 1.0 - 1e-4),
        "abstain": abstain,
        "w_null": w_null,
        "sig_prob": sig_prob,
        "source": source,
    }


def _evaluate_suite(
    model: RecursiveProposalNet,
    hard_worlds: list[dict[str, Any]],
    null_worlds: list[dict[str, Any]],
    anchor_worlds: list[dict[str, Any]],
    *,
    arm: str,
    abs_lib: AbstractionLibrary | None,
    seed_offset: int = 0,
) -> dict[str, Any]:
    use_width_gate = arm != "unverified_self_distill"
    use_abs = arm == "verified_recursive_learner"
    use_gf2 = True

    def _run(worlds: list[dict[str, Any]], tag: str) -> dict[str, Any]:
        accs: list[float] = []
        absts: list[float] = []
        briers: list[float] = []
        confs: list[float] = []
        corr: list[float] = []
        per_world: list[dict[str, Any]] = []
        for idx, w in enumerate(worlds):
            res = _proposal_predict(
                model,
                w["x_tr"],
                w["y_tr"],
                w["x_q"],
                use_abs_lib=use_abs,
                abs_lib=abs_lib,
                use_width_gate=use_width_gate,
                use_gf2=use_gf2,
                ep_seed=w["seed"] + seed_offset + idx,
            )
            p = res["probs"]
            yq = w["y_q"]
            pred = (p >= 0.5).astype(np.int8)
            acc = float(np.mean(pred == yq)) * 100.0
            brier = float(np.mean((p - yq) ** 2))
            if not res["abstain"]:
                confs.append(float(np.mean(np.maximum(p, 1.0 - p))))
                corr.append(float(np.mean(pred == yq)))
            accs.append(acc)
            absts.append(100.0 if res["abstain"] else 0.0)
            briers.append(brier)
            per_world.append({
                "family": w["family"],
                "seed": w["seed"],
                "acc_pct": round(acc, 3),
                "abstain": bool(res["abstain"]),
                "brier": round(brier, 5),
            })
        ece = 0.0
        if confs:
            # 5-bin ECE over non-abstained world-mean confidences
            ca = np.asarray(confs)
            ya = np.asarray(corr)
            edges = np.linspace(0.5, 1.0, 6)
            for b0, b1 in itertools.pairwise(edges):
                m = (ca >= b0) & (ca <= b1 if b1 == 1.0 else ca < b1)
                if np.any(m):
                    ece += float(np.mean(m)) * abs(float(np.mean(ca[m])) - float(np.mean(ya[m])))
        return {
            "tag": tag,
            "acc_pct": round(float(np.mean(accs)), 3),
            "abstain_pct": round(float(np.mean(absts)), 3),
            "brier": round(float(np.mean(briers)), 5),
            "ece": round(float(ece), 5),
            "worlds": per_world,
        }

    h = _run(hard_worlds, "hard")
    n = _run(null_worlds, "null")
    a = _run(anchor_worlds, "anchor")
    return {"hard": h, "null": n, "anchor": a}


def _episode_to_record(task: dict[str, Any], wire_target: np.ndarray, sig_target: float, verified: bool) -> dict[str, Any]:
    return {
        "feats": extract_episode_features(task["x_tr"], task["y_tr"]),
        "wire_target": wire_target.astype(np.float32),
        "sig_target": float(sig_target),
        "verified": bool(verified),
        "family": task["family"],
    }


def _verify_candidate(task: dict[str, Any], model: RecursiveProposalNet, ep_seed: int) -> tuple[bool, np.ndarray, float, float]:
    """Independent split-half + ambient-width + RANSAC-GF(2) verification on training data only."""
    x, y = task["x_tr"], task["y_tr"]
    n = len(x)
    half = n // 2
    x1, y1 = x[:half], y[:half]
    x2, y2 = x[half:], y[half:]

    # 1. Check RANSAC-GF(2) discovered on split 1, verified on split 2!
    gf = ransac_gf2_discover(x1, y1, n_trials=96, seed=ep_seed)
    if gf.get("found", False) and float(gf.get("log_bf", -1.0)) >= 3.5:
        wires = gf["wires"]
        par2 = np.bitwise_xor.reduce(x2[:, wires], axis=1)
        if gf["inv"]:
            par2 = 1 - par2
        agree2 = float(np.mean(par2 == y2))
        if agree2 >= 0.78:
            wt = np.zeros(x.shape[1], dtype=np.float32)
            for w in wires:
                wt[int(w)] = 1.0
            return True, wt, 1.0, float(1.0 - agree2)

    # 2. Check ambient-width calibrated BMA on split 1 -> split 2 (exact 16-col subspace)
    d_amb = x1.shape[1]
    sub_cols = tuple(range(min(16, d_amb)))
    wp = width_adjusted_meta_bma(x1[:, sub_cols], y1, x2[:, sub_cols], ambient_d=d_amb, use_retrieval=False)
    agree_wp = float(np.mean((np.asarray(wp["p"]) >= 0.5).astype(np.int8) == y2))
    if float(wp["w_null"]) <= 0.15 and agree_wp >= 0.75:
        wt, st = _infer_wire_targets(x, y)
        return True, wt, st, float(1.0 - agree_wp)

    # Reject pure noise / unverified coincidence
    return False, np.zeros(x.shape[1], dtype=np.float32), 0.0, 0.5


def run_lineage(lineage_idx: int, seed_base: int = 987000000) -> dict[str, Any]:
    """Run one complete evolutionary lineage `G0 -> G1 -> G2 -> G3` across all 7 matched arms."""
    l_seed = seed_base + lineage_idx * 100000
    g0_fams = ("parity2", "parity3", "xor_pair_and", "cascade", "linear_thresh")
    hard_fams = ("parity3", "parity4", "xor_pair_and", "cascade", "noisy_parity3")

    # 1. Fixed G0 bootstrap episodes
    g0_tasks = [make_task(g0_fams[i % len(g0_fams)], l_seed + 100 + i) for i in range(24)]
    g0_records = []
    for t in g0_tasks:
        wt, st = _infer_wire_targets(t["x_tr"], t["y_tr"])
        g0_records.append(_episode_to_record(t, wt, st, True))

    # 2. Three generation candidate pools (24 structured + 6 pure-noise distractors each)
    gen_pools: list[list[dict[str, Any]]] = []
    for g in range(3):
        pool = [make_task(hard_fams[(i + g) % len(hard_fams)], l_seed + 1000 * (g + 1) + i) for i in range(24)]
        noise_pool = [make_task("fair_null", l_seed + 1000 * (g + 1) + 500 + i) for i in range(6)]
        gen_pools.append(pool + noise_pool)

    # 3. Permanently isolated confirmation suite (NEVER seen in training or selection!)
    hard_confirm = [make_task(hard_fams[i % len(hard_fams)], l_seed + 20000 + i, n_tr=44, n_q=48) for i in range(32)]
    null_confirm = [make_task("fair_null", l_seed + 30000 + i, n_tr=44, n_q=48) for i in range(12)]
    anchor_confirm = [make_task(g0_fams[i % len(g0_fams)], l_seed + 40000 + i, n_tr=44, n_q=48) for i in range(12)]

    # Build shared G0 ancestor weights once
    _set_seed(l_seed + 7)
    base_model = RecursiveProposalNet()
    base_opt = torch.optim.AdamW(base_model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    _train_step_batch(base_model, base_opt, g0_records, seed=l_seed + 11, n_updates=160)
    g0_state = {k: v.clone() for k, v in base_model.state_dict().items()}

    results: dict[str, Any] = {}
    diagnostics: dict[str, Any] = {}

    for arm in RECURSIVE_ARMS:
        _set_seed(l_seed + 77)
        model = RecursiveProposalNet()
        model.load_state_dict({k: v.clone() for k, v in g0_state.items()})
        opt = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=1e-4)
        abs_lib = AbstractionLibrary() if arm == "verified_recursive_learner" else None
        accepted_noise = 0
        accepted_struct = 0
        gen_curve: list[float] = []

        if arm == "g0_ancestor":
            pass
        elif arm == "g0_compute_matched":
            for g in range(3):
                # Same 24 structured tasks per gen (no noise distractors, no verification, no abs_lib)
                recs = []
                for t in gen_pools[g][:24]:
                    wt, st = _infer_wire_targets(t["x_tr"], t["y_tr"])
                    recs.append(_episode_to_record(t, wt, st, True))
                _train_step_batch(model, opt, g0_records + recs, seed=l_seed + 200 + g, n_updates=160)
        elif arm == "random_curriculum":
            rng = np.random.default_rng(l_seed + 300)
            for g in range(3):
                pick = rng.choice(len(gen_pools[g]), size=18, replace=False)
                recs = []
                for idx in pick:
                    t = gen_pools[g][int(idx)]
                    if t["family"] == "fair_null":
                        accepted_noise += 1
                    else:
                        accepted_struct += 1
                    wt, st = _infer_wire_targets(t["x_tr"], t["y_tr"])
                    recs.append(_episode_to_record(t, wt, st, False))
                _train_step_batch(model, opt, recs, seed=l_seed + 310 + g, n_updates=160)
        elif arm == "unverified_self_distill":
            for g in range(3):
                recs = []
                for t in gen_pools[g]:
                    # Uncalibrated self-labeling: keeps predictions whenever model sig_prob > 0.35!
                    f = extract_episode_features(t["x_tr"], t["y_tr"])
                    model.eval()
                    with torch.no_grad():
                        wl, sl = model(torch.from_numpy(f))
                        wp_soft = torch.sigmoid(wl).numpy()
                        sp = float(torch.sigmoid(sl).item())
                    if sp >= 0.35:
                        if t["family"] == "fair_null":
                            accepted_noise += 1
                        else:
                            accepted_struct += 1
                        recs.append(_episode_to_record(t, wp_soft, sp, False))
                _train_step_batch(model, opt, recs or g0_records, temperature=1.0, seed=l_seed + 410 + g, n_updates=160)
        elif arm == "hard_only_curriculum":
            for g in range(3):
                scored = []
                for t in gen_pools[g]:
                    res = _proposal_predict(model, t["x_tr"], t["y_tr"], t["x_tr"], ep_seed=t["seed"])
                    err = float(np.mean((np.asarray(res["probs"]) >= 0.5).astype(np.int8) != t["y_tr"]))
                    scored.append((err, t))
                scored.sort(key=lambda z: -z[0])
                recs = []
                for _, t in scored[:16]:
                    if t["family"] == "fair_null":
                        accepted_noise += 1
                    else:
                        accepted_struct += 1
                    wt, st = _infer_wire_targets(t["x_tr"], t["y_tr"])
                    recs.append(_episode_to_record(t, wt, st, False))
                _train_step_batch(model, opt, recs, seed=l_seed + 510 + g, n_updates=160)
        elif arm in ("verified_no_abs_ablation", "verified_recursive_learner"):
            verified_pool: list[dict[str, Any]] = []
            for g in range(3):
                new_recs: list[dict[str, Any]] = []
                new_w: list[float] = []
                for t in gen_pools[g]:
                    ok, wt, st, err = _verify_candidate(t, model, t["seed"] + g * 13)
                    if ok:
                        if t["family"] == "fair_null":
                            accepted_noise += 1
                        else:
                            accepted_struct += 1
                        rec = _episode_to_record(t, wt, st, True)
                        new_recs.append(rec)
                        # Error-driven hard-example weighting!
                        new_w.append(1.0 + 3.0 * min(err, 0.40))
                        # Consolidate verified GF(2) rule into AbstractionLibrary if enabled (k=16 subspace)
                        if abs_lib is not None:
                            gf = ransac_gf2_discover(t["x_tr"][:, :16], t["y_tr"], n_trials=64, seed=t["seed"])
                            if gf.get("found", False) and float(gf.get("log_bf", -1.0)) >= 4.0:
                                abs_lib.register_subexpr(
                                    GroundedSubexpr(
                                        name=f"g{g}_par{len(gf['wires'])}_{t['seed'] % 997}",
                                        kind="gf2_parity",
                                        wires=tuple(int(w) for w in gf["wires"]),
                                        inv=int(gf["inv"]),
                                        log_bf=float(gf["log_bf"]),
                                    )
                                )
                verified_pool.extend(new_recs)
                # Balanced 40% anchor replay + verified error-weighted discoveries
                n_anchor = max(1, round(0.40 * len(g0_records)))
                replay_recs = g0_records[:n_anchor]
                train_recs = replay_recs + (new_recs if new_recs else verified_pool[-12:])
                train_w = [1.0] * len(replay_recs) + (new_w if new_recs else [1.0] * len(verified_pool[-12:]))
                _train_step_batch(
                    model,
                    opt,
                    train_recs,
                    temperature=1.15,
                    seed=l_seed + 610 + g,
                    n_updates=160,
                    weights=train_w,
                )
                # Track per-generation confirmation curve (read-only diagnostic)
                ev_g = _evaluate_suite(
                    model, hard_confirm[:8], null_confirm[:4], anchor_confirm[:4],
                    arm=arm, abs_lib=abs_lib, seed_offset=g,
                )
                gen_curve.append(ev_g["hard"]["acc_pct"])

        ev = _evaluate_suite(model, hard_confirm, null_confirm, anchor_confirm, arm=arm, abs_lib=abs_lib)
        results[arm] = ev
        diagnostics[arm] = {
            "accepted_noise": accepted_noise,
            "accepted_struct": accepted_struct,
            "gen_curve_hard8": gen_curve,
            "lib_size": len(abs_lib.subexprs) if abs_lib is not None else 0,
        }

    return {"lineage_idx": lineage_idx, "l_seed": l_seed, "arms": results, "diagnostics": diagnostics}
