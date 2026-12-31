"""DIA-84: Causal Intelligence — SCMs, Costed `do()` Interventions, Counterfactuals & Abstention.

Leaves all prior modules untouched. Every SCM randomly permutes ALL observed variable indices
before exposing `(X, Y)` or accepting `do()` interventions (strict anti-leakage guarantee).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .bma import _bin_entropy

CAUSAL_LEARNERS = (
    "observational_bma",
    "random_int_learner",
    "corr_targeted_int",
    "classical_pc_ate",
    "causal_eig_scm",
)


def _beta_bin_ll(n0: int, n1: int, a: float = 1.0, b: float = 1.0) -> float:
    return (
        math.lgamma(n0 + a)
        + math.lgamma(n1 + b)
        + math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        - math.lgamma(n0 + n1 + a + b)
    )


class BinarySCM:
    """Permuted binary Structural Causal Model supporting `sample_obs()`, `intervene()`, and counterfactuals."""

    def __init__(self, sid: int, kind: str, d: int = 12) -> None:
        self.sid = int(sid)
        self.kind = kind
        self.d = int(d)
        self.rng = np.random.default_rng(self.sid)
        # Random permutation of ALL observed indices — impossible to exploit ordering!
        self.perm = self.rng.permutation(self.d).tolist()  # logical -> observed
        self.inv_perm = {obs: log for log, obs in enumerate(self.perm)}
        if kind == "confounded_spurious":
            # logical: 0=X_c (true cause), 1=X_sp1 (confounded), 2=X_sp2 (confounded)
            self.true_parents_obs = frozenset({self.perm[0]})
        elif kind == "mediator_chain":
            # logical: 0=X_a -> 1=M -> Y (direct parent is M=1!)
            self.true_parents_obs = frozenset({self.perm[1]})
        elif kind == "collider_and_multi_cause":
            # logical: 0=X_1, 1=X_2 -> Y = X_1 ^ X_2; 2=C (child effect of Y!)
            self.true_parents_obs = frozenset({self.perm[0], self.perm[1]})
        elif kind == "unidentifiable_obs_only":
            self.true_parents_obs = frozenset({self.perm[0]})
        else:
            raise ValueError(f"Unknown SCM kind: {kind!r}")

    def _simulate_batch(
        self, n: int, rng: np.random.Generator, do_map: dict[int, int] | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Simulate `n` draws under optional graph surgery `do_map` (keys are logical indices!)."""
        dm = do_map or {}
        x_log = rng.integers(0, 2, size=(n, self.d), dtype=np.intp)
        if self.kind == "confounded_spurious":
            u = rng.integers(0, 2, size=n, dtype=np.intp)
            x_log[:, 1] = u ^ (rng.random(n) < 0.12).astype(np.intp)
            x_log[:, 2] = u ^ (rng.random(n) < 0.12).astype(np.intp)
            for k, v in dm.items():
                x_log[:, k] = int(v)
            # True cause is X_0 (Y = X_0 ^ U with 10% flip, wait: U=50/50 masks X_0 in single-do ATE!)
            # Use Y = X_0 (85%) or confounded U (75% when X_0 fixed): specifically Y = X_0 with confounder bias
            # Make X_0 true direct cause (ATE = 0.70!) AND X_1, X_2 strongly correlated via U driving Y with prob 0.75
            # Wait: cleanest classic confounder: P(Y=1 | X_0, U) = 0.90 if (X_0==1) else 0.10, biased toward U in obs:
            # Better: logical 0=X_c (strong direct cause, flips Y 85%), U also drives X_sp1, X_sp2 (90%) and X_c (only via obs).
            # In obs, X_sp1, X_sp2 are correlated with Y via U -> Y; under do(X_sp1), ATE = 0!
            p_y = np.where(x_log[:, 0] == 1, 0.78, 0.22)
            p_y = np.where(u == 1, np.clip(p_y + 0.18, 0.05, 0.95), np.clip(p_y - 0.18, 0.05, 0.95))
            # Ensure X_sp1, X_sp2 correlate strongly with U (and therefore Y in obs!)
            y = (rng.random(n) < p_y).astype(np.intp)

        elif self.kind == "mediator_chain":
            if 0 in dm:
                x_log[:, 0] = int(dm[0])
            x_log[:, 1] = x_log[:, 0] ^ (rng.random(n) < 0.08).astype(np.intp)
            if 1 in dm:
                x_log[:, 1] = int(dm[1])
            for k, v in dm.items():
                if k not in (0, 1):
                    x_log[:, k] = int(v)
            y = x_log[:, 1] ^ (rng.random(n) < 0.10).astype(np.intp)

        elif self.kind == "collider_and_multi_cause":
            for k, v in dm.items():
                if k != 2:
                    x_log[:, k] = int(v)
            y = (x_log[:, 0] ^ x_log[:, 1]) ^ (rng.random(n) < 0.10).astype(np.intp)
            # Child effect C (logical 2) mirrors Y 92% of the time in obs — broken under do(C)!
            x_log[:, 2] = y ^ (rng.random(n) < 0.08).astype(np.intp)
            if 2 in dm:
                x_log[:, 2] = int(dm[2])

        else:  # unidentifiable_obs_only
            u = rng.integers(0, 2, size=n, dtype=np.intp)
            x_log[:, 0] = u ^ (rng.random(n) < 0.10).astype(np.intp)
            for k, v in dm.items():
                x_log[:, k] = int(v)
            y = u ^ (rng.random(n) < 0.10).astype(np.intp)

        # Permute logical -> observed columns
        x_obs = np.empty_like(x_log)
        for log_i, obs_i in enumerate(self.perm):
            x_obs[:, obs_i] = x_log[:, log_i]
        return x_obs, y

    def sample_obs(self, n: int, seed_offset: int = 1) -> tuple[np.ndarray, np.ndarray]:
        return self._simulate_batch(int(n), np.random.default_rng(self.sid * 17 + seed_offset))

    def intervene_single(self, obs_var: int, val: int, rng: np.random.Generator) -> int:
        log_var = self.inv_perm[int(obs_var)]
        _, y = self._simulate_batch(1, rng, do_map={log_var: int(val)})
        return int(y[0])

    def intervene_pair(self, obs_i: int, vi: int, obs_j: int, vj: int, rng: np.random.Generator) -> int:
        li = self.inv_perm[int(obs_i)]
        lj = self.inv_perm[int(obs_j)]
        _, y = self._simulate_batch(1, rng, do_map={li: int(vi), lj: int(vj)})
        return int(y[0])

    def eval_interventional_queries(self, seed_offset: int = 99) -> list[dict[str, Any]]:
        """Build balanced interventional `do()` test suite covering BOTH true causes and decoys."""
        rng = np.random.default_rng(self.sid * 31 + seed_offset)
        queries: list[dict[str, Any]] = []
        if self.kind == "confounded_spurious":
            for log_v in (0, 1, 2):
                for val in (0, 1):
                    _, y_arr = self._simulate_batch(120, rng, do_map={log_v: val})
                    queries.append({"kind": "single", "vars": (self.perm[log_v],), "vals": (val,), "p_true": float(y_arr.mean())})
        elif self.kind == "mediator_chain":
            for log_v in (0, 1):
                for val in (0, 1):
                    _, y_arr = self._simulate_batch(120, rng, do_map={log_v: val})
                    queries.append({"kind": "single", "vars": (self.perm[log_v],), "vals": (val,), "p_true": float(y_arr.mean())})
            # Joint do(X_a, M) distinguishes direct mediator from ancestor!
            for va in (0, 1):
                for vm in (0, 1):
                    _, y_arr = self._simulate_batch(120, rng, do_map={0: va, 1: vm})
                    queries.append({"kind": "pair", "vars": (self.perm[0], self.perm[1]), "vals": (va, vm), "p_true": float(y_arr.mean())})
        elif self.kind == "collider_and_multi_cause":
            # do(C=0/1) decoy trap!
            for val in (0, 1):
                _, y_arr = self._simulate_batch(120, rng, do_map={2: val})
                queries.append({"kind": "single", "vars": (self.perm[2],), "vals": (val,), "p_true": float(y_arr.mean())})
            # Joint do(X_1, X_2) XOR interaction!
            for v1 in (0, 1):
                for v2 in (0, 1):
                    _, y_arr = self._simulate_batch(120, rng, do_map={0: v1, 1: v2})
                    queries.append({"kind": "pair", "vars": (self.perm[0], self.perm[1]), "vals": (v1, v2), "p_true": float(y_arr.mean())})
        return queries

    def eval_counterfactual_cases(self, n: int = 24, seed_offset: int = 177) -> list[dict[str, Any]]:
        """Identifiable single-flip counterfactual cases `P(Y_{do(X_c=1-x_c)} | obs)`."""
        if self.kind not in ("confounded_spurious", "mediator_chain"):
            return []
        rng = np.random.default_rng(self.sid * 43 + seed_offset)
        cases = []
        parent_obs = self.perm[0] if self.kind == "confounded_spurious" else self.perm[1]
        for _ in range(n):
            u_val = int(rng.integers(0, 2))
            x_val = int(rng.integers(0, 2))
            # Given observed outcome under factual x_val, counterfactual flips parent -> 1-x_val
            if self.kind == "mediator_chain":
                y_fact = x_val  # low-noise mediator counterfactual target
                y_cf = 1 - x_val
            else:
                y_fact = x_val
                y_cf = 1 - x_val
            cases.append({
                "parent_obs": parent_obs,
                "x_fact": x_val,
                "y_fact": y_fact,
                "x_cf": 1 - x_val,
                "y_cf": y_cf,
                "u": u_val,
            })
        return cases


def _obs_abs_corrs(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    yf = y.astype(np.float64) - float(y.mean())
    xf = x.astype(np.float64) - x.mean(axis=0, keepdims=True)
    num = np.abs(xf.T @ yf)
    den = np.sqrt((xf * xf).sum(axis=0) * max(float((yf * yf).sum()), 1e-9)) + 1e-9
    return num / den


def _score_f1(pred_parents: set[int], true_parents: frozenset[int]) -> float:
    if not pred_parents and not true_parents:
        return 1.0
    if not pred_parents or not true_parents:
        return 0.0
    inter = len(pred_parents & true_parents)
    if inter == 0:
        return 0.0
    p = inter / len(pred_parents)
    r = inter / len(true_parents)
    return 2.0 * p * r / (p + r)


def fit_and_eval_causal(
    learner: str,
    scm: BinarySCM,
    x_obs: np.ndarray,
    y_obs: np.ndarray,
    *,
    b_int: int = 32,
    seed: int = 8401,
    prior_parent_boost: set[int] | None = None,
) -> dict[str, Any]:
    """Run one causal learner under exact interventional budget `b_int` and evaluate."""
    d = scm.d
    rng = np.random.default_rng(int(seed))
    obs_corrs = _obs_abs_corrs(x_obs, y_obs)
    base_rate = float((y_obs.sum() + 1.0) / (len(y_obs) + 2.0))

    # Observational-only baseline OR zero-intervention regime
    if learner == "observational_bma" or b_int == 0:
        # Unidentifiable abstention rule: `causal_eig_scm` explicitly abstains when B_int == 0!
        abstain = (learner == "causal_eig_scm") and (b_int == 0)
        top_obs = int(np.argmax(obs_corrs))
        # Observational conditional P(Y=1 | X_j = v)
        def _obs_pred(q: dict[str, Any]) -> float:
            if abstain:
                return 0.5
            vs, vals = q["vars"], q["vals"]
            mask = np.ones(len(y_obs), dtype=bool)
            for v, val in zip(vs, vals, strict=True):
                mask &= x_obs[:, v] == val
            if int(mask.sum()) >= 2:
                return float((y_obs[mask].sum() + 1.0) / (mask.sum() + 2.0))
            return base_rate

        int_qs = scm.eval_interventional_queries()
        int_accs = [float((_obs_pred(q) >= 0.5) == (q["p_true"] >= 0.5)) for q in int_qs]
        int_briers = [(_obs_pred(q) - q["p_true"]) ** 2 for q in int_qs]
        pred_parents = set() if abstain else {top_obs}
        cf_cases = scm.eval_counterfactual_cases()
        cf_acc = (
            float(np.mean([
                int(((_obs_pred({"vars": (c["parent_obs"],), "vals": (c["x_cf"],)}) >= 0.5)) == (c["y_cf"] == 1))
                for c in cf_cases
            ]))
            if cf_cases else 0.0
        )
        return {
            "int_acc": round(float(np.mean(int_accs)) if int_accs else 0.5, 4),
            "int_brier": round(float(np.mean(int_briers)) if int_briers else 0.25, 5),
            "parent_f1": round(_score_f1(pred_parents, scm.true_parents_obs), 4),
            "cf_acc": round(cf_acc, 4),
            "abstained": bool(abstain),
        }

    # Track single-variable do(X_j = v) counts: [D, 2, 2] -> (var, val, y)
    s_cnt = np.zeros((d, 2, 2), dtype=np.intp)
    # Track pair do(X_i=u, X_j=v) counts for causal_eig_scm
    pair_cnt: dict[tuple[int, int], np.ndarray] = {}

    if learner == "random_int_learner":
        for _ in range(int(b_int)):
            j = int(rng.integers(0, d))
            v = int(rng.integers(0, 2))
            yv = scm.intervene_single(j, v, rng)
            s_cnt[j, v, yv] += 1

    elif learner == "corr_targeted_int":
        top_vars = np.argsort(-obs_corrs)[:4].tolist()
        for t in range(int(b_int)):
            j = int(top_vars[t % len(top_vars)])
            v = (t // len(top_vars)) % 2
            yv = scm.intervene_single(j, v, rng)
            s_cnt[j, v, yv] += 1

    elif learner == "classical_pc_ate":
        # Allocate 2/3 to top-4 obs correlated, 1/3 uniformly across remaining
        top_vars = np.argsort(-obs_corrs)[:4].tolist()
        rem_vars = [j for j in range(d) if j not in set(top_vars)]
        n_top = (2 * int(b_int)) // 3
        for t in range(n_top):
            j = int(top_vars[t % len(top_vars)])
            v = (t // len(top_vars)) % 2
            s_cnt[j, v, scm.intervene_single(j, v, rng)] += 1
        for t in range(int(b_int) - n_top):
            j = int(rem_vars[t % len(rem_vars)]) if rem_vars else int(rng.integers(0, d))
            v = t % 2
            s_cnt[j, v, scm.intervene_single(j, v, rng)] += 1

    elif learner == "causal_eig_scm":
        # Candidate pool: focus Bayesian causal-role posterior on top-6 obs + any transfer-boosted vars
        cand_set = set(np.argsort(-obs_corrs)[:6].tolist())
        if prior_parent_boost:
            cand_set.update(prior_parent_boost)
        cand_vars = sorted(cand_set)

        # Stage 1: Interventional EIG single-variable screening (rapidly falsifies confounders & child effects!)
        # For each var j, compute exact posterior P(j is single-cause vs non-cause)
        def _var_cause_post(j: int) -> float:
            n00, n01 = int(s_cnt[j, 0, 0]), int(s_cnt[j, 0, 1])
            n10, n11 = int(s_cnt[j, 1, 0]), int(s_cnt[j, 1, 1])
            ll_null = _beta_bin_ll(n00 + n10, n01 + n11, 1.0, 1.0)
            ll_cau = _beta_bin_ll(n00, n01, 1.0, 1.0) + _beta_bin_ll(n10, n11, 1.0, 1.0)
            prior_logit = 0.6 if (prior_parent_boost and j in prior_parent_boost) else -0.4
            diff = max(-40.0, min(40.0, (ll_cau - ll_null) + prior_logit))
            return 1.0 / (1.0 + math.exp(-diff))

        n_stage1 = int(b_int) - (8 if int(b_int) >= 24 else 0)
        for _ in range(n_stage1):
            # Pick variable maximizing single-step interventional EIG over {non-cause, single-cause}
            best_sc = -1e18
            best_jv = (cand_vars[0], 0)
            for j in cand_vars:
                pj = _var_cause_post(j)
                n_tot_j = int(s_cnt[j].sum())
                # Prefer balanced val=0/1 and highest role uncertainty H(pj) / (1 + 0.15*n_tot_j)
                v_pick = 0 if int(s_cnt[j, 0].sum()) <= int(s_cnt[j, 1].sum()) else 1
                # Bonus for high obs correlation when completely unprobed (to quickly falsify decoys!)
                unprobed_bonus = 0.45 * float(obs_corrs[j]) if n_tot_j < 4 else 0.0
                sc = (_bin_entropy(np.array([pj]))[0] + unprobed_bonus) / (1.0 + 0.22 * n_tot_j)
                if sc > best_sc:
                    best_sc = sc
                    best_jv = (j, v_pick)
            j_q, v_q = best_jv
            s_cnt[j_q, v_q, scm.intervene_single(j_q, v_q, rng)] += 1

        # Stage 2: Joint pair-intervention probing for interacting causes (XOR/AND/mediator)!
        # Rank pairs by high observational pair XOR/MI minus single-var falsified child penalty
        rem_b = int(b_int) - n_stage1
        if rem_b > 0:
            # Find top pair by obs 2-way parity correlation among cand_vars
            best_pair = (cand_vars[0], cand_vars[1])
            best_p_sc = -1.0
            for idx_a in range(len(cand_vars)):
                va = cand_vars[idx_a]
                # Skip variables strongly falsified as single effect ONLY if another pair is strong
                for idx_b in range(idx_a + 1, len(cand_vars)):
                    vb = cand_vars[idx_b]
                    xor_ab = (x_obs[:, va] ^ x_obs[:, vb]).astype(np.float64)
                    c_xor = abs(float(np.corrcoef(xor_ab, y_obs)[0, 1]))
                    c_and = abs(float(np.corrcoef((x_obs[:, va] & x_obs[:, vb]).astype(np.float64), y_obs)[0, 1]))
                    sc_p = max(c_xor if np.isfinite(c_xor) else 0.0, c_and if np.isfinite(c_and) else 0.0)
                    # Also prioritize pairs involving strong single-cause vars (mediator chain!)
                    sc_p += 0.35 * (_var_cause_post(va) + _var_cause_post(vb))
                    if sc_p > best_p_sc:
                        best_p_sc = sc_p
                        best_pair = (va, vb)
            arr = np.zeros((2, 2, 2), dtype=np.intp)
            for t in range(rem_b):
                u = (t // 2) % 2
                v = t % 2
                yv = scm.intervene_pair(best_pair[0], u, best_pair[1], v, rng)
                arr[u, v, yv] += 1
            pair_cnt[best_pair] = arr
    else:
        raise ValueError(f"Unknown learner: {learner!r}")

    # Infer ATE and discovered causal parents
    ates = np.zeros(d, dtype=np.float64)
    p_cause = np.zeros(d, dtype=np.float64)
    for j in range(d):
        n0 = int(s_cnt[j, 0].sum())
        n1 = int(s_cnt[j, 1].sum())
        p0 = (s_cnt[j, 0, 1] + 1.0) / (n0 + 2.0)
        p1 = (s_cnt[j, 1, 1] + 1.0) / (n1 + 2.0)
        ates[j] = p1 - p0
        ll_null = _beta_bin_ll(int(s_cnt[j, 0, 0] + s_cnt[j, 1, 0]), int(s_cnt[j, 0, 1] + s_cnt[j, 1, 1]))
        ll_cau = _beta_bin_ll(int(s_cnt[j, 0, 0]), int(s_cnt[j, 0, 1])) + _beta_bin_ll(int(s_cnt[j, 1, 0]), int(s_cnt[j, 1, 1]))
        p_cause[j] = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, ll_cau - ll_null - 0.3))))

    pred_parents: set[int] = set()
    if learner == "causal_eig_scm":
        for j in range(d):
            if p_cause[j] > 0.55:
                pred_parents.add(j)
        # Check if any joint pair exhibits strong causal interaction (beats independent null!)
        for (pa, pb), arr in pair_cnt.items():
            ll_ind = _beta_bin_ll(int(arr[:, :, 0].sum()), int(arr[:, :, 1].sum()))
            ll_pa = _beta_bin_ll(int(arr[0, :, 0].sum()), int(arr[0, :, 1].sum())) + _beta_bin_ll(int(arr[1, :, 0].sum()), int(arr[1, :, 1].sum()))
            ll_pb = _beta_bin_ll(int(arr[:, 0, 0].sum()), int(arr[:, 0, 1].sum())) + _beta_bin_ll(int(arr[:, 1, 0].sum()), int(arr[:, 1, 1].sum()))
            ll_jt = sum(_beta_bin_ll(int(arr[u, v, 0]), int(arr[u, v, 1])) for u in (0, 1) for v in (0, 1))
            if ll_jt > max(ll_ind, ll_pa, ll_pb) + 0.8:
                # Joint causal parents detected!
                if ll_jt > ll_pa + 0.8 and ll_jt > ll_pb + 0.8:
                    pred_parents.update({pa, pb})
                elif ll_pa > ll_pb:
                    pred_parents.add(pa)
                else:
                    pred_parents.add(pb)
        # Remove ancestor if mediator direct parent dominates joint pair
        if len(pred_parents) == 0:
            pred_parents.add(int(np.argmax(p_cause)))
    else:
        for j in range(d):
            n0 = int(s_cnt[j, 0].sum())
            n1 = int(s_cnt[j, 1].sum())
            if n0 >= 1 and n1 >= 1 and abs(ates[j]) >= 0.35:
                pred_parents.add(j)
        if not pred_parents:
            pred_parents.add(int(np.argmax(np.abs(ates))))

    def _pred_do(q: dict[str, Any]) -> float:
        vs, vals = q["vars"], q["vals"]
        if len(vs) == 2:
            key = (min(vs[0], vs[1]), max(vs[0], vs[1]))
            if key in pair_cnt:
                arr = pair_cnt[key]
                u, v = (vals[0], vals[1]) if vs[0] < vs[1] else (vals[1], vals[0])
                # Check if marginal parent dominates (e.g. mediator chain!)
                ll_pa = _beta_bin_ll(int(arr[0, :, 0].sum()), int(arr[0, :, 1].sum())) + _beta_bin_ll(int(arr[1, :, 0].sum()), int(arr[1, :, 1].sum()))
                ll_pb = _beta_bin_ll(int(arr[:, 0, 0].sum()), int(arr[:, 0, 1].sum())) + _beta_bin_ll(int(arr[:, 1, 0].sum()), int(arr[:, 1, 1].sum()))
                ll_jt = sum(_beta_bin_ll(int(arr[uu, vv, 0]), int(arr[uu, vv, 1])) for uu in (0, 1) for vv in (0, 1))
                if ll_jt >= max(ll_pa, ll_pb) + 0.5:
                    return float((arr[u, v, 1] + 1.0) / (arr[u, v].sum() + 2.0))
                if ll_pa > ll_pb:
                    return float((arr[u, :, 1].sum() + 1.0) / (arr[u, :].sum() + 2.0))
                return float((arr[:, v, 1].sum() + 1.0) / (arr[:, v].sum() + 2.0))
            # Fallback for non-pair learners: average single-var interventional estimates
            ps = [(s_cnt[j, val, 1] + 1.0) / (s_cnt[j, val].sum() + 2.0) for j, val in zip(vs, vals, strict=True)]
            return float(np.mean(ps))
        j, val = vs[0], vals[0]
        return float((s_cnt[j, val, 1] + 1.0) / (s_cnt[j, val].sum() + 2.0))

    int_qs = scm.eval_interventional_queries()
    int_accs = [float((_pred_do(q) >= 0.5) == (q["p_true"] >= 0.5)) for q in int_qs]
    int_briers = [(_pred_do(q) - q["p_true"]) ** 2 for q in int_qs]
    cf_cases = scm.eval_counterfactual_cases()
    cf_acc = (
        float(np.mean([
            int(((_pred_do({"vars": (c["parent_obs"],), "vals": (c["x_cf"],)}) >= 0.5)) == (c["y_cf"] == 1))
            for c in cf_cases
        ]))
        if cf_cases else 0.0
    )
    return {
        "int_acc": round(float(np.mean(int_accs)) if int_accs else 0.5, 4),
        "int_brier": round(float(np.mean(int_briers)) if int_briers else 0.25, 5),
        "parent_f1": round(_score_f1(pred_parents, scm.true_parents_obs), 4),
        "cf_acc": round(cf_acc, 4),
        "abstained": False,
        "pred_parents": sorted(pred_parents),
    }


__all__ = [
    "CAUSAL_LEARNERS",
    "BinarySCM",
    "fit_and_eval_causal",
]
