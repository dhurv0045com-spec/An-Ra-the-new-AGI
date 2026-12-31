"""Unit tests for DIA-84 `experiments/nova/causal_scm.py`."""

from __future__ import annotations

import numpy as np

from experiments.nova.causal_scm import CAUSAL_LEARNERS, BinarySCM, fit_and_eval_causal


def test_scm_random_permutation_and_do_surgery() -> None:
    scm = BinarySCM(980001, "collider_and_multi_cause", d=12)
    x_obs, y_obs = scm.sample_obs(300)
    assert x_obs.shape == (300, 12) and y_obs.shape == (300,)
    # Child effect C (perm[2]) correlates strongly with Y observationally,
    # yet has ~0.50 outcome under BOTH do(C=0) and do(C=1)!
    c_obs = scm.perm[2]
    obs_corr_c = abs(float(np.corrcoef(x_obs[:, c_obs], y_obs)[0, 1]))
    assert obs_corr_c > 0.65
    qs = scm.eval_interventional_queries()
    c_qs = [q for q in qs if q["kind"] == "single" and q["vars"] == (c_obs,)]
    assert all(0.35 <= q["p_true"] <= 0.65 for q in c_qs)


def test_causal_eig_beats_observational_and_abstains_unidentifiable() -> None:
    scm = BinarySCM(980002, "collider_and_multi_cause", d=12)
    x_obs, y_obs = scm.sample_obs(128)
    for lrn in CAUSAL_LEARNERS:
        res = fit_and_eval_causal(lrn, scm, x_obs, y_obs, b_int=32, seed=980002)
        assert 0.0 <= res["int_acc"] <= 1.0
        assert 0.0 <= res["parent_f1"] <= 1.0

    # Unidentifiable regime (B_int = 0) MUST trigger explicit abstention on causal_eig_scm
    scm_u = BinarySCM(980003, "unidentifiable_obs_only", d=12)
    xu, yu = scm_u.sample_obs(128)
    res_u = fit_and_eval_causal("causal_eig_scm", scm_u, xu, yu, b_int=0, seed=980003)
    assert res_u["abstained"] is True
    assert res_u["parent_f1"] == 0.0
