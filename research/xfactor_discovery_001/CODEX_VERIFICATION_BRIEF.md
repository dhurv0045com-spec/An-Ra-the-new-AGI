# Codex Independent Verification Brief — AN-RA X-Factor 001

**Branch:** `anra-hexcore`  
**Directory:** `research/xfactor_discovery_001/`  
**Python Runtime:** Pure Python 3.11 standard library only (zero external packages).

---

## 1. Exact Reproduction & Verification Commands

Run from repo root (`C:\Users\ankit\.gemini\antigravity\worktrees\An-Ra-the-new-AGI-2\anra_hexcore`):

```powershell
# 1. Verify active branch
git branch --show-current
# Expected: anra-hexcore

# 2. Run independent verification harness against saved Cycle 1 results (~2 seconds)
& "C:\Users\ankit\.local\bin\python3.11.exe" -u -m research.xfactor_discovery_001.independent_verifier
# Expected exit code: 0
# Expected stdout suffix: [VERIFIER] overall_passed=True -> ...\state\codex_verification_report.json

# 3. (Optional) Full deterministic recomputation of Cycle 1 (~120 seconds, < 25 MB RAM)
& "C:\Users\ankit\.local\bin\python3.11.exe" -u -m research.xfactor_discovery_001.run_discovery_cycle
```

---

## 2. Mathematical & Computational Claims to Audit

| ID | Claim | Independent Check Location | Expected Verified Values |
|---|---|---|---|
| **T1** | Augmented Parikh-SNF scale nullity & torsion-2 sign gauge | `independent_verifier.py::verify_theorem1_parikh_snf` | `s4_natural:fixed_length2` gives `SNF_fixed = [1, 1, 2]`, `learned_ed_nullity = 1` (witness `[-2, 1, 1, 1]`), and `unimodular_anchored` gives `SNF_fixed = [1, 1, 1]`. |
| **T2** | Exact weight-decay shrinkage $\gamma^* = (L/k)^{1/(L+2)}$ | `verify_theorem2_variational_law` + `CE-2` | Analytic $f'(\gamma^*) = 0$, $f''(\gamma^*) > 0$ across $L \in \{2,3\}, k \in \{2,3,4,6\}$; empirical `max_relative_error = 0.00577` ($< 0.02$). |
| **T3** | Balanced-factorization rank collapse on $M_b M_a$ | `verify_theorem3_exact_rank_bound` + `CE-3` | Exact rational rank of $M_b M_a$ is `3`; `A2_L2_adam_wd` gets `train_acc = 1.0` with `sigma_min(M_a) = 0.0` and `unseen_ac_acc = 0.75`. |
| **T4** | Ambient commutant $g$-torsion & Cayley regular corollary | `verify_theorem4_exhaustive_centralizers` + `CE-4` | Exhaustive $S_n$ scan: `c4_cycle` `(4, 2)`, `s4_natural` `(1, 1)`, `s3_natural` `(1, 1)`, `s3_regular` `(6, 4)`; every 2-torsion $Z$ preserves all length-2 words while altering length 1 & 3. |
| **CE-5** | Architecture tightening `A2 -> A3` drops $R_{\text{opt}}$ | `cycle1_results.json` (`CE-5`) | `s4_natural:fixed_length2`: `A2_R_opt = 1.0 -> A3_R_opt = 0.1667` (`R_opt_drop = 0.8333`); reversed on `unimodular_anchored` (`A3 = 1.0`). |
| **CE-6** | Honest failure boundaries of `A4_homotopy_modular` | `cycle1_results.json` (`CE-6`) | Negative-basin capture (`0/1` neg-bias, `2/6` random on `s4_natural`), `4/6` wrong orbit on `c4_cycle`, `3/4` incomplete unseen-2 on `mixed_group_proj`. |

---

## 3. Specific Open Questions for Codex Review

1. **Proof Audit of Theorem 2 Beyond Permutation Generators:** We proved $\gamma^* = (L/k)^{1/(L+2)}$ when $\|T_a\|_F^2 = n$ identically for all $a \in \Sigma$. Generalize and check the exact stationary equation when operators have heterogeneous Frobenius norms $\|T_a\|_F^2 = r_a \le n$ (e.g., mixed bijections and projections).
2. **Conjecture 1 Audit:** Verify whether applying a deterministic SNF torsion-coset flip $M_a \mapsto (-1)^{u_a} M_a$ after Phase 1 of `A4_homotopy_modular` eliminates negative-basin capture (`CE-6` failure mode 1) without modifying the training objective.
3. **Code & Budget Integrity Audit:** Confirm `compute_guard.py` enforces live RAM/disk checks (`< 512 MB` RAM, `< 300s` total runtime) and that `independent_verifier.py` shares no optimization code with `learners.py`.
