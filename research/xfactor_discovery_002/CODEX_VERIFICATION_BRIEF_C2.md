# Codex Independent Verification Brief — AN-RA X-Factor 002 (Cycle 2)

**Branch:** `anra-hexcore`  
**Directory:** `research/xfactor_discovery_002/`  
**Python Runtime:** `C:\Users\ankit\AppData\Local\Python\pythoncore-3.14-64\python.exe` (`torch 2.11.0+cu128`, RTX 4050 GPU)

---

## 1. Exact Verification & Reproduction Commands

```powershell
# 1. Check branch
git branch --show-current
# Expected: anra-hexcore

# 2. Run Cycle 2 independent verifier (~3s, < 20 MB VRAM)
& "C:\Users\ankit\AppData\Local\Python\pythoncore-3.14-64\python.exe" -u -m research.xfactor_discovery_002.independent_verifier_c2
# Expected exit code: 0
# Expected stdout suffix: [VERIFIER_C2] overall_passed=True -> ...\state\codex_verification_report_c2.json

# 3. (Optional) Full RTX 4050 GPU experiment recomputation (~259s, peak VRAM ~37 MB)
& "C:\Users\ankit\AppData\Local\Python\pythoncore-3.14-64\python.exe" -u -m research.xfactor_discovery_002.gpu_experiments
```

---

## 2. Claims & Expected Invariants for Codex Audit

| ID | Claim | Verification Method | Expected Verified Values |
|---|---|---|---|
| **T5** | Exact bilinear Rayleigh $\kappa_a$ & oblique Householder $H_{\text{lat}}$ invariance in $\operatorname{GL}(d)$ | `verify_theorem5_exact_algebra` (float64) | `cases_verified = 8` ($d \in \{4, 5, 16, 64\}$), $\kappa_a$ error $< 10^{-5}$, $\Pi_1^2 = \Pi_1$ and $H_{\text{lat}}^2 = I_d$ error $< 10^{-10}$, `L=20` MSE $< 10^{-10}$, `aperiodic_n8_protected = true`. |
| **T6** | Subspace-Pipeline Escape (`DE = 0`, exact `L=2`, zero `L != 2`) & Theorem 6B closure | `verify_theorem6_subspace_pipeline_escape` + `Exp 1` | `pipeline_DE_err = 2.0`, `pipeline_L2_acc = 1.0` (`mse = 0.0`), `L=1,3,4` max output $< 10^{-12}$; on RTX 4050, `HexCore_EndoPGC` achieves `L=20 acc = 1.0` vs `LatentOpNet_AdamW` `0.2269` (`s4`) and `0.2093` (`s5`). |
| **Exp 2** | AN-RA `CausalTransformerV2` (`150,150` params) vs `HexCore_EndoPGC` | `cycle2_results.json::exp2_anra_transformer_benchmark` | `L=12` accuracy: `s4` `0.2500` vs `1.0000`; `s5` `0.1723` vs `1.0000`; `aperiodic_n8` `0.1614` vs `0.8316`. |
| **CE-7/8/9** | Adversarial limits: centralizer (`C_4`), noise (`DualCons` cure), Muon non-normal blow-up | `cycle2_results.json::exp5_adversarial_stress_tests` | `CE-7`: `0.50` -> `1.00` with `['a']`; `CE-8` ($\sigma=0.05$, `L=16`): `EndoPGC` `0.6909` vs `EndoDualCons_PGC` `1.0000`; `CE-9`: undamped `Muon_EndoPGC` on `aperiodic_n8` explodes norm (`3906.5`). |

---

## 3. Open Audit Targets for Codex

1. Verify Theorem 6B algebraically: $D E = I_n$ and $(I_d - E D) M_a E = 0 \implies D M_{a_L}\cdots M_{a_1} E = \prod_{t=L}^1 (D M_{a_t} E)$ for all $L \ge 1$.
2. Audit `NewtonSchulzMuon` vs `AdamW` on `aperiodic_n8` (`CE-9`) to characterize the exact stability condition on $\ker(D)$ when orthogonalized momentum updates interact with non-normal monoid transitions.
