# GAUNTLET IVIL v3.1 — AGI Discovery, Stage-0 Kill Gate & Multi-Seed Engine

**Package:** `gauntlet.ivil` | **Schema:** `gauntlet-ivil-report-v3.1` + `gauntlet-ivil-cross-runtime-v1` + `gauntlet-ivil-multiseed-v1` | **Probes:** **41** calibrated (`PASS` / `FAIL` / `UNSUPPORTED` / `NOT_APPLICABLE` / `ADAPTER_ERROR`)

GAUNTLET IVIL v3.1 evaluates **and discovers** AGI structures, algorithms, and architectures from first principles while comparing **Rust (`Xavier Iron`)**, **C++20 (`Xavier C+`)**, and **Python (`Xavier 12`, `Briareus V4` PyTorch CPU/CUDA)** — keeping `gauntlet/v95/` untouched and importing zero code from `experiments/` or `research/` at module load time.

## Quick Commands

```bash
python -m gauntlet calibrate-ivil   # 41/41 + grad_checkpointing+SDPA guard
python -m gauntlet calibrate-v4     # 32/32 + G02 4,096-discordant & MISSING_BASELINE_ROLE guard
python -m gauntlet ivil --list-probes
```

## Key Production Fixes & Upgrades in IVIL v3.1 / v4.1
1. **Directional Rademacher FD (`IVIL-ALG01`):** Replaces 4-coordinate FP32 scalar FD with 4-direction Rademacher directional FD + adaptive step sizing + ULP SNR gating (`g_norm * delta >= 50 * ulp * |L|`), eliminating deep 20M–100M FP32 rounding false failures.
2. **`backward_ctx` for `grad_checkpointing=True` + SDPA (`IVIL-ALG01/02/03/06`):** Wraps `loss.backward()` and HVP double-backward in optional caller-supplied `backward_ctx()`, calibrated on a real `torch.utils.checkpoint(..., use_reentrant=False)` SDPA block.
3. **`Stage0KillGateReport.max_future_leak` & `failure_summary`:** Both `causal_leakage_gate` paths emit `max_future_leak`; every GAUNTLET v4.1 stage report emits `failure_summary` (`TEST_ID:CODE:DETAIL`).
4. **Explicit Stage-2 Baseline Roles & Continuous `case_scores` (`G01/G02/G03`):** Eliminates silent index-0 baseline inversion (`ADAPTER_ERROR: MISSING_BASELINE_ROLE`), adds paired bootstrap 95% CI + Holm-Bonferroni on continuous `case_scores`, and adds non-LM `domain_axes` + continual retention-vs-plasticity joint checks in `G03`.
5. **5 New Developmental AGI IVIL Probes (`41` total) + 4 New v4.1 Testers (`C08..C11`, `32` total):**
   - `IVIL-ALG12`: Post-selection / double-dipping calibration on pure noise vs random-subspace control.
   - `IVIL-ARCH14`: Zero-marginal high-order shortcut-breaker (`parity3`, `xor_pair_and`, `major_pairs` in `D=32/64` distractors with 15% label noise).
   - `IVIL-COG09` / `C08`: Dual epistemic humility — fair `Bernoulli(0.5)` AND skewed `permutation(y)` without falsely rejecting calibrated base-rate predictions.
   - `IVIL-COG10` / `C09`: Continual returning-vs-novel interference (`A->B->A` vs `A->B->C`) & belief revision (`PRIOR -> UPDATE`).
   - `IVIL-COG11` / `C10`: Sequential concept-drift recovery & stable-stream false-alarm control.
   - `C11`: NOVA-T9 unseen modular/affine in-context rule induction (`(3*x+2)%11`, `(2*x+5)%11`).

## 41 Calibrated First-Principles Probes
- **Algorithm (`IVIL-ALG01`–`IVIL-ALG12`):** Directional FD/BPTT parity, loss descent, gradient rank/dead layers, continual nullspace/SFPE precision, Delta-KV tombstone erasure, MATH-SDPA Hessian sharpness, gradient conflict, optimizer/WD-leak invariants, N08 objective cancellation, learning/grokking trajectory, 10+ task plasticity decay, and post-selection calibration.
- **Architecture (`IVIL-ARCH01`–`IVIL-ARCH14`):** Effective rank geometry, accuracy-weighted causal ablation vs sham, causal vs distractor attribution, adaptive halting coupling, causal future-token leak kill gate, depth signal isometry, non-commutative state separation, memory horizon curve, activation interchange mediation, `O(T)` vs `O(T^2)` context scaling, isotropy cone gate, head specialization, OOD calibration/abstention, and zero-marginal high-order shortcut-breaker.
- **Cognition (`IVIL-COG01`–`IVIL-COG11`):** Compositional depth extrapolation, relational/overwritten-slot binding, tombstone memory revision, 4-view counterfactual/abstention, few-shot rule induction, active information acquisition, self-verification & backtracking, nested subroutine reuse, dual epistemic humility, returning-vs-novel interference, and sequential concept-drift control.
- **Infrastructure (`IVIL-INFRA01`–`IVIL-INFRA04`):** Batch latency/throughput curve, true parameter accounting & leak guard, determinism/batch/cross-backend parity, and binary checkpoint custody/reload.

See [`gauntlet/AGENT.md`](../AGENT.md) for the full 1-page hook contract reference, `A02` sham-control guidance, and `grad_checkpointing=True` / FP32 FD warnings.
