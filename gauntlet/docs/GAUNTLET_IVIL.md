# GAUNTLET IVIL v3.0 — AGI Discovery, Stage-0 Kill Gate & Multi-Seed Engine

**Package:** `gauntlet.ivil` | **Schema:** `gauntlet-ivil-report-v3` + `gauntlet-ivil-cross-runtime-v1` + `gauntlet-ivil-multiseed-v1` | **Probes:** **36** calibrated (`PASS` / `FAIL` / `UNSUPPORTED` / `NOT_APPLICABLE` / `ADAPTER_ERROR`)

GAUNTLET IVIL v3.0 evaluates **and discovers** AGI structures, algorithms, and architectures from first principles while comparing **Rust (`Xavier Iron`)**, **C++20 (`Xavier C+`)**, and **Python (`Xavier 12`, `Briareus V4` PyTorch CPU/CUDA)** — keeping `gauntlet/v4/` (28 testers) and `gauntlet/v95/` untouched and importing zero code from `experiments/` or `research/` at module load time.

## Quick Commands

```bash
python -m gauntlet calibrate-ivil
python -m gauntlet ivil --list-probes
python -m gauntlet ivil --subjects xavier12 xavier_c_plus xavier_iron briareus_v4 --hexcore-root <HEXCORE> --elendril-root <ELENDRIL> --cpp-build-dir <CPP_BUILD> --iron-build-dir <IRON_BUILD> --out <OUT_DIR>
```

## 6 Core Upgrades in IVIL v3.0
1. **Mandatory Stage-0 Causal Leakage Kill Gate (`run_ivil_stage0_kill_gate`) & Wrapper Fixes:** `audit_causal_future_mask` now accepts arbitrary callables (lambdas) and Mapping outputs without `ADAPTER_ERROR`; `estimate_hessian_top_eigenvalue` wraps HVP double-backward in a `MATH`-SDPA context so Flash/MemEfficient SDPA never crashes.
2. **Accuracy-Weighted Causal Necessity & Shuffled Tie-Safe Choices:** `IVIL-ARCH02` rejects bypasses that shift raw logits with zero accuracy drop (`BYPASS_MECHANISM_NO_ACC_DROP`); `_score_choice_panel` deterministically shuffles candidate order per case and marks exact tied/zeroed logits incorrect (`tie_rate`).
3. **Learning Dynamics & 10+ Task Plasticity (`IVIL-ALG10`, `IVIL-ALG11`):** `analyze_learning_trajectory` computes grokking delay, memorization gap, and accuracy per 1k examples / GFLOP; `IVIL-ALG11` enforces 10+ task continual plasticity decay and retention bounds.
4. **First-Class Architecture Gates & `O(T)` vs `O(T^2)` Context Scaling (`IVIL-ARCH10..13`):**
   - `IVIL-ARCH10`: log-log complexity exponent `T^alpha` & long-context accuracy (+ `detect_context_crossover_length`).
   - `IVIL-ARCH11`: representation isotropy cone collapse (`mean_abs_cosine`, `min_erank_ratio`; auto-falls back to `hidden_states_fn`).
   - `IVIL-ARCH12`: circuit/attention-head task specialization & redundancy.
   - `IVIL-ARCH13`: ID Expected Calibration Error, OOD abstention, and ID false abstention.
5. **Interactive Agentic Cognition (`IVIL-COG06..08`):** Active information acquisition (`IVIL-COG06`), self-verification & backtracking (`IVIL-COG07`), and subroutine reuse inside deeper unseen problems (`IVIL-COG08`).
6. **Multi-Seed Statistical Power & Horizon Guard (`gauntlet.ivil.multiseed`):** `assess_training_horizon_adequacy` flags undertrained regimes (`>=10M` params with `<10,000` steps → `UNDERTRAINED_HORIZON`), and `aggregate_multiseed_ivil_reports` reports 95% Student-t CIs, `CONFIRMED_LAW` vs `PRELIMINARY_LOW_SEED`, and pairwise arm comparisons (`IVIL_MULTISEED.json` / `.md`).

## 36 Calibrated First-Principles Probes
- **Algorithm (`IVIL-ALG01`–`IVIL-ALG11`):** Finite-diff/BPTT parity, first-order loss descent, gradient rank/dead layers, continual nullspace/SFPE precision, Delta-KV tombstone erasure, MATH-SDPA Hessian sharpness, multi-task gradient conflict, optimizer/WD-leak invariants, N08 objective cancellation, learning/grokking trajectory, and 10+ task plasticity decay.
- **Architecture (`IVIL-ARCH01`–`IVIL-ARCH13`):** Effective rank geometry, accuracy-weighted causal ablation vs sham, causal vs distractor attribution, adaptive halting coupling, causal future-token leak kill gate, depth signal isometry, non-commutative state separation, memory horizon curve, activation interchange mediation, `O(T)` vs `O(T^2)` context scaling, isotropy cone gate, head specialization, and OOD calibration/abstention.
- **Cognition (`IVIL-COG01`–`IVIL-COG08`):** Compositional depth extrapolation, relational/overwritten-slot binding, tombstone memory revision, 4-view counterfactual/abstention, few-shot rule induction, active information acquisition, self-verification & backtracking, and nested subroutine reuse.
- **Infrastructure (`IVIL-INFRA01`–`IVIL-INFRA04`):** Batch latency/throughput curve, true parameter accounting & leak guard, determinism/batch/cross-backend parity, and binary checkpoint custody/reload.
