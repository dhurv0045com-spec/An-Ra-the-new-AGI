# Hexcore Architecture, Geometry & Learning Interaction Atlas

This atlas preserves **observed local CPU Level A–C evidence** ([nb1_quick.json](file:///C:/Users/ankit/.gemini/antigravity/worktrees/An-Ra-the-new-AGI-2/anra_hexcore/research/neon_hexcore_program/results/local_qualification/nb1_quick.json)–[nb4_quick.json](file:///C:/Users/ankit/.gemini/antigravity/worktrees/An-Ra-the-new-AGI-2/anra_hexcore/research/neon_hexcore_program/results/local_qualification/nb4_quick.json)) strictly separate from pending 2×T4 GPU confirmation runs.

---

## 1. 8-Geometry × 4-Dynamical-Regime Interaction Matrix (`nb1_quick.json`, 30 steps CPU)

Every geometry satisfied its exact mathematical invariant check (`invariants_valid = true`). Values are held-out long-horizon `test_mse` ($L=8$, lower is better):

| Geometry | `discrete_merge` ($\Delta_1$) | `so_rotation` ($SO(4)$) | `mixed_dual_cone` ($SO(2)\oplus\Delta_1$) | `signed_merge_ce16` (Signed Merge) | Scientific Takeaway |
|---|---:|---:|---:|---:|---|
| `delta1` | **0.141616** | 0.321390 | 0.157184 | 0.283094 | Optimal for unsigned Markov merges; blocked on signed transforms |
| `dual_fiber` | 0.214185 | 0.340804 | **0.115599** | 0.268860 | **Best overall on mixed continuous + discrete regimes** |
| `signed_l1` | 0.152011 | 0.245599 | 0.127265 | **0.076128** | Only constrained norm ball covering `CE-16` signed merges cleanly |
| `polar_l2` | 0.274356 | 0.254328 | 0.212902 | 0.212768 | Breaks on 2-to-1 merges (`Thm 13` $\|P\|_2=\sqrt{2}>1$) |
| `stinespring_cptp` | 0.142751 | 0.323252 | 0.120369 | 0.272866 | Sign-blind (`CE-15`), behaves like simplex transport |
| `delta_plus` | 0.160513 | 0.317217 | 0.209953 | 0.283699 | Sub-stochastic decay hurts long rollout vs `delta1` |
| `legacy` | 0.167017 | **0.241997** | 0.117089 | **0.059435** | Unconstrained-like local fit without strict semigroup guarantee |
| `unconstrained` | 0.167003 | **0.241997** | 0.117089 | 0.060144 | Can grow unbounded spectral norm at depth without guard |

---

## 2. Optimizer Routing × Architecture (`nb1_quick.json`, 16 steps CPU)

| Optimizer Configuration on `QIOSv2Model (micro)` | Step-1 CE | Final CE | Val CE | Val Acc | Diagnosis |
|---|---:|---:|---:|---:|---|
| `adamw` | 5.6437 | 3.1079 | **2.9730** | **0.5781** | Healthy init (`5.64` vs Gen-B `233`), smooth head optimization |
| `muon_v2` (hidden Muon + AdamW readout/embed) | 5.6437 | 3.2221 | 3.0868 | **0.5781** | Matches AdamW cleanly once DSR/readouts stay in AdamW |
| `certified_v2` (`muon_v2` + recurrent spectral cap `2.5`) | 5.6437 | 3.2239 | 3.0885 | **0.5781** | Domain-valid cap preserves accuracy with `CE-25` guarantee |
| `genb_buggy_certified` (Muon on readouts + global `1.5` cap) | 5.6437 | 5.0869 | 5.0817 | 0.4844 | **Directly reproduces Gen-B stagnation (-9.37 pp, +2.00 val loss)** |

---

## 3. Continual Retention × Input Feature Geometry (`nb2_quick.json`, 100% Parent Competence Verified)

| Method | `orthogonal_low_rank` (`old_after / forget / new`) | `correlated_high_rank` (`old_after / forget / new`) | Key Scientific Insight |
|---|---:|---:|---|
| `dsr_v2` (Full-Rank Nullspace + `CE-30` Cure) | **1.0000 / 0.0000 / 1.0000** (`rank_q1=6`) | **1.0000 / 0.0000 / 0.0000** (`rank_q1=32`) | Zero forgetting on both, **total plasticity freeze once dense features saturate `in_dim`** (confirms Hexcore Q14!) |
| `low_rank_dsr` (`N03`, `max_rank=16`) | **1.0000 / 0.0000 / 0.9948** (`rank_q1=6`) | 0.1510 / 0.8490 / **0.8646** (`rank_q1=16`) | Matches full `dsr_v2` on structured tasks while unlocking plasticity on dense tasks |
| `replay` (`64` stored examples) | 0.9479 / 0.0521 / 1.0000 | **0.5052 / 0.4948 / 0.9375** | Memoryful reference ceiling on dense correlated tasks |
| `lora` (`rank=8`, frozen base) | 0.4688 / 0.5312 / 0.9844 | 0.0000 / 1.0000 / 0.9792 | Fast new fit without protecting shared base projections |
| `ewc` (`strength=40`) | 0.0052 / 0.9948 / 1.0000 | 0.0000 / 1.0000 / 1.0000 | Diagonal Fisher fails under correlated representation shift |
| `finetune_wd` (`wd=0.05`) | 0.0052 / 0.9948 / 1.0000 | 0.0000 / 1.0000 / 1.0000 | Catastrophic forgetting reference |

---

## 4. Metacognitive Stopping & Causal Localization (`nb2_quick.json`)

- **Halting Control (`N04` vs `PureInternal`):** Supplying `[log|F|, singleton, conflict, verifier_residual, gauge_ambiguity]` raises 4-action held-out decision accuracy from **`0.6667`** (`PureInternalStoppingController`, `CE-14`-blind) to **`1.0000`** (`VerifierResidualStoppingController`, `+0.3333` gain).
- **Counterfactual Bisection (`CE-19`):** Locates step-2 fault in `4` log-depth queries when end-state differs, and explicitly flags `masked_at_end: true` when many-to-one state erasure hides the divergence at step `L`.

---

## 5. Multi-Architecture Preflight, Grafts & Causal Interventions (`nb3_quick.json`, `nb4_quick.json`)

- **Preflight (`u0000`):** All 9 model variants (`baseline_rope`, `pointer_rope`, `qios_v2`, `neon_cdce`, `graft_*`, `hitchhiker_hexcore`) pass AST FP16 static audit, CPU CUDA-Half emulation, and healthy init loss checks (`3.36–5.57`).
- **Local Causal Smoke (`nb4_quick.json`, micro, 14 steps CPU):**
  - `ConfirmLock`: `UNLOCKED / VERIFIED_COMPLETE`.
  - `graft_cdce` exhibits nonzero trained donor gradients (`donor_grad_norm = 0.1566`), live prediction causation (`disable_donor` flips `5/32 = 15.625%` of outputs, `max_logit_delta = 0.4424`), and solves `1/8` (`12.5%`) untouched confirm 4-view families (vs `0/8` for `parent`, `dense_ctrl`, `sham_ctrl`).
  - *Caveat:* CPU quick runs (`10–14` steps at `micro` scale) are preflight/mechanistic qualifications only; full `S3`/`S9`/`S20` learning curves and 3-seed McNemar/Bootstrap promotion depend on owner-launched 2×T4 GPU sessions (`NB3`, `NB4`).
