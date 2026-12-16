# PROJECT AN-RA — Experiment-Completion Ledger (Gen A → Gen C-V4)

> **Purpose:** Complete, zero-silent-drop scientific accounting of every major experiment, proof, diagnostic, negative finding, invalidated confirmation, and owner-queued GPU campaign across `anra-hexcore`, `Elendril`, `hitchhiker`, `palantiri`, and `neon/hexcore-grand-discovery`.

## Status Taxonomy

| Status | Meaning |
|---|---|
| `COMPLETE_VALID` | Executed end-to-end with valid methodology, controls, and reproducible artifacts within its stated scope. |
| `COMPLETE_NEGATIVE` | Executed validly and falsified a hypothesis or revealed a genuine barrier (preserved in negative knowledge). |
| `COMPLETE_INSUFFICIENT` | Valid within a narrow scope (e.g., 1 seed, engineered features, or missing controls), requiring stronger follow-up. |
| `IMPL_INVALID` | Invalidated by an implementation or protocol defect (e.g., pre-lock confirmation leakage in NB4). |
| `BLOCKED_PREREQ` | Blocked on an upstream dependency. |
| `REPLACED_SUPERIOR` | Cleanly superseded by a stronger, cleaner experimental campaign. |
| `DEFERRED_COMPUTE` | Explicitly deferred for compute budget prioritization. |
| `READY_TO_RUN` | Code and test harness complete and verified; ready to execute immediately in a PyTorch environment. |
| `PENDING_OWNER_GPU` | Source-pinned, validated Kaggle 2×T4 GPU notebook ready for owner launch (local container has no CUDA/torch). |

---

## Complete Experiment Table

| ID | Gen | Branch | Experiment / Campaign | Status | Scope | Primary Evidence & Outcome |
|---|---|---|---|---|---|---|
| `EXP-GA-C4-01` | Gen A | `anra-hexcore` | C4-01 Causal Pathway Intervention & Mandatory State Transport (AR-CT) | `COMPLETE_VALID` | Math + Python/PyTorch | Established causal kill-switches (`disable_attention`, `disable_state_transport`, `invert_router`) and AR-CT mandatory state transport. |
| `EXP-GA-C4-05` | Gen A | `anra-hexcore` | C4-05 Spectral Guard Counterexample & Exact Contractive Projection | `COMPLETE_VALID` | Exact Math + Python | Counterexample to soft spectral guards; exact column-simplex / polar $\rho \le 1$ stability. |
| `EXP-GA-C5-01` | Gen A | `anra-hexcore` | Cycle 5 Dual-Fiber, FP-OSE & Bounded Learning-Rule Discovery | `COMPLETE_NEGATIVE` | Exact Math + CPU | Exposed Dual-Fiber sign-parity ambiguity & meta-learned rule failure to beat SGD on held-out suite. |
| `EXP-GA-C6-01` | Gen A | `anra-hexcore` | Cycle 6 QIOS (Thm 27), DSR Nullspace (Thm 26), Activity-Gated WD | `COMPLETE_VALID` | Exact Math + Python | Proved zero dormant decay until rank saturation (`CE-30`); historical commit `5c2dfb20` regressed code (`REG-01..07`), fully repaired in V4. |
| `EXP-GB-ELENDRIL-RREF` | Gen B | `Elendril` | Historical Elendril R-Ref + AR-CT vs Dense Baseline | `COMPLETE_INSUFFICIENT` | 1-seed historical GPU | `70.48%` vs Dense `47.55%` (+22.9pp), but single-seed without Sham-State or C4-01 causal controls → queued in Campaign C. |
| `EXP-GB-ELENDRIL-X7B` | Gen B | `Elendril` | Elendril X7B Session 1 (`belief-ce` S20 & 10-Family DIAG) | `COMPLETE_VALID` | 3-seed Kaggle 2×T4 | `belief-ce` S20: `64/64` familiar, `12/20` mid, `8/32` novel; 10-family DIAG zero-shot `0.00%–0.78%` (`3/384` novel-op-induction, `0/384` others). |
| `EXP-GB-HITCHHIKER-Y8B` | Gen B | `hitchhiker` | Hitchhiker Y8B Frozen Y8 32-Slot Memory Stress Suite | `COMPLETE_VALID` | Kaggle GPU | `384/384` clean reads & overwrites; `221/384` duplicate appends; `0/384` queried-key erasure. |
| `EXP-GB-PALANTIRI-SHIELD` | Gen B | `palantiri` | Palantiri FP16 AST Shield, Split-Disjointness Gate & Bellman Eval | `COMPLETE_VALID` | Verification Tooling | Prevents silent FP16 overflow & split leaks; integrated into all Gen C-V4 Kaggle notebooks. |
| `EXP-GC-NB1-NB2` | Gen C | `anra-hexcore` | Gen C NB1–NB2 Initial GPU Hexcore & DSR Smoke Runs | `REPLACED_SUPERIOR` | Kaggle T4 GPU | Superseded by NB3/NB4 diagnostics and Gen C-V4 Campaigns A–C. |
| `EXP-GC-NB3-COLLAPSE` | Gen C | `anra-hexcore` | Gen C NB3 Competitive Router Collapse Diagnosis (`DEF-11`) | `COMPLETE_NEGATIVE` | Kaggle T4 GPU | Caught irreversible $\alpha \to 0.002$ collapse under fast shortcuts + premature polarization (`CE-31`). |
| `EXP-GC-NB4-CONFIRM` | Gen C | `anra-hexcore` | Gen C NB4 S3/S9 Exploration & Confirmation Audit | `IMPL_INVALID` | Kaggle T4 GPU | Confirmation split leaked into pre-lock selection → formally invalidated as confirmation; replaced by hash-locked Campaign C. |
| `EXP-GV3-EXP1-N07` | Gen C-V3 | `anra-hexcore` | Gen C-V3 Exp 1: N07 Decoupled Router (Engineered Level 1) | `COMPLETE_INSUFFICIENT` | 5-seed JS Prototype | Solved Level 1 (`100%` L10), but missed `DEF-16` logit-scale asymmetry on Levels 2–3. |
| `EXP-GV3-EXP2-N08` | Gen C-V3 | `anra-hexcore` | Gen C-V3 Exp 2: N08 Full-Trajectory CDCE on Periodic CE-32 | `COMPLETE_INSUFFICIENT` | 5-seed JS Prototype | Broke periodic CE-32 with full trajectories, but lacked matched-budget identifiability controls & non-$\Delta_1$ baselines. |
| `EXP-GV3-EXP3-N09` | Gen C-V3 | `anra-hexcore` | Gen C-V3 Exp 3: N09 GSNP Expandable DSR (4-Task Prototype) | `COMPLETE_INSUFFICIENT` | 5-seed JS Prototype | Escaped 4-task saturation, but PyTorch module had `DEF-13` global-norm drift, `DEF-14` optimizer resize loss, `DEF-15` state_dict omission. |
| `EXP-GV4-PROOFS` | Gen C-V4 | `anra-hexcore` | Gen C-V4 Exact $\mathbb{Q}$ Proofs: Theorems 31–33 & CE-34..CE-36 | `COMPLETE_VALID` | Exact Rational Python | Verified exact `0` blockwise drift vs `576/169` global drift; `100x` N07 gradient ratio & `0` signal at $\rho=0$; $\gcd(t,m)=1$ identifiability bound. |
| `EXP-GV4-EXP1` | Gen C-V4 | `anra-hexcore` | Gen C-V4 Exp 1: N07 Levels 1–4, DEF-16 Cure (N07-v4), 8-Arm Ablation, CE-35 Active Escape | `COMPLETE_VALID` | 5-seed JS + Python Parity | Exposed `DEF-16` (`N07-v3` Level 3 = `28.6%` despite `opAcc=100%`); `N07-v4` Soft-RMS logit norm recovers Level 3 = `100.0%` & Level 2 = `64.0%`; stop-grad alone fails (`24.8%`); Active Querying escapes `CE-35` (`23.0% → 85.3%`). |
| `EXP-GV4-EXP2` | Gen C-V4 | `anra-hexcore` | Gen C-V4 Exp 2: N08 Matched-Budget Identifiability, Unstructured Inputs & AdaptiveFiberCDCE | `COMPLETE_VALID` | 5-seed JS Prototype | Equal `2.0` tgt/ex budget on Periodic L6: `sparse_coprime_step1 = 97.8%` vs `non_coprime_step2 = 34.7%`. `AdaptiveFiberCDCE` hits `0.000000` MSE on `SO(2)` (vs `0.3735` Fixed $\Delta_1$) and `0.0066` on `SignedParity`. |
| `EXP-GV4-EXP3` | Gen C-V4 | `anra-hexcore` | Gen C-V4 Exp 3: N09 8-Task Matrix, Thm 31 Zero Drift, Compression & Unknown Boundaries | `COMPLETE_VALID` | 5-seed JS + Python Parity | Exact `0.000000` expansion drift; `+11.6pp` to `+15.9pp` avg8 over v3; `low_rank=8` saves `32%` RAM (`88.0%` avg8); unknown boundaries: `3/3` novel, `0/2` false returns, `92.1%` avg4. Honestly documents replay16 ceiling (`93.4%`) and diagonal weakness on zero-mean anisotropy (`49.3%`). |
| `EXP-GV4-EXP4` | Gen C-V4 | `anra-hexcore` | Gen C-V4 Exp 4: Unified 8-Cell Synergy Matrix (`N07 × N08 × N09`) | `COMPLETE_VALID` | 5-seed JS Prototype | **Only** `N07+N08+N09` hits `UnifiedH = 1.0000` (`Ret=1.0`, `WorldA_L16_Ret=1.0`, `WorldB_L16=1.0`); all 7 incomplete cells score `UnifiedH = 0.0000`. |
| `EXP-GV4-PYTORCH-RUNTIME` | Gen C-V4 | `anra-hexcore` | Gen C-V4 PyTorch Runtime, Lifecycle, AMP/CUDA & JS-PyTorch Parity Suite | `READY_TO_RUN` | PyTorch CPU/GPU Suite | Complete unittest suite (`tests/test_gen_c_v4_pytorch_runtime.py`); syntax verified + pure-Python parity verified to `1e-10`; executes as Stage 1 of Campaign A on PyTorch/CUDA. |
| `EXP-GV4-KAG-A` | Gen C-V4 | `anra-hexcore` | Kaggle 2×T4 Campaign A: PyTorch Runtime Qual + Neural N07 (L1–L6) & N08 (HEX-V3 / AdaptiveFiber) | `PENDING_OWNER_GPU` | Kaggle 2×T4 Notebook | `notebooks/GEN_C_V4_CAMPAIGN_A_QUALIFY_N07_N08_T4X2.ipynb` |
| `EXP-GV4-KAG-B` | Gen C-V4 | `anra-hexcore` | Kaggle 2×T4 Campaign B: Neural Transformer N09 Continual Learning (8–16 Tasks, Compression, Unknown Boundaries) | `PENDING_OWNER_GPU` | Kaggle 2×T4 Notebook | `notebooks/GEN_C_V4_CAMPAIGN_B_N09_CONTINUAL_NEURAL_T4X2.ipynb` |
| `EXP-GV4-KAG-C` | Gen C-V4 | `anra-hexcore` | Kaggle 2×T4 Campaign C: 5-Seed Elendril R-Ref Replication, Hitchhiker Y8B Hybrids, S3/S9/S20 Unified Scaling & Sealed Post-Cohort Confirmation | `PENDING_OWNER_GPU` | Kaggle 2×T4 Notebook | `notebooks/GEN_C_V4_CAMPAIGN_C_CROSSBRANCH_ELENDRIL_HITCHHIKER_S20_T4X2.ipynb` |
