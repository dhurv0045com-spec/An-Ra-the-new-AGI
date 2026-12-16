# AN-RA / HEXCORE — Permanent Scientific Knowledge Registry

> **Canonical Path:** `research/neon_hexcore_program/RESEARCH_KNOWLEDGE_REGISTRY.md`  
> **Machine-Readable Companion:** `research/neon_hexcore_program/RESEARCH_KNOWLEDGE_REGISTRY.json`  
> **Schema Version:** `anra-knowledge-registry-v2.6`  
> **Last Updated:** `2026-12-15`  
> **Living Document Mandate:** Update this registry after every significant theoretical proof, GPU campaign, forensic rescore, architecture graft, or defect discovery. Never overwrite or conceal failed runs, unsuccessful seeds, or refuted hypotheses—reclassify them explicitly. Every entry enforces **one** `primary_status` tag plus separate structured `supporting_evidence`, `mathematical_validity`, `empirical_scope`, `implementation_maturity`, and `integration_readiness` metadata in the JSON companion.

---

## 0. Cross-Branch Zero-Merge Access Protocol

This registry is designed to be consumed directly by AI research agents operating on **`Elendril`**, **`hitchhiker`**, **`palantiri`**, **`anra-hexcore`**, **`neon/hexcore-grand-discovery`**, **`main`**, or any future branch **without merging branches or introducing code conflicts**.

### Instant Zero-Merge Retrieval Commands (Run from Any Branch)

```bash
# 1. Read directly from git object store without modifying working tree:
git fetch origin neon/hexcore-grand-discovery anra-hexcore
git show origin/neon/hexcore-grand-discovery:research/neon_hexcore_program/RESEARCH_KNOWLEDGE_REGISTRY.md

# 2. Pull ONLY the registry files into a local working tree (zero branch merge):
git checkout origin/neon/hexcore-grand-discovery -- \
  research/neon_hexcore_program/RESEARCH_KNOWLEDGE_REGISTRY.md \
  research/neon_hexcore_program/RESEARCH_KNOWLEDGE_REGISTRY.json

# 3. Raw HTTPS retrieval (zero git state required):
curl -sL https://raw.githubusercontent.com/dhurv0045com-spec/An-Ra-the-new-AGI/neon/hexcore-grand-discovery/research/neon_hexcore_program/RESEARCH_KNOWLEDGE_REGISTRY.md
curl -sL https://raw.githubusercontent.com/dhurv0045com-spec/An-Ra-the-new-AGI/anra-hexcore/research/neon_hexcore_program/RESEARCH_KNOWLEDGE_REGISTRY.md
```

### Strict Provenance Generations Tracked in This Registry

| Generation | Label | Authoritative Branch & Anchor Commit | Scope & Epistemic Role |
|---|---|---|---|
| **Gen A** | Original Hexcore Research (Cycles 1–7, C4-01..C4-08, P0) | `anra-hexcore` (`41f0d143` / `5c2dfb20`) | Exact $\mathbb{R}/\mathbb{Q}$ theorems (`Thm 1–27`), counterexamples (`CE-1–28`), standalone algebraic & 5-seed synthetic benchmarks, opt-in production primitives. |
| **Gen B** | Codex Independent GPU Validation & Kaggle Review | `anra-hexcore` (`7b6579e0`) | Independent CUDA evaluation across campaigns `B, D, E, F, G, O, R, S` (259 registered rows, 21 rescored endpoints, 9 gated retention jobs, 12 `S3` mechanism fits); exposed engineering/benchmark defects and dead-gate failures. |
| **Gen C** | Neon Hexcore Reconstruction & V2 GPU Campaign (`NB1–NB4`) | `neon/hexcore-grand-discovery` (`f368f75a`, `395d52ec`, `ca6f9f63`) | Rebuilt `research/neon_hexcore_program/` stack (`N01–N06`), `CE-29`/`CE-30` discoveries, `HEX-V3` 4-view zero-leak benchmarks, 2×T4 GPU runs (`NB1–NB4`), forensic rescoring of 43 checkpoints, and Grand Synthesis. |
| **Gen C-V3** | Mechanistic Breakthrough Prototypes (`N07–N09`) | `anra-hexcore` (`fd35efd9`) | Exact $\mathbb{Q}$ `Thm 28–30` / `CE-31..33` + 5-seed JS prototypes for `N07`, `N08`, `N09`; later audited in Gen C-V4 for lifecycle defects (`DEF-13..15`) and logit-scale asymmetry (`DEF-16`). |
| **Gen C-V4** | Scientific Completion, Regression/Lifecycle Repair & Unified Synergy | `anra-hexcore` (`0dc200a`) | Repaired all 7 commit-`5c2dfb20` regressions (`REG-01..07`) and 4 lifecycle/routing defects (`DEF-13..16`); proved `Thm 31–33` / `CE-34..36`; verified 5-seed `N07-v4`, `N08-v4` (`AdaptiveFiberCDCE`), `N09-v4` (`T=8` + compression + unknown boundaries), 8-cell Unified Synergy (`1.0000` ONLY for `N07+N08+N09`), exact `1e-10` JS–Python parity, Experiment Ledger, and Kaggle 2×T4 Campaigns A–C. |
| **Gen C-V5** | Independent Elendril V8-X8 Transfer Audit, Neural Reconstruction, GAUNTLET `HX01–HX10` & Palantiri L8 RFC | `anra-hexcore` (`6d97089`) | Forensically audited all 69 Elendril X8 S20/S50 GPU jobs (`DEF-17..22`, `CE-37..41`); proved exact $\mathbb{Q}$ `Thm 34–38`; reconstructed `N07-v5`, `N08-v5`, `N09-v5`, `HexCoreMuonV3`, `Curator v2`, `D04-v2`; shipped permanent `GAUNTLET` `HX01–HX10` (`10/10` dual-gate PASS) + Palantiri L8 RFC. |
| **Gen C-V6** | Fundamental Unresolved Problems of AN-RA (Hitchhiker Y7/Y8/Y8B Synthesis & Four Invariance Laws) | `anra-hexcore` (`f844c60`) | Unified all 10 fundamental problems (`P1–P10`) into 4 Invariance Laws; proved exact $\mathbb{Q}$ & combinatorial `Thm 39–47` / `CE-42..50` (9/9 verified); implemented 8 pure-Python reference modules (`hexcore_foundations.py`); verified via 4 controlled 5-seed experiments (`exp_v6_1..4`). |
| **Gen C-V7** | Non-Monotonic Memory (`PDTAM`), Zero-Label Coprime-Depth (`Bézout-Transpose`) & Deep Sub-Linear Continual (`CSB-GSNP N09-v6`) | `anra-hexcore` (`d98281b`) | Solved `Q-P1.2` (Hitchhiker Y8B `0/384` erase & `221/384` conflict walls), `Q-P2.1` (zero-step-label operator discovery + sharp `CE-52` boundary), and `Q-P2.2` (`T=20` deep trunk continual learning beyond `d/r` with `0.000` forgetting/drift); proved `Thm 48–50` / `CE-51..53`; shipped Donors `D18–D19` & GAUNTLET `HX11–HX13`. |
| **Gen C-V8** | Policy Observability (`DEF-23` Cure), Factored VoC (`D20`), Double-Bank CRN (`D21a`), Multi-Sensor Bellman DP (`D21b`) & Variable-Stake Transfer | `anra-hexcore` (`gen-c-v8-head`, response to `da7b8f7`) | Audited & extended Codex/Astra V9/V9.1 handoff (`research/v9/DECISION_IDENTIFIABILITY.md`, Elendril `767eb7a`): repaired `DEF-23` (`exp_v5_4` `regime===3` leak) & `DEF-24` (X9 `6,144/6,144` single-class BCE); proved exact $\mathbb{Q}$ `Thm 51–54` / `CE-54..57` (`3/25` minimax floor, `+1/4` single-bank optimism, `1527/2500` vs `57/100` 2-sensor action-ranking reversal, `90/201` fixed-prize ceiling); wired opt-in `FactoredVoCActionHead` (`D20`) in `anra/core/hexcore_state.py`; verified 3 controlled 5-seed bridges (`exp_v8_1..3`) & GAUNTLET `HX14–HX16` (`16/16` dual-gate PASS). |
| **Gen C-V9** | Group-Catalyzed Semigroup Recovery (`Thm 55`), Non-Markovian `DTSG-Core` (`Thm 56`) & Palantiri V9 6-Identity Ledger (`Thm 57`) | `anra-hexcore` (`gen-c-v9-head`) | Solved non-invertible semigroups via invertible catalysis (`K-2.8`), solved unbounded LIFO stacks & Gauntlet 2.1 stale-evidence mirage (`K-2.9`, `D22`), implemented Palantiri V9 6-Identity Replication Accounting Ledger (`K-7.3`, `D23`), and added GAUNTLET `HX17–HX19`. |
| **Gen C-V10** | Next-Gen Generalizable Reasoning & Continual Intelligence (`HexBlock-v8`, `HexCoreMuonV4`, `Curator v3`, `CSB-GSNP v2 + 15% Replay + Auto-SFPE`, Grounded RLVR VoC & `GAUNTLET v2` 9-Profile Bridge) | `anra-hexcore` (`gen-c-v10-head`) | Eliminated all 6 empirical V8–X9A defects; proved `Thm V10-1..V10-4` & `CE-62..64`; shipped 6 modules (`research/gen_c_v10_nextgen/`) passing **9/9 hard verification gates** (`K-2.10`, `K-4.4`, `K-5.6`, `K-6.6`; Donors `D24–D27`) and scoring **9/9** `GAUNTLET v2` rating profiles (mean `98.99`, `0` `None`). |
| **Sibling** | Ecosystem Donors (`Elendril`, `Hitchhiker`, `Palantiri`) | `Elendril` (`767eb7a`), `hitchhiker` (`f101d7f4`), `palantiri` (`ca5bcef`) | `PointerRoPE` + `X7B`/`X8`/`V9`/`V9.1` runs, Hitchhiker `Y7/Y8/Y8B` scaling/program/reader/stopping/32-slot memory evidence, Level-7/8 Palantiri runtime & GAUNTLET harness. |

---

## 1. Epistemic Classification System

Every entry in this registry carries **exactly one primary epistemic status tag** so downstream agents never conflate an algebraic theorem with an LLM-scale neural proof or an unverified prototype:

| Tag | Meaning | Evidence Bar Required |
|---|---|---|
| `[PROVEN-MATH]` | **Proven Mathematics** | Exact symbolic or rational (`fractions.Fraction`) proof / counterexample witness verified over $\mathbb{R}$ or $\mathbb{Q}$. Holds unconditionally within stated mathematical assumptions. |
| `[EMPIRICAL-SPECIALIZED]` | **Specialized Empirical Success** | Multi-seed reproducible victory (`>= 3–5` seeds) on well-defined synthetic, algebraic, structured symbolic, or low-dimensional regimes, with explicit boundary conditions documented. |
| `[PROMISING-NEURAL]` | **Promising Neural Mechanism** | Real neural/GPU signal with verified causal wiring or statistically significant gains on controlled tasks, but still gated by known scaling, supervision, or routing prerequisites before general deployment. |
| `[ENGINEERED-CAPABILITY]` | **Engineered Capability / Infrastructure** | Verified drop-in algorithm, parallel kernel, safety guard, statistical harness, or diagnostic tool with exact unit/parity tests and clear interface contracts. |
| `[FAILED-HYPOTHESIS]` | **Failed / Refuted Hypothesis** | Falsified by exact counterexample or controlled empirical test. Preserved permanently so future branches never repeat the dead end. |
| `[IMPL-DEFECT]` | **Implementation / Experimental Defect** | Code, initialization, optimizer-routing, benchmark-leak, or evaluation-harness bug discovered via forensic audit (marked `[REPAIRED]` or `[OPEN]`). |
| `[UNRESOLVED]` | **Unresolved Research Problem** | Fundamental open barrier whose failure mode is precisely localized, with falsifiable experiments queued. |

### Quick Agent Retrieval Index (By Capability Need)

- **Need to audit dataset ambiguity or pick optimal active queries?** → **Domain 1** (`K-1.1`–`K-1.5`)
- **Need stable recurrent operators or $O(\log T)$ scans without gradient explosion?** → **Domain 2** (`K-2.1`–`K-2.7`)
- **Need to combine Attention with a recurrent reasoning core without bypass starvation?** → **Domain 3** (`K-3.1`–`K-3.6`)
- **Need Muon / spectral-norm stability or algebraic initialization?** → **Domain 4** (`K-4.1`–`K-4.4`)
- **Need continual learning / dormant skill retention with ZERO replay buffer?** → **Domain 5** (`K-5.1`–`K-5.5`)
- **Need reliable halting, VoC pricing, multi-sensor inquiry, or error localization?** → **Domain 6** (`K-6.1`–`K-6.5`)
- **Need representation-invariant 4-view benchmarks, FP16 shields, or graft harnesses?** → **Domain 7** (`K-7.1`–`K-7.2`)

---

## 2. Capability-Organized Knowledge Classification

---

### Domain 1: Algebraic Identifiability, Symmetry Discovery & Active Epistemic Querying

#### `K-1.1` — Compositional Gauge Identifiability (`CCGA`, Parikh-SNF, Ambient Centralizer & Hankel Floor)
- **Epistemic Status:** `[PROVEN-MATH]` · `[ENGINEERED-CAPABILITY]` *(Atlas ID: `M01`)*
- **What it does:** Determines *before* gradient training whether an observed compositional dataset uniquely identifies its hidden transformation rules, computes exact unidentifiable symmetry groups (`Aut`), and lower-bounds minimal latent state dimension via exact rational Hankel rank.
- **How it works:** Builds the Parikh exponent matrix of observed operator sequences, computes its exact Smith Normal Form (`exact_snf_invariant_factors`) over $\mathbb{Z}$ to detect torsion/gauge non-identifiability (e.g., $\mathbb{Z}_4$ sign/phase ambiguity in $L=2$ products), computes the ambient centralizer dimension of learned operators, and runs exact Gaussian elimination over $\mathbb{Q}$ (`exact_hankel_rank_q`) on trajectory Hankel matrices.
- **Mathematical foundations:**
  - **Theorems 1–4, 11, 20 (`Ho-Kalman` / `Hankel` floor):** No learner or optimizer can recover a latent realization with dimension $r < \operatorname{rank}_{\mathbb{Q}}(H)$, nor break an observational symmetry subgroup $G \le \operatorname{Aut}(\mathcal{D})$ without symmetry-breaking witnesses (`CE-11`, `CE-13`, `CE-17`, `CE-20`).
  - **Exact rational verification:** `proofA_identifiability_obstructions.py` (Gen A Cycle 5) and `exp_nb1_mechanisms.py` (Gen C) verify exact $\mathbb{Q}$-rank and `CE-13` unsegmented $L \ge 2$ collisions.
- **Experimental evidence:**
  - **Gen A:** Zero-false-positive detection of exact identifiability barriers across Cycles 1, 4, 5, 6 (`tests/test_hexcore_cycle5_pure.py` passes `test_exact_hankel_rank_q`).
  - **Gen B:** Exposed that `public_machine` under `policy="random"` had **53.6%** unidentifiable automata edges—directly explaining why Gen B native runs could not exceed chance.
  - **Gen C (`NB1_FULL.json`):** `HEX-V3` oracle identifiability verified at **1,024/1,024 (100%)** across all 4 families (`automata`, `register_alu`, `pointer_graph`, `dyck_stack`), with exact `CE-13` witness passing.
- **Limitations:** Exact SNF/Hankel diagnostics assume finite discrete or linearizable bilinear state transitions; for open-ended natural language they serve as synthetic preflight audits rather than raw-text parsers.
- **Dependencies:** Pure Python standard library (`fractions.Fraction`); zero PyTorch/GPU requirement.
- **Exact source implementation:**
  - `anra-hexcore`: `training/hexcore_curator.py` (`exact_snf_invariant_factors`, `exact_hankel_rank_q`, `diagnose_continual_regime`)
  - `anra-hexcore`: `research/xfactor_discovery_005/proofA_identifiability_obstructions.py`
  - `neon/hexcore-grand-discovery`: `research/neon_hexcore_program/benchmarks/identifiable_worlds.py` (`public_oracle_solve`, `audit_benchmark_integrity`)
- **Integration & independent test protocol:** Run `exact_snf_invariant_factors` and `public_oracle_solve` on any newly proposed symbolic/compositional dataset *before* launching GPU training to guarantee zero unidentifiable edges. Verify via `python3 tests/test_hexcore_cycle5_pure.py` and `pytest research/neon_hexcore_program/tests/test_benchmarks_and_oracles.py`.

---

#### `K-1.2` — Active Epistemic Gauge-Challenger (`Symmetry-Twin`, `CSPH-VOI` & Palantiri Bellman DP)
- **Epistemic Status:** `[EMPIRICAL-SPECIALIZED]` · `[PROVEN-MATH]` *(Atlas ID: `M02`)*
- **What it does:** Resolves observational ambiguities using minimal active oracle queries when standard ensemble uncertainty (`QBC`) collapses to zero disagreement due to shared wrong priors (`CE-12`).
- **How it works:** Instead of relying on accidental ensemble variance, the learner constructs a **training-consistent symmetry twin** (searching inside the learned model's own equivalence gauge group) and chooses the query maximizing cost-aware Value of Information (`VOI = expected_accuracy_gain - query_cost`), benchmarked against Palantiri's exact finite-horizon Bellman DP oracle (`solve_bellman_dp`).
- **Mathematical foundations:** Theorem 10 & `CE-12` (collapsed ensemble QBC exhibits 0 disagreement on $C_4$ symmetries); cost-aware sequential decision optimality via exact Bellman DP over belief partitions.
- **Experimental evidence:**
  - **Gen A (Cycle 4 `exp7a` & Cycle 5 `expD`):** Resolves planted symmetries in $\lceil \log_2 |\operatorname{Aut}| \rceil$ queries where collapsed ensembles stall at `0` disagreement.
  - **Gen B:** `F` factorial arm `twin_query` showed `-1.22 pp` marginal effect at `~6%` chance accuracy (confounded by unconverged base models; non-decisive).
  - **Gen C (`NB1_FULL.json`):** `symmetry_twin_voi_agent` matched Palantiri's exact `solve_bellman_dp` policy across all regimes: `QUERY` on ambiguous cheap-query states (`ambig_cheap`), `ANSWER` on expensive (`ambig_expensive`) or already-certain (`certain_cheap`) states.
- **Limitations:** Exact Bellman DP scales only to finite tractable belief partitions; neural active agents must approximate the twin generator when latent symmetries are continuous.
- **Dependencies:** `training/hexcore_curator.py` (`cost_aware_voi_select`) or `anra_v5.planthir` Bellman DP solver.
- **Exact source implementation:**
  - `anra-hexcore`: `training/hexcore_curator.py` (`cost_aware_voi_select`)
  - `neon/hexcore-grand-discovery`: `research/neon_hexcore_program/core/learning_algorithms.py` (`symmetry_twin_voi_agent`), `research/neon_hexcore_program/benchmarks/identifiable_worlds.py` (`build_epistemic_voi_episode`)
- **Integration & independent test protocol:** Couple `symmetry_twin_voi_agent` to any tool-calling or interactive environment where querying costs tokens/latency. Verify via `pytest research/neon_hexcore_program/tests/test_benchmarks_and_oracles.py -k bellman`.

---

#### `K-1.3` — Relational Bisimulation Alignment (`RBA` & Repaired Procrustes Continuous `SG-RBA`)
- **Epistemic Status:** `[EMPIRICAL-SPECIALIZED]` *(Atlas ID: `M02` / `N02`)*
- **What it does:** Aligns equivalent dynamical worlds presented in completely different surface representations (symbolic permutations, linguistic renamings, or continuous orthogonal coordinate rotations) without privileged state labels.
- **How it works:** Discrete `find_relational_bisimulations` solves graph isomorphism over learned transition semantics; continuous `repaired_continuous_sgrba` (`N02`) builds equivariant spectral-gram features and solves an explicit orthogonal **Procrustes** alignment over anchor trajectories, replacing Cycle 7's broken heuristic eigenspace sign-sorting.
- **Mathematical foundations:** `CE-17` (without symmetry-breaking anchors, $|\operatorname{Aut}|=8$ enforces a `0.25` alignment floor) and `CE-24` (commuting $SO(2)\times SO(2)$ spectra admit continuous eigenplane gauge rotations requiring anchor fixing).
- **Experimental evidence:**
  - **Gen A (Cycle 6 `exp2` & Cycle 7 `exp4`):** Discrete RBA verified exact in `tests/test_hexcore_cycle6_pure.py`. Cycle 7 `exp4` exposed a bug (`ce24_continuum_barrier_confirmed: false`, 2-anchor degraded to `0.6957` error).
  - **Gen C (`NB1_FULL.json`, 5 seeds):** `repaired_continuous_sgrba` (`N02`) completely repaired Cycle 7's failure on commuting $SO(2)\times SO(2)$: **`0.000000`** error at $\sigma=0.0$ (both `0-anchor` and `2-anchor`), with smooth quadratic perturbation scaling (`0.00371 / 0.00380` at $\sigma=0.01$, `0.09288 / 0.09484` at $\sigma=0.05$, `0.37329 / 0.37923` at $\sigma=0.10$).
- **Limitations:** Assumes near-isometric / orthogonal coordinate transforms between views; non-isometric nonlinear distortions require learned encoder alignment before Procrustes matching.
- **Dependencies:** PyTorch (`torch.linalg.svd`) or NumPy/pure Python for discrete graph matching.
- **Exact source implementation:**
  - `anra-hexcore`: `training/hexcore_curator.py` (`find_relational_bisimulations`)
  - `neon/hexcore-grand-discovery`: `research/neon_hexcore_program/core/learning_algorithms.py` (`repaired_continuous_sgrba`, `_build_affine_equivariants`)
- **Integration & independent test protocol:** Use `repaired_continuous_sgrba` as a representation-invariance diagnostic or cross-renderer adapter calibrator. Verify via `pytest research/neon_hexcore_program/tests/test_algorithms_dsr_metacog.py -k sgrba`.

#### `K-1.4` — Law II: Four-Cell Counterfactual Orthogonalization, 1-Shot Syntax Quotient Inference & Active Information-Rank Sampling (`Thm 41–42, 45`)
- **Epistemic Status:** `[PROVEN-MATH]` *(Primary; Supporting: `[EMPIRICAL-SPECIALIZED]` 5-seed bridge `exp_v6_2`, `exp_v6_3A`)*
- **What it does:** Resolves three Hitchhiker Y8 shortcut failures simultaneously: eliminates parity/instruction-free shortcuts in program learning (`193/384` parity vs `107/384` learner), infers unseen surface-syntax conventions from 1 grounded demonstration (`0/384` unseen syntax), and explains + accelerates the `0/192 -> 192/192` fixed-vs-fresh procedural data transition.
- **How it works:** (1) `FourCellProgramOrthogonalizer` constructs balanced 4-cell quartets (relevant 1-bit, irrelevant 1-bit, constant-parity 2-bit, and identical-input instruction edit) paired with latent step-factorized execution; (2) `QuotientConventionInferencer` separates 1-shot structural convention inference (with flanking distractors or clause segmentation) from canonical graph execution; (3) `ActiveInformationRankSampler` queries orthogonal complements of the empirical feature span with D-optimal post-saturation Fisher balancing.
- **Mathematical foundations:** Exact $\mathbb{Q}$ & combinatorial proofs (`proof_gen_c_v6_theorems.py`): `Thm 41` / `CE-44` proves Y8 1-bit twins give exact `1/2` parity family accuracy while 4-cell quartets force `0/N` for all instruction-ignoring functions; `Thm 42` / `CE-45` discovers the exact bare-chain shift-involution obstruction (`(FWD,LAST) <-> (REV,FIRST)`) and proves 1 flanked or clause-segmented demo uniquely pins all 4 conventions; `Thm 45` / `CE-48` proves fixed-rank zero-train-loss ambiguity and exact `H_m` (`2.72×` at `m=8`) active-EIG speedup over coupon-collector fresh sampling.
- **Experimental evidence (5 seeds):** `exp_v6_2A` (unseen depth-4 programs): parity `0.503` Y8-twin -> `0.000` 4-cell, `four_cell_latent` **`1.000`**; `exp_v6_2B` (continuous 8D 4-hop transfer): `fixed_low_rank` `0.075` (`train_mse=0`), `random_fresh` `0.025` at `N=8` (`0.825` at `N=24`), **`active_eig` `1.000` at `N=8, 14, 24`**; `exp_v6_3A` (3 unseen syntaxes): `fixed_surface` `0.085`, `bare_1demo` `0.757` (`ambig=0.67`), **`quotient_flanked_1demo` `1.000` (`ambig=0.00`)**.
- **Limitations:** Discrete convention inference assumes entity lexing and a finite structural syntax hypothesis class; latent program learning uses training-time step supervision; open-domain natural language paraphrases require continuous alignment `[UNRESOLVED]`.
- **Dependencies:** Pure Python (`hexcore_foundations.py`); zero external dependencies.
- **Exact source implementation:** `research/gen_c_v6_foundations/hexcore_foundations.py`, `proof_gen_c_v6_theorems.py`, `exp_v6_2_algorithm_acquisition_and_data_rank.mjs`, `exp_v6_3_representation_invariance_and_control.mjs`.
- **Integration & independent test protocol:** Run `python3 -m unittest tests/test_gen_c_v6_foundations_pure.py`.

---

#### `K-1.5` — Variable-Stake Active Unit Acquisition & Counterfactual Distractor-Invariant Neural Transfer (`Thm 54`, `CE-57`)
- **Epistemic Status:** `[PROVEN-MATH]` *(Primary; Supporting: `[EMPIRICAL-SPECIALIZED]` 5-seed bridge `exp_v8_3`)*
- **What it does:** Characterizes exactly when an unknown pricing/unit convention $g_u(w, f) = u \cdot w + f$ ($u \in \{0, \dots, 200\}$) can be acquired purely from binary buy/pass decisions and transferred to unseen reward stakes, unseen weight multipliers $w \in \{2, 3, 4\}$, out-of-distribution irrelevant price distractors, and mid-episode convention reversals.
- **How it works:** Combines `VariableStakeUnitIdentifier` (exact bisection offers $R = k + 10, w = 1, f = 0$ with automatic contradiction-triggered convention-reversal reset) with a neural convention encoder trained purely on single-weight binary outcomes plus a **counterfactual distractor-invariance penalty** $\|u_{\text{hat}}(d) - u_{\text{hat}}(d')\|^2$ feeding a factored margin head.
- **Mathematical foundations:** Exact proof (`proof_gen_c_v8_theorems.py`, `Thm 54` & `CE-57`): under fixed prize $R = 100$ and abstain $10$, all `111` rules $u \ge 90$ never buy for any $w \ge 1, f \ge 0$ (hard ceiling `90/201` unique rules), whereas variable-stake binary search uniquely identifies all `201/201` rules in $\le \lceil \log_2 201 \rceil = 8$ offers.
- **Experimental evidence (5 seeds, `exp_v8_3`):** At $k = 8$ offers: `fixed_prize_active` `89/201`, fair shared-schedule `variable_stake_random` `0/201`, **`variable_stake_active_bisection` `201/201`**. On unseen high stakes & unseen multipliers $w \in \{2, 3, 4\}$: `no_context_control` `0.543` (`MAE 55.24c`), `shuffled_outcome_control` `0.675`, `fixed_prize_transfer` `0.733`, `neural_unreg_distractor_shift` `0.736` (5× OOD distractor breakdown), **`neural_invariant_variable_stake` `0.947` (`MAE 2.68c`)**, **`neural_invariant_distractor_shift` `0.923` (`MAE 2.80c`)**, **`neural_invariant_conv_reversal` `0.944` (`MAE 2.78c`)**.
- **Limitations:** Neural bridge uses structured summary features over offer histories; end-to-end raw-token BPE/byte Transformer replication on S9/S20 GPU remains `[UNRESOLVED]`.
- **Dependencies:** Pure Python (`hexcore_voc_controller.py`); zero external dependencies.
- **Exact source implementation:** `research/gen_c_v8_decision_voc/hexcore_voc_controller.py` (`VariableStakeUnitIdentifier`), `proof_gen_c_v8_theorems.py`, `exp_v8_3_variable_stake_unit_transfer_and_controls.mjs`.
- **Integration & independent test protocol:** Run `python3 -m unittest tests/test_gen_c_v8_pure.py` and `node research/gen_c_v8_decision_voc/exp_v8_3_variable_stake_unit_transfer_and_controls.mjs`.

---

### Domain 2: Compositional State Geometries, Contractive Cones & Parallel Execution

#### `K-2.1` — Metric Geometry Duality & 8-Geometry Contractive Operator Family
- **Epistemic Status:** `[PROVEN-MATH]` · `[EMPIRICAL-SPECIALIZED]` *(Atlas IDs: `M06–M10`, `M19`)*
- **What it does:** Provides domain-matched contractive operator parameterizations (`delta1`, `delta_plus`, `polar_l2`, `signed_l1`, `dual_fiber`, `stinespring_cptp`, `legacy`, `unconstrained`) that prevent exponential state explosion over deep rollouts ($L=16..64$) while matching the exact algebraic topology of the task.
- **How it works:** Maps unconstrained parameter matrices onto norm-preserving or contractive manifolds: column-stochastic simplex $\Delta_1$ (`sum == 1`, nonneg) via softmax/Euclidean projection, sub-stochastic $\Delta_+$ (`sum <= 1`), signed $\ell_1$ ball (`sum |col| <= 1`), Polar $\ell_2$ orthogonal/contractive cone ($\sigma_{\max} \le 1$), or block-direct-sum `DualFiber` ($\text{Polar }\ell_2 \oplus \Delta_1$).
- **Mathematical foundations:**
  - **Theorem 13 (Euclidean Merge Obstruction):** Any exact $k$-to-$1$ discrete state merge matrix $P$ satisfies $\|P\|_2 = \sqrt{k} > 1$; therefore Euclidean contraction ($\sigma_{\max} \le 1$, e.g., Polar $\ell_2$) **cannot** represent exact discrete merges without loss.
  - **Theorem 14 & 16 (`CE-15`, `CE-16`):** Stinespring-CPTP density transport $\rho \mapsto \sum K_i \rho K_i^\top$ destroys global sign (`CE-15`: `42%` sign acc at $12\times$ FLOPs); nonnegative $\Delta_1/\Delta_+$ cannot express signed irreversible merges (`CE-16`), which require signed $\ell_1$ balls (at the cost of $\mathbb{Z}_2$ parity ambiguity `(-A)(-B)=AB`).
- **Experimental evidence:**
  - **Gen A (`C4-06`, `C4-08`):** `Delta1` / `Delta+` achieved **1.0000** accuracy on hidden-world rollouts up to `N=128, L=64` (5/5 seeds) and **1.0000** on unfamiliar Dyck-1, 4×4 Grid Navigation, and Mod-16 ALU (vs `0.00` for unconstrained RNN at `L=32, 64`).
  - **Gen B:** Never tested 7 of the 8 geometries (only `Delta1` was used inside unconverged native runs).
  - **Gen C (`NB1_FULL.json`, GPU 5 seeds, 600 steps, Depth 2 → Depth 16, `d ∈ {4, 8}`):** Confirmed Theorem 13 cleanly:
    - On `discrete_merge (d=8)`: `unconstrained` exploded (`MSE = 2.5737 ± 5.527`, `max_spec = 12.29`), while **`delta1`** stayed bounded (`MSE = 0.0180 ± 0.0268`, `max_spec = 1.98`; `0.00034` at `d=4`).
    - On `so_rotation (d=8)`: **`polar_l2`** was the best strictly contractive manifold (`MSE = 0.0519 ± 0.0673`, `max_spec = 0.9981` vs `delta1` `0.1432`).
    - On `signed_merge_ce16`: **`signed_l1`** (`0.0774` at `d=8`, `0.0000` at `d=4`) beat `delta1` (`0.1514`) and `polar_l2` (`0.1298`).
    - On `non_normal_jordan`: `unconstrained` exploded (`max_spec = 9.40`, `MSE = 2.91e10`), whereas contractive cones capped spectral norm (`<= 1.4142` CPTP, `<= 0.9999` Polar).
- **Limitations:** No single scalar geometry dominates all regimes—architecture designers must choose the cone by transition semantics or split channels across `DualFiber`. Sub-stochastic `delta_plus` suffers mass decay over deep rollouts (`L >= 10`) compared to mass-preserving `delta1`.
- **Dependencies:** Pure PyTorch (`torch.linalg.svd` for Polar retraction, column projection helpers).
- **Exact source implementation:**
  - `anra-hexcore`: `anra/core/hexcore_state.py` (`PolarVectorStateBlock`, `DualFiberStateBlock`, `ARCTStateBlock`, `StinespringCPTPStateBlock`)
  - `neon/hexcore-grand-discovery`: `research/neon_hexcore_program/core/geometries.py` (`ContractiveOperatorBank`, `project_col_simplex`, `project_col_delta_plus`, `project_col_l1_ball`, `polar_orthogonal_retract`, `verify_geometry_invariants`)
- **Integration & independent test protocol:** Drop `ContractiveOperatorBank(geometry=...)` into any recurrent transition head. Always assert `verify_geometry_invariants` after optimizer steps. Test via `pytest research/neon_hexcore_program/tests/test_parallel_scan_and_geometries.py`.

---

#### `K-2.2` — FP32-Safe $O(\log_2 T)$ Parallel Associative Affine Scan
- **Epistemic Status:** `[ENGINEERED-CAPABILITY]` *(Atlas ID: `N05`)*
- **What it does:** Replaces $O(T)$ sequential Python recurrent loops (which caused a **21× wall-clock slowdown** in Gen B at $T \approx 300$) with an exact $O(\log_2 T)$ parallel prefix scan over affine/multiplicative operator compositions $(A_t, b_t)$, including persistent reset gating.
- **How it works:** Exploits associativity of affine maps $(A_2, b_2) \circ (A_1, b_1) = (A_2 A_1, A_2 b_1 + b_2)$ via Blelloch/Hillis-Steele doubling in vectorized PyTorch tensors, explicitly running inside `torch.amp.autocast(device_type, enabled=False)` in FP32 to prevent FP16 matrix-product underflow/overflow.
- **Mathematical foundations:** Exact semigroup associativity on $\text{Aff}(\mathbb{R}^d)$; numerical error bounded by $O(\log_2 T \cdot \epsilon_{\text{fp32}})$.
- **Experimental evidence:**
  - **Gen C (`NB1_FULL.json` GPU & CPU tests):** Exact parity against sequential recurrence: **forward max diff = `2.38e-7`**, **backward gradient max diff = `4.77e-7`**, passes Palantiri FP16 AST and CPU Half-emulation shields.
- **Limitations:** Intermediate activation memory scales as $O(B \cdot H \cdot T \cdot d_h^2)$ vs $O(B \cdot H \cdot T \cdot d_h)$ for sequential loops; optimal for per-head state dimension $d_h \le 16$.
- **Dependencies:** Pure PyTorch (`>= 2.0`).
- **Exact source implementation:**
  - `neon/hexcore-grand-discovery`: `research/neon_hexcore_program/core/parallel_scan.py` (`associative_affine_scan`, `multiplicative_reset_scan`, `sequential_affine_scan`)
- **Integration & independent test protocol:** Drop directly into any linear RNN, SSM, or Hexcore state block. Verify forward/backward parity via `pytest research/neon_hexcore_program/tests/test_parallel_scan_and_geometries.py -k scan`.

---

#### `K-2.3` — Contextual Dual-Cone Compiler-Executor (`CDCE`) & `CDCEByteAdapter`
- **Epistemic Status:** `[PROMISING-NEURAL]` *(Atlas ID: `N01`)*
- **What it does:** Solves `CE-29` (**Static-Bank In-Context Impossibility**—a fixed bank of $K=8$ global operator matrices cannot represent episode-specific rules drawn from $|S_{16}| \approx 2\times 10^{13}$ worlds) by dynamically compiling per-episode transition operators from context tokens into parallel $\Delta_1 \oplus \text{Polar }\ell_2$ fibers executed via `associative_affine_scan`.
- **How it works:** Uses a `CosineNormalizedRuleExtractor` (L2-normalized Q/K cross-attention over prefix rule definitions) to synthesize step-wise discrete $\Delta_1$ transition matrices and continuous Polar $\ell_2$ operators on the fly, combines them with persistent reset gating (`reset_bias = -4.0`), and exposes a `CDCEByteAdapter` that injects FP32 likelihood-ratio deltas directly into `log_p_unified` for Elendril grafting.
- **Mathematical foundations:** `CE-29` lower bound ($|S_4|=24 > K=8$); Theorem 13 Dual-Cone decomposition; FP32 associative parallel scan (`N05`).
- **Experimental evidence:**
  - **Gen C `NB1` (Point-7 Fixed-Monoid, 10 seeds, 800 steps):** Under `varied` distractors, `NeonCDCEModel` reaches **`100.00%` L2** and **`32.11%` unseen L10** (range `28.91%–34.38%`, beating `fixed` `27.50%`).
  - **Gen C `NB2` (`S3`, 3 seeds, 800 steps):** `NeonCDCEModel` beat `baseline_rope` across every optimizer (`21.18%` vs `18.75%` AdamW; **`23.61%`** vs `21.88%` Muon V2), and $2^3$ component factorial peaked at **`25.35%`** for `dot rule addressing + Polar fiber + NonDilutedRouter` (`use_polar_fiber`: `+0.35 pp`, `non_diluted_router`: `+0.18 pp`, `use_cosine`: `-0.87 pp`).
  - **Gen C `NB3` (`S3/S9/S20` Confirm `L=4,8,16`):** `neon_cdce` scored `22.22%` (`S3`, `1.85%` 4-view joint), `19.79%` (`S9`), `18.75%` (`S20`)—**confounded by `NonDilutedCognitiveRouter` $\alpha \to 0$ collapse** (`alpha_mean = 0.0040–0.0123`, `lang_only = 22.22%` vs `state_only = 15.97%`).
  - **Gen C `NB4` (`S20` Graft onto `PointerRoPE`, 3 seeds, 1,500 steps):** Unlike Gen B's dead gates (`0/6,144`), `graft_cdce` was genuinely causally active (`disable_donor` flipped **`54.7%–60.9%`** of top-1 predictions; discrete $\Delta_1$ fiber alone flipped **`64.8%–71.9%`**), **yet** under final-token CE on an unconverged `PointerRoPE` parent (`21.09%` confirm), `graft_cdce` scored `27.60%` dev / `19.01%` confirm (`-2.08 pp` vs `parent`, Holm `p = 0.2869`, `0%` 4-view joint).
- **Limitations:** Still fails zero-shot `L=1..3 -> L=16` extrapolation when trained solely on single final-token CE without intermediate-state supervision or router anti-collapse warm-start.
- **Dependencies:** `parallel_scan.py`, `geometries.py`, FP32 autocast guard.
- **Exact source implementation:**
  - `neon/hexcore-grand-discovery`: `research/neon_hexcore_program/core/contextual_compiler.py` (`CosineNormalizedRuleExtractor`, `ContextualDualConeExecutor`, `CDCEByteAdapter`), `architectures/models.py` (`NeonCDCEModel`, `ElendrilHexcoreGraftWrapper`)
- **Integration & independent test protocol:** Integrate via `ElendrilHexcoreGraftWrapper` on a **competent** parent (`>= 80%` base accuracy, e.g., Elendril `X7`), or inside `NeonCDCEModel` with **step-by-step `intermediate_states[0..L]` supervision** and `alpha = 1` warm-start. Always run `run_frozen_causal_suite` (repaired `_set_switch`) to verify active donor causation against a norm-matched sham.

---

#### `K-2.5` — Identifiability-Matched Adaptive-Fiber Contextual Compiler (`AdaptiveFiberCDCE` / `N08-v4`) — **Gen C-V3/V4 Breakthrough (`Q-P0.2`)**
- **Epistemic Status:** `[EMPIRICAL-SPECIALIZED]` *(Primary; Supporting: `[PROVEN-MATH]` Thm 29 & 33, `[ENGINEERED-CAPABILITY]` Donor `D15`; Readiness: `PROTOTYPE_VERIFIED_NEEDS_GPU_REPLICATION`)*
- **What it does:** Breaks the final-token CE multi-hop identifiability wall (`CE-32`) with minimal supervision via coprime intermediate steps ($\gcd(t, m) = 1$) and generalizes beyond fixed $\Delta_1$ simplex geometry via a 3-fiber contractive compiler (`delta1`, `polar_l2`, `signed_l1`).
- **How it works:** Maintains three certified contractive operator fibers (`Delta_1` column-simplex, `Polar L2` Cayley orthogonal, `Signed-L1` spectral norm $\le 1$) blended by a learned fiber gate in FP32, trained with `trajectory_supervised_loss(op_ids, s0, targets, step_mask)` supporting full, sparse coprime, and active VOI masks.
- **Mathematical foundations:**
  - **Theorem 29 & `CE-32` (`proof_gen_c_v3_theorems.py`):** Terminal-only `L=3/6` CE admits zero-loss periodic shortcuts (`I^6 = P^6`).
  - **Theorem 33 & `CE-36` (`proof_gen_c_v4_theorems.py`):** Over $\mathbb{Z}_m$ ($m=6$) at $L=6$, querying step $t$ leaves exact ambiguity $\gcd(t, m)$ (`t=2 -> 2`, `t=3 -> 3`, `t=1 or 5 -> 1`), proving **identifiability structure—not raw label count—determines generalization**, with $6\times$ label savings over full trajectories.
- **Experimental evidence (`exp_v4_2_n08_identifiability_and_baselines.json`, 5 seeds `[7, 19, 41, 73, 101]`):**
  - **Matched Information Budget (`2.0 tgt/ex`) on `Periodic_CE32_L6`:** `final_only` (`1.0 tgt/ex`) = `17.7%` L32; **`non_coprime_step2` (`2.0 tgt/ex`) = `34.7%` L32**; **`sparse_coprime_step1` (`2.0 tgt/ex`) = `97.8%` L32** (`active_voi_ident = 96.8%`, `full_traj` at `6.0 tgt/ex` = `96.0%`). On `HardMultiHop_L3_4`: `sparse_coprime_step1` (`2.0 tgt/ex`) = **`94.7%` L32** vs `non_coprime_step2` (`2.0 tgt/ex`) = `35.8%`.
  - **Unstructured Input Progression:** `explicit_matrix` (`97.8%` L32), `unordered_rule_records` (`100.0%`), `randomized_symbolic_desc` (`100.0%`), `partial_noisy_15pct` (`90.5%`).
  - **Strong Baselines & Adaptive-Fiber Geometry (`L=16` MSE):**
    - `DiscreteMerge`: `DirectTbl=0`, `TanhGRU=0.1427`, `FixedD1=0.0009`, **`AdaptiveFiber=0.0005`** (5/5 selects `delta1`).
    - `SignedParity`: `DirectTbl=0.375`, `TanhGRU=0.1416`, `FixedD1=0.1898`, **`AdaptiveFiber=0.0066`** (auto-selects `signed_l1`).
    - `OrthogonalSO2`: `DirectTbl=0.6145`, `TanhGRU=0.1124`, `FixedD1=0.3735`, **`AdaptiveFiber=0.000000`** (5/5 selects `polar_l2`).
- **Limitations:** PyTorch `AdaptiveFiberCDCE` is statically & parity-verified locally; raw text-rendered GPU neural HEX-V3 validation awaits owner execution of Kaggle Campaign A (`GEN_C_V4_CAMPAIGN_A_QUALIFY_N07_N08_T4X2.ipynb`).
- **Dependencies:** `AdaptiveFiberCDCE` in `anra/core/hexcore_state.py`, `HEX-V3` `intermediate_states[0..L]`.
- **Exact source implementation:**
  - `anra-hexcore`: `anra/core/hexcore_state.py` (`AdaptiveFiberCDCE`), `research/gen_c_v4/proof_gen_c_v4_theorems.py`, `exp_v4_2_n08_identifiability_and_baselines.mjs`
- **Integration & independent test protocol:** Instantiate `AdaptiveFiberCDCE` and train with coprime `step_mask` (`t=1` + terminal); verify via `python3 -m unittest tests/test_gen_c_v4_pure.py` and `pytest tests/test_gen_c_v4_pytorch_runtime.py`.

---

#### `K-2.4` — Endomorphic Closure, Perron-Gauge Canonicalization (`PGC`) & Dual-Conservation
- **Epistemic Status:** `[EMPIRICAL-SPECIALIZED]` (structural regularizer) / `[FAILED-HYPOTHESIS]` (as standalone neural solver) *(Atlas IDs: `M03–M05`)*
- **What it does:** Enforces multiplicative semigroup closure ($M_a M_b \approx M_{ab}$), column-mass conservation, and post-hoc Perron-Frobenius / oblique Householder gauge canonicalization on learned finite-state transition matrices.
- **How it works:** Adds an algebraic composition residual penalty `endomorphic_closure_loss` and canonicalizes nonnegative irreducible monoids via dominant Perron eigenvectors (`perron_gauge_canonicalize`).
- **Mathematical foundations:** Theorem 5 (Artin-Wedderburn oblique reflections), **Theorem 9 (Refutation on Non-Normal Monoids)**—neural training on irreversible/aperiodic monoids (`aperiodic_n8`) lands in strictly positive-Hessian quasi-involution traps ($\lambda_{\min} \ge 0.235$, $\dim \mathcal{C} = 1$) that no post-hoc $GL(n)$ gauge transform can repair; `CE-7`/`CE-8` show fragility on $C_4$ symmetries and $\sigma \ge 0.05$ noise.
- **Experimental evidence:**
  - **Gen A (Cycles 2, 4):** Exact on clean positive irreducible linear monoids; Cycle 4 `exp5` basis-free closure succeeded on only **2/5 seeds** (corrected in Cycle 5 audit).
  - **Gen C:** Retained solely as an auxiliary structural regularizer (`Delta1` mass conservation is exact); standalone `PGC` retired from general neural backbones.
- **Limitations:** Strictly niche for clean finite linear Markov monoids; do not deploy across general transformers (`COMPATIBILITY_MAP.json`: `defer`).
- **Dependencies:** Pure PyTorch / NumPy.
- **Exact source implementation:**
  - `neon/hexcore-grand-discovery`: `research/neon_hexcore_program/core/learning_algorithms.py` (`endomorphic_closure_loss`, `perron_gauge_canonicalize`)
  - `anra-hexcore`: `research/xfactor_discovery_004/exp2_q2_wedderburn_exact.py`, `exp2b_quasi_involution_traps.mjs`
- **Integration & independent test protocol:** Apply only after verifying exact positive irreducible monoid prerequisites; otherwise prefer `Delta1` structural constraints directly.

---

#### `K-2.6` — Projective Delta-Tombstone Associative Scan (`PDTAM`) & Recency-Sink Softmax Memory (`Thm 48`, `CE-51`, Donor `D18`) — **Gen C-V7 `Q-P1.2` Breakthrough**
- **Epistemic Status:** `[PROVEN-MATH]` *(Primary; Supporting: `[EMPIRICAL-SPECIALIZED]` 5-seed bridge `exp_v7_1`, `[ENGINEERED-CAPABILITY]` Donor `D18`; Readiness: `PROTOTYPE_VERIFIED_NEEDS_GPU_REPLICATION`)*
- **What it does:** Solves Hitchhiker `Y8B`'s exact `0/384` `erase_relevant` and `221/384` (`~50%`) `conflict_last_write` memory walls AND adds **multi-hop erasure propagation** (`A->B, B->C, ERASE B => query A returns ABSENT`) in BOTH fixed-size $O(d^2)$ associative recurrent state (`PDTAM`) and KV-bank softmax attention (`RecencySinkSoftmaxMemory`).
- **How it works:** (1) `ProjectiveDeltaTombstoneMemory` updates $M_t = M_{t-1}(I - \beta_t \hat{k}_t \hat{k}_t^\top) + \beta_t(1-\tau_t) v_t \hat{k}_t^\top$ with a 1-row presence vector $c_t = c_{t-1}(I - \beta_t \hat{k}_t \hat{k}_t^\top) + \beta_t(1-\tau_t)\hat{k}_t^\top$, where $A_t = I - \beta_t \hat{k}_t \hat{k}_t^\top$ is an orthogonal projection ($\|A_t\|_2 \le 1$, exact $O(\log_2 T)$ parallel scan via `D02`); (2) `RecencySinkSoftmaxMemory` adds monotone recency bias $\gamma \cdot \text{pos}/T$ plus an explicit null/absent sink logit $s_\bot$.
- **Mathematical foundations:** Exact $\mathbb{Q}$ proof (`proof_gen_c_v7_theorems.py`, **Theorem 48 & `CE-51`**): proves `CE-51a` (position-free closed-world softmax locks `conflict_last_write` to `tie_gap = 0` and `null_mass = 0`), `CE-51b` (additive linear attention leaves exact ghost `diff^2 = 2` after erase), exact $O(\log_2 T)$ parallel-vs-sequential equality, idempotent contraction ($A_t^2 = A_t$), multi-hop erasure halting, and exact non-orthogonal coherence perturbation $\epsilon^4 \|v_1\|_2^2$.
- **Experimental evidence (`exp_v7_1_nonmonotonic_memory_pdtam.json`, 5 seeds $\times S \in \{4, 8, 16, 32\}$):** `y8b_content_softmax` reproduces Y8B (`conflict=0.4859`, `erase_rel=0.0000`, `multihop=0.0000`, `overall=0.5810`); `additive_linear_attn` hits `0.5893`; **`recency_sink_softmax` (`D18b`) = `1.0000` across all 6 ops**; **`pdtam_ortho` (`D18`) = `1.0000` (`0.0` parallel-vs-seq diff)**; **`pdtam_dense_learned` (`d=48, V=32, max_coh=0.2589`) = `0.9969` overall (`1.0000` conflict, erase_relevant, multihop_erasure)**.
- **Limitations:** Non-orthogonal dense keys incur $O(\epsilon^4)$ coherence crosstalk without multi-pass refinement or Grassmannian key repulsion; GPU integration into Hitchhiker `AvendiY6`/`Y8B` remains pending.
- **Dependencies:** Pure Python (`hexcore_v7_mechanisms.py`), pairs directly with `associative_affine_scan` (`D02`).
- **Exact source implementation:** `research/gen_c_v7_breakthroughs/hexcore_v7_mechanisms.py`, `proof_gen_c_v7_theorems.py`, `exp_v7_1_nonmonotonic_memory_pdtam.mjs`, `gauntlet_hexcore_v7_pack.py` (`HX11`).
- **Integration & independent test protocol:** Run `python3 -m unittest tests/test_gen_c_v7_pure.py` and `python3 research/gen_c_v7_breakthroughs/gauntlet_hexcore_v7_pack.py`.

---

#### `K-2.7` — Unsupervised Coprime-Depth Operator Discovery & Convex Bézout-Transpose Factorization (`CD-N08`, `Thm 49 / 49b`, `CE-52`) — **Gen C-V7 `Q-P2.1` Breakthrough**
- **Epistemic Status:** `[PROVEN-MATH]` *(Primary; Supporting: `[EMPIRICAL-SPECIALIZED]` 5-seed bridge `exp_v7_2`; Readiness: `READY_SPECIALIZED`)*
- **What it does:** Removes `N08-v5`'s dependence on training-time intermediate state labels for invertible/group dynamics by recovering the exact single-step transition operator $T$ from **terminal-only** outputs at coprime depths ($\gcd(L_1, L_2) = 1$, e.g. `L=2, 3`), while proving the exact algebraic impossibility boundary (`CE-52`) on non-invertible absorbing semigroups.
- **How it works:** Fits two **convex** terminal-only transition maps $\hat{P}_2 \approx T^2$ and $\hat{P}_3 \approx T^3$ (zero intermediate labels, zero BPTT saddles) and recovers the single-step operator in closed form via **Bézout-Transpose Factorization** $\hat{T} = \operatorname{norm\_cols}(\hat{P}_3 \hat{P}_2^\top) = T^3 T^{-2} = T$ (`bezout_transpose_factorize`); runs `detect_semigroup_absorption_risk()` to flag non-invertible absorbing semigroups requiring `L=1` or a latent step probe.
- **Mathematical foundations:** Exhaustive $S_4$ & exact $\mathbb{Q}$ proof (`proof_gen_c_v7_theorems.py`, **Theorem 49 / 49b & `CE-52`**): `0/24` collisions across all $S_4$ and `6/6` classes in $\mathbb{Z}_6$ under coprime `(2, 3)` (vs `12` collisions in $S_4$ and `2/6` classes in $\mathbb{Z}_6$ under non-coprime `(3, 6)`), exact matrix identity $M^3 (M^2)^\top = M$ for all $M \in S_4$, plus exact 3-state `CE-52` witness ($T_1 \neq T_2$ yet $T_1^L = T_2^L$ for every $L \ge 2$, differing only at $L=1$ with $\|T_1 - T_2\|_F^2 = 2$).
- **Experimental evidence (`exp_v7_2_unsupervised_coprime_depth.json`, 5 seeds, $\mathbb{Z}_6$ zero intermediate labels):** `noncoprime_terminal_L3_L6` collapses (`L16=0.2467`, `L32=0.2267`); `unshared_coprime_L2_L3` memorizes `L2,3=1.000` (`L16,32=0.2000`); `shared_coprime_L2_L3_raw` BPTT hits `L16=0.7800`; `shared_coprime_L2_L3_birkhoff_cd_n08` lifts to `L16=0.8933, L32=0.8933`; **`bezout_transpose_cd_n08` achieves `1.0000` across `L=1, 2, 3, 5, 16, 32` with ZERO intermediate labels!** On `CE-52` absorbing semigroup: `L={2,3,5}` caps at `L1=0.6667` vs `1.0000` with `L=1`.
- **Limitations:** Theorem 49b requires orthogonal/invertible group dynamics; non-invertible many-to-one semigroups remain strictly bounded by `CE-52`; extending closed-form Bézout factorization to continuous latent Transformer hidden states remains open `[UNRESOLVED]`.
- **Dependencies:** Pure Python (`hexcore_v7_mechanisms.py`).
- **Exact source implementation:** `research/gen_c_v7_breakthroughs/hexcore_v7_mechanisms.py`, `proof_gen_c_v7_theorems.py`, `exp_v7_2_unsupervised_coprime_depth.mjs`, `gauntlet_hexcore_v7_pack.py` (`HX12`).
- **Integration & independent test protocol:** Run `python3 -m unittest tests/test_gen_c_v7_pure.py` and `python3 research/gen_c_v7_breakthroughs/gauntlet_hexcore_v7_pack.py`.

---

#### `K-2.8` — Group-Catalyzed Semigroup Recovery & Purely-Singular Boundary (`Thm 55`, `CE-58`, Donor `D22a`) — **Gen C-V9 `Q-P2.1` Semigroup Breakthrough**
- **Epistemic Status:** `[PROVEN-MATH]` *(Primary; Supporting: `[EMPIRICAL-SPECIALIZED]` 5-seed bridge `exp_v9_1`; Readiness: `READY_SPECIALIZED`)*
- **What it does:** Solves `CE-52` non-invertible absorbing/merge transformation semigroups from pure $L \ge 2$ composite trajectories with **ZERO `L=1` examples and ZERO intermediate step labels** whenever an invertible catalyst $G$ is observed at coprime depths $\gcd(a, b) = 1$, while proving the sharp algebraic impossibility boundary (`CE-58`) when every generator in the alphabet is singular.
- **How it works:** Recovers $\hat{G} = (G^a)^u (G^b)^v$ via Bézout integers $ua + vb = 1$ (projecting noisy powers onto the permutation polytope when $\sigma > 0$), then left-cancels $\hat{T} = \hat{G}^{-k} (G^k T)$ (`group_catalyzed_semigroup_recover`), recovering non-invertible absorbing operators uniquely without touching `L=1`. Runs `detect_purely_singular_barrier()` to flag purely singular alphabets (`CE-58`) where no invertible catalyst exists.
- **Mathematical foundations:** Exact $\mathbb{Q}$ proof (`proof_gen_c_v9_theorems.py`, **Theorem 55 & `CE-58`**): verifies `CE-52` collision on `L=2..8` ($T_1 \ne T_2$, $T_1^L = T_2^L$), exact recovery of both $T_1$ and $T_2$ from $(G^2, G^3, G T)$ and $L=3$ words, and exact `CE-58` purely-singular witness where $\{A_1, B\}$ and $\{A_2, B\}$ collide identically across **100% of all `L=2, 3, 4` words**.
- **Experimental evidence (`exp_v9_1_results.json`, 5 seeds `[41, 73, 109, 151, 197]`, $d \in \{4, 6\}$, coprime pairs `(2,3), (3,4), (3,5)`):** `CE-52` monogenic identifiability = `0.0%`; `CE-58` word collision = `100.0%` & barrier detection = `100.0%`; no-catalyst GD on $L \in \{2,3,4\}$ hits `100.0%` self-rollout `L=16` (fiber mirage) yet only `10.0% ± 9.4%` exact `L=1` recovery (`1.583` Frobenius error) and collapses to **`42.5%`** on held-out cross-operator composition $(H T)^4$; **`group_catalyzed_d22a` achieves `100.0% ± 0.0%` exact `L=1` and `100.0%` $(H T)^4$ cross-composition across $\sigma \in \{0.00, 0.05, 0.15\}$**!
- **Limitations:** Requires at least one invertible catalyst $G$ observed at coprime depths alongside $G^k T$; purely singular alphabets (`CE-58`) remain algebraically unidentifiable from $L \ge 2$ words alone; extension to continuous latent Transformer states remains open.
- **Dependencies:** Pure Python (`hexcore_dtsg_and_semigroup.py`).
- **Exact source implementation:** `research/gen_c_v9_nonmarkovian_semigroup/hexcore_dtsg_and_semigroup.py` (`group_catalyzed_semigroup_recover`, `detect_purely_singular_barrier`), `proof_gen_c_v9_theorems.py`, `exp_v9_1_group_catalyzed_semigroup_recovery.mjs`, `gauntlet_hexcore_v9_pack.py` (`HX17`).
- **Integration & independent test protocol:** Run `python3 -m unittest tests/test_gen_c_v9_pure.py` and `python3 research/gen_c_v9_nonmarkovian_semigroup/gauntlet_hexcore_v9_pack.py`.

---

#### `K-2.9` — Non-Markovian Pointer-Tombstone Stack-Graph Compilation & Gauntlet 2.1 Relevant-Edit Responsiveness (`DTSG-Core`, `Thm 56`, `CE-59A/B`, `CE-60`, Donor `D22`) — **Gen C-V9 `Q-P2.3` Breakthrough**
- **Epistemic Status:** `[PROVEN-MATH]` *(Primary; Supporting: `[EMPIRICAL-SPECIALIZED]` 5-seed bridge `exp_v9_2`, `[ENGINEERED-CAPABILITY]` opt-in PyTorch block; Readiness: `PROTOTYPE_VERIFIED_NEEDS_GPU_REPLICATION`)*
- **What it does:** Solves unbounded LIFO stacks (eliminating `CE-59A` $2^h$ Hankel rank walls and `CE-59B` Pop-Ghost attention interference), order-invariant shuffled multi-hop pointer graphs, key overwrite/deletion, and Elendril Gauntlet 2.1's `75%` view / `0%` relevant-edit stale-evidence mirage (`CE-60`, `Elendril 19a3e69`).
- **How it works:** Replaces horizon-drifting linear recency bias ($\beta = \Omega(T)$) with **vectorized, horizon-independent differentiable associative tombstone masking**: every earlier slot $i$ is associatively superseded by any later matching slot $j > i$ (overwrite or explicit tombstone) via $\log \text{alive}_i = \sum_{j > i} \log \sigma(\beta_{\text{mask}}(\tau_{\text{mask}} - \langle k_i, k_j \rangle)) + \log(1 - \text{tombstone}_i + \epsilon)$, competing against an explicit null sink $\beta \tau_{\text{null}}$ under the exact **Tombstone Margin Inequality** $\beta_{\text{mask}}(1 - \tau_{\text{mask}}) > \beta(1 - \tau_{\text{null}}) + \ln(1/\varepsilon)$. Paired with pointer-indexed quasi-orthogonal stack slots (`sp` register) and implemented as pure-Python `DifferentiableTombstoneStackGraphCore` (`D22`) plus opt-in PyTorch `DifferentiableTombstoneStackGraphBlock` in `anra/core/hexcore_state.py`.
- **Mathematical foundations:** Exact $\mathbb{Q}$ proof (`proof_gen_c_v9_theorems.py`, **Theorem 56 & `CE-59A/B`, `CE-60`**): exact Hankel rank `8 = 2^3` for depth-3 binary LIFO stacks (`CE-59A`), exact Pop-Ghost sign inversion $w_{\text{ghost}} > 0.5$ (`0.832` at $\beta=2, \gamma=0.8$, `CE-59B`), exact pointer-tombstone stack recovery, exact `CE-60` stale-evidence mirage (`3/4` view acc, `1/2` problem acc, `0` relevant-edit acc), and exact Tombstone Margin Inequality (`3.9e-5` deleted-key live mass vs `0.9996` live stack mass in `HX18`).
- **Experimental evidence (`exp_v9_2_results.json`, 5 seeds, 3 suites):**
  - *Suite A (Unbounded LIFO Stack, depths 4..32):* `fixed_dim_linear_state` (`d=8`, `CE-59A`) drops to **`0.0%`** at $h \in \{16, 32\}$; `recency_softmax_no_tombstone` (`CE-59B`) collapses to `13.3%–17.3%`; **`DTSG-Core` (both soft $\beta=12$ and exact) hits `100.0%` across all depths `4, 8, 16, 32`**!
  - *Suite B (Shuffled 2/4/8-Hop Graphs + Overwrites & Deletions):* `fixed_dim_linear_state` = `0.0%`; `recency_softmax_no_tombstone` = `100%` hops / **`0.0%`** deletion; **`DTSG-Core` (soft & exact) = `100.0%` on all hops AND `100.0%` deletion**!
  - *Suite C (Gauntlet 2.1 4-View Panel, 64 quartets = 256 views):* `stale_evidence_mirage` (`CE-60`) reproduces exact **`75.0%`** view acc / **`0.0%`** paired / **`0.0%`** rel-edit; `recency_softmax_no_tombstone` = `68.8%` view / `50.0%` rel-edit; **`DTSG-Core` (soft & exact) = `100.0%` across all 6 metrics including `100.0%` rel-edit responsiveness**!
- **Limitations:** **Not yet GPU-validated on full S20/S50 text-encoded LLM backbones**; requires end-to-end training of learned key/query projections from raw natural-language Gauntlet 2.1 prompts before claiming full-LLM readiness.
- **Dependencies:** Pure Python (`hexcore_dtsg_and_semigroup.py`) + opt-in PyTorch (`anra/core/hexcore_state.py::DifferentiableTombstoneStackGraphBlock`, `use_hexcore=False` default preserved).
- **Exact source implementation:** `research/gen_c_v9_nonmarkovian_semigroup/hexcore_dtsg_and_semigroup.py`, `anra/core/hexcore_state.py` (`DifferentiableTombstoneStackGraphBlock`), `proof_gen_c_v9_theorems.py`, `exp_v9_2_non_markovian_stack_graph_dtsg.mjs`, `gauntlet_hexcore_v9_pack.py` (`HX18`).
- **Integration & independent test protocol:** Run `python3 -m unittest tests/test_gen_c_v9_pure.py` and `python3 research/gen_c_v9_nonmarkovian_semigroup/gauntlet_hexcore_v9_pack.py`.

---

#### `K-2.10` — Native In-Block `HexBlock-v8` Hybrid, `LatentRecurrentCore` Depth Extrapolation & Chunkwise WY `FastDeltaKVMemory` (`Thm V10-1`, Donor `D24`) — **Gen C-V10 §1 Architecture Upgrade**
- **Epistemic Status:** `[PROVEN-MATH]` *(Primary; Supporting: `[EMPIRICAL-SPECIALIZED]`, `[ENGINEERED-CAPABILITY]`; Readiness: `PROTOTYPE_VERIFIED_NEEDS_GPU_REPLICATION`)*
- **What it does:** Eliminates X9A Defects #1 and #2 (bolt-on layer-0 side branches and post-`log_softmax` RMS amplification) by fusing a high-rank contractive state scan (`d_state >= D//2`, $\|A_t\|_2 \le 1$) and chunkwise WY delta-rule fast-weight memory natively inside every Transformer block BEFORE the FFN, alongside a weight-tied `LatentRecurrentCore` with PonderNet halting and zero-drift `MultiLayerSFPE`.
- **How it works:** `HexBlockV8` runs GQA + contractive parallel Blelloch state scan fused via a zero-init learnable residual gate directly into the normalized residual stream before SwiGLU FFN; `FastDeltaKVMemory` computes the exact Householder/WY triangular chunkwise solve $T_c = (I + \operatorname{strict\_lower}(\operatorname{diag}(\beta) K K^\top))^{-1}\operatorname{diag}(\beta)$ with explicit tombstone erasure ($\beta \to 1, v \to 0$); `MultiLayerSFPE` expands multiple layers simultaneously with zero logit drift and full `AdamW`/`Muon` state migration.
- **Mathematical foundations:** **Theorem V10-1** proves exact algebraic equivalence between sequential rank-1 projective delta-rule updates and chunkwise parallel WY triangular solves (`5.55e-16` parity) with exact zero tombstone erasure residual (`0.00e+00`) and contractive spectral stability (`||A_t||_2 <= 1.0`, Blelloch vs sequential parity `4.44e-16`).
- **Experimental evidence (`gen_c_v10_verification_results.json`, Gates `G1–G4`):** `G1` (`HexBlockV8`): §0 bans enforced, Blelloch parity **`4.44e-16`**, `max||A||=0.9275 <= 1.0`, zero-init gate drift **`0.0`**; `G2` (`LatentRecurrentCore`, trained `k <= 4`, tested `k in {6,8,10,12}`, `N=120`): fixed `k=4` **`25.0%`** → latent recurrent extrapolation **`100.0%` (`+75.0 pp`)**; `G3` (`FastDeltaKVMemory` vs `RecencySink`, `N=192`): **`100.0%` vs `84.9%` (`+15.1 pp >= +10 pp`)**, analytic GPU step-time ratio **`1.18x <= 1.5x`**; `G4` (`MultiLayerSFPE`, 3 layers `12 -> 20`): exact **`0.0`** logit drift & optimizer migration verified.
- **Limitations:** PyTorch `nn.Module` classes are syntax-checked and CPU-reference verified; live T4 FP16 CUDA wall-clock and VRAM profiling await GPU execution.
- **Dependencies:** Pure Python stdlib reference + optional PyTorch (`HAS_TORCH` guarded in `hexblock_v8.py`).
- **Exact source implementation:** `research/gen_c_v10_nextgen/hexblock_v8.py`, `research/gen_c_v10_nextgen/verify_gen_c_v10_all_gates.py`, `research/gen_c_v10_nextgen/HEXCORE_GEN_C_V10_REPORT.md`.
- **Integration & independent test protocol:** Run `PYTHONPATH=research/gen_c_v10_nextgen python3 research/gen_c_v10_nextgen/verify_gen_c_v10_all_gates.py`.

---

### Domain 3: Dual-Stream Cognitive Architecture, Mandatory Transport & Routing

#### `K-3.1` — Residual Bypass Starvation Law & Mandatory State Transport (`MST` / `AR-CT`)
- **Epistemic Status:** `[PROVEN-MATH]` · `[EMPIRICAL-SPECIALIZED]` *(Atlas IDs: `M11`, `M13`, `M24`)*
- **What it does:** Diagnoses why bolting a recurrent Hexcore block onto a Transformer as an additive residual (`x + scale * state(x)`) fails completely, and constructs stream-separated Mandatory State Transport (`ARCTStateBlock`) with isolated $S_{\text{lang}} \oplus S_{\text{state}}$ channels and separate readout heads.
- **How it works:** Eliminates additive attention bypass into the compositional readout; isolates language channels from state channels (`CE-21`); disables the softmax `skip` slot (`allow_skip_slot=False`, eliminating `CE-27`); uses a persistent negative reset bias (`-0.8` / `-4.0`); and wires runtime C4-01 causal kill-switches (`disable_attention`, `disable_hexcore`, `disable_state_transport`).
- **Mathematical foundations:**
  - **Theorem 6 (Subspace-Pipeline Escape) & Theorem 15 (`CE-10`):** In `y = f_bypass(x) + M^L x` with contractive init $\rho \in (0,1)$, state-core gradients decay as $\rho^{2(L-1)}$ (`1/262,144` at $L=10, \rho=0.5$).
  - **Theorem 21 (`CE-21`):** Shared LM/State projection heads leak language gradients (`1/262,145`) into compositional state coordinates.
  - **Theorem 27 (`CE-27`, `CE-28`):** Allowing a `skip` operator slot lets gradient descent route `100%` of operators to `skip` and hijack `reset_gate` (`0.45–0.88`).
- **Experimental evidence:**
  - **Gen A (`C4-01..04`, 5 seeds / 40-run $2\times 2\times 2$ factorial):**
    - On bypassed `residual_hexcore`, **disabling Attention actually RAISED** unseen `L=10` accuracy (`0.4000 -> 0.5325`), causally proving shortcut poisoning.
    - On `MST` (`mst_adaptive_router`), unseen `L=10` jumped to **`0.9150`** (`4/5` seeds = `1.0000`; seed 2 = `0.5750` preserved verbatim), with exact causal double dissociation (`disableAttention`: Retrieval `1.0000 -> 0.2406`, `compL10 = 0.8900`; `disableHexCore`: Retrieval `1.0000`, `compL10: 0.9150 -> 0.2525`).
    - In the 40-run `C4-04` factorial, **Architecture (`MST`) main effect was `+0.7262`** vs Curated Data (`+0.1362`) and Optimizer (`+0.0300`), hitting **`1.0000` (5/5 seeds)** with `MST + Curated`.
  - **Gen B (`mechanisms.md` & `native.md`):** On Gen B's un-repaired `QIOS` (`x_lang` concat + tied-embed `first_loss=331.7` + `0.58^t` reset decay), disabling state transport changed **`0/6,144` (`0.00%`)** top-token decisions, proving the state path was dead.
  - **Gen C (`NB3`):** Rebuilt stream-isolated `QIOSv2Model` beat `baseline_rope` at `S3` (**`25.46%` vs `18.29%`**, Holm `p = 0.0061`, `2.78%` vs `0.00%` 4-view joint), **but** router polarization collapsed $\alpha \to 0.0026$ (see `K-3.2`).
- **Limitations:** Removing the residual bypass is **necessary but not sufficient** for general Transformer LM+State transfer: without intermediate step supervision and router warm-start, attention still out-races the state core early in training.
- **Dependencies:** Stream-separated readouts (`S_lang` / `S_state`), mass-preserving `Delta1` or `DualFiber`, causal kill-switch audit.
- **Exact source implementation:**
  - `anra-hexcore`: `anra/core/hexcore_state.py` (`ARCTStateBlock`), `anra_brain.py` (`BlockV2.forward`, `CausalTransformerV2.forward` with `disable_attention`/`disable_hexcore`, default `V2_MODEL.use_hexcore = False` untouched)
  - `anra-hexcore`: `research/c4_priorities_and_retention/exp_c4_01_02_03_causal_mandatory_routing.mjs`, `exp_c4_04_05_factorial_and_spectral.mjs`
  - `neon/hexcore-grand-discovery`: `research/neon_hexcore_program/architectures/models.py` (`QIOSv2Model`)
- **Integration & independent test protocol:** Never wire a state block as an additive residual into a shared Transformer readout. Always verify causal reliance with `run_frozen_causal_suite` (disable state transport, disable attention, invert router) and assert non-zero KL and accuracy drop.

---

#### `K-3.2` — Autonomous Cognitive Routing (`AdaptiveCognitiveRouter` & `NonDilutedCognitiveRouter`)
- **Epistemic Status:** `[EMPIRICAL-SPECIALIZED]` (standalone `C4-03`) · `[UNRESOLVED]` (router $\alpha \to 0$ collapse in full GPU Transformer `NB3`) *(Atlas IDs: `M12`, `N06`)*
- **What it does:** Autonomously routes each prediction between associative attention (`lang_head`, $\alpha \to 0$) and compositional recurrent state transport (`state_head`, $\alpha \to 1$) with **zero task or route labels at inference**.
- **How it works:** `NonDilutedCognitiveRouter` (`N06`) fixes Gen B's feature-concatenation dilution (where `x_lang` drowned out `y_state` at 87.5%) by routing **at the logit level**: `logits = (1 - alpha) * lang_logits + alpha * state_logits`, with an optional polarization regularizer `lambda * alpha * (1 - alpha)`.
- **Mathematical foundations:** Logit-level convex mixture preserves clean causal double dissociation (`invert_router: alpha -> 1 - alpha`) without shared-projection interference (`CE-21`).
- **Experimental evidence:**
  - **Gen A (`C4-03`, 5 seeds):** Clean autonomous separation with zero labels: `alpha = 0.0056` on Retrieval (`1.0000` acc) vs `alpha = 0.9883` on Compositional `L=10` (`0.9150` acc, `4/5` seeds = `1.0000`). `invertRouter` crashed both tasks (`0.2719 / 0.2525`).
  - **Gen C (`NB3`, 14 rescored GPU checkpoints across `S3/S9/S20`):** **Critical Failure Discovered — Router Pathway Collapse ($\alpha \to 0$):** Because the GQA language trunk lowers cross-entropy faster than the recurrent scan in early steps, the symmetric `0.05 * alpha * (1 - alpha)` polarization penalty pushed **`frac(alpha < 0.05) = 1.000`** (`alpha_mean = 0.0021–0.0146`) across all 14 `qios_v2` and `neon_cdce` checkpoints! Full accuracy equaled `lang_only` (`25.46%`), `disable_state_transport` produced `0.000` flips, and `invert_router` flipped `45.8%–97.9%` (`KL 3.37–3.58`) by exposing the under-trained `state_head` (`7.6%–17.4%`).
- **Limitations:** Early symmetric polarization (`alpha * (1 - alpha)`) is **actively harmful** whenever one pathway converges slower than the other—it permanently locks out the slower compositional core.
- **Dependencies:** Separate `lang_head` and `state_head` modules; **mandatory anti-collapse training schedule** (warm-start `alpha = 1` or decoupled auxiliary loss on `state_head` before releasing the router gate).
- **Exact source implementation:**
  - `anra-hexcore`: `anra/core/hexcore_state.py` (`AdaptiveCognitiveRouter`)
  - `neon/hexcore-grand-discovery`: `research/neon_hexcore_program/core/contextual_compiler.py` (`NonDilutedCognitiveRouter`)
- **Integration & independent test protocol:** Before evaluating any routed hybrid, log `alpha_mean`, `frac(alpha < 0.05)`, `lang_only_acc`, and `state_only_acc` at every checkpoint. Never turn on polarization penalty until `state_only_acc` exceeds the competence threshold.

---

#### `K-3.5` — Logit-Normalized Decoupled Competence Router (`DecoupledCompetenceRouter` / `N07-v4`) — **Gen C-V3/V4 Breakthrough (`Q-P0.1`)**
- **Epistemic Status:** `[EMPIRICAL-SPECIALIZED]` *(Primary; Supporting: `[PROVEN-MATH]` Thm 28 & 32, `[ENGINEERED-CAPABILITY]` Donor `D13`; Readiness: `PROTOTYPE_VERIFIED_NEEDS_GPU_REPLICATION`)*
- **What it does:** Eliminates both `DEF-11` / `CE-31` Competitive Router Pathway Collapse ($\alpha \to 0.002$) AND Gen C-V4's newly discovered **`DEF-16` Logit-Scale Asymmetry Hijacking** ($\|z_{\text{lang}}\| \gg \|z_{\text{state}}\|$) without task labels or route labels, and exposes `propose_active_shortcut_query()` to escape `CE-35` at $\rho = 0\%$.
- **How it works:** Combines five mechanisms in `DecoupledCompetenceRouter`: (1) Soft-RMS centered scale-invariant logit normalization `_scale_logits(z, scale=4.0, floor=0.5)` on the router mixture (eliminating `DEF-16` pushback on 96% shared-correct shortcuts without amplifying uniform initialization noise); (2) stop-gradient router objective `(1 - alpha) * sg(z_lang) + alpha * sg(z_state)`; (3) competence-gated polarization; (4) self-calibrating **Confident-Error Residual-Augmented Supervision** on clean raw pathway logits (uses standard answer targets during training, zero route labels); and (5) `propose_active_shortcut_query()` combining symmetric JS divergence, language confidence, and epistemic state entropy.
- **Mathematical foundations:**
  - **Theorem 28 & `CE-31` (`proof_gen_c_v3_theorems.py`):** `198×` starvation ratio under legacy coupled polarization.
  - **Theorem 32 & `CE-35` (`proof_gen_c_v4_theorems.py`):** Exact $\mathbb{Q}$ general starvation threshold (`100×` signal amplification for any $\rho > 0$; premature polarization critical $\rho_c = 69/2000 = 3.45\%$ vs competence-gated $1/100 = 1.0\%$; exact observability barrier `CE-35` at $\rho = 0 \implies$ both coupled and passive N07 state signal $= 0$).
- **Experimental evidence (`exp_v4_1_n07_progression_and_ablations.json`, 5 seeds `[7, 19, 41, 73, 101]`):**
  - **Feature-Stripping Progression (Levels 1–4) & `DEF-16` Cure:**
    - `Level 1` (engineered): `legacy = 24.8%` | `N07-v3 (raw) = 100.0%` | **`N07-v4 (Soft-RMS) = 100.0%`** (`opAcc = 1.000`, `flip = 0.770`).
    - `Level 2` (noisy overlapping $\sigma=0.75$, no task bit): `legacy = 22.3%` | `N07-v3 (raw) = 22.4%` (`DEF-16` hijacked despite `opAcc=1.000`!) | **`N07-v4 (Soft-RMS) = 64.0%`** (`+41.6 pp`).
    - `Level 3` (learned raw token query encoder, ZERO task-ID bits): `legacy = 27.8%` | `N07-v3 (raw) = 28.6%` (`DEF-16` hijacked despite `opAcc=1.000`!) | **`N07-v4 (Soft-RMS) = 100.0%`** (5/5 seeds, `+71.4 pp`, `flip = 0.723`).
    - `Level 4` (5 mixed cognitive families at unseen `L=5`): `0.872–1.000` across all 5 families.
  - **8-Arm Component Ablation:** `stop_grad_only` FAILS (`24.8%`), proving stop-grad alone is insufficient; `conf_err_residual_only_nopolar` = `100.0%`; `warmup ∈ {0, 300, 600}` ALL `100.0%` (zero warmup fragility).
  - **CE-35 Sweep & Active Escape:** Passive `rho = 0% → 23.0%`, `1% → 56.5%`, `2%–25% → 100.0%`; **`rho = 0% + Active Shortcut Querying` → `85.3%`** (`+62.3 pp` escape!).
  - **Exact JS–Python Parity:** Both `v3_raw` and `v4_logit_norm` fixtures match independent pure-Python recomputation to `< 1e-10`.
- **Limitations:** Passive training requires $\rho \ge 1\%–2\%$ shortcut-breaking examples (`CE-35`), or an unlabeled pool for active querying; Transformer GPU Levels 5–6 validation awaits owner execution of Kaggle Campaign A.
- **Dependencies:** `DecoupledCompetenceRouter` in `anra/core/hexcore_state.py`, separate `z_lang` and `z_state` heads.
- **Exact source implementation:**
  - `anra-hexcore`: `anra/core/hexcore_state.py` (`DecoupledCompetenceRouter`), `research/gen_c_v4/exp_v4_1_n07_progression_and_ablations.mjs`
- **Integration & independent test protocol:** Drop `DecoupledCompetenceRouter` (`normalize_logits_for_routing=True`) in place of `NonDilutedCognitiveRouter`; verify via `python3 -m unittest tests/test_gen_c_v4_pure.py` and `pytest tests/test_gen_c_v4_pytorch_runtime.py`.

---

#### `K-3.6` — Unified Cognitive Synergy Principle (`N07 × N08 × N09` 8-Cell Matrix) — **Gen C-V4 Synthesis Result**
- **Epistemic Status:** `[EMPIRICAL-SPECIALIZED]` *(Primary; Supporting: `[PROVEN-MATH]`; Readiness: `PROTOTYPE_VERIFIED_NEEDS_GPU_REPLICATION`)*
- **What it does:** Demonstrates that routing (`N07`), identifiability-matched operator supervision (`N08`), and zero-replay continual expansion (`N09`) address **three strictly non-redundant barriers** that must be solved jointly for continual compositional intelligence.
- **How it works:** Evaluates all $2^3 = 8$ mechanism subsets on a unified 2-phase benchmark combining fast `L=6` periodic identity shortcuts (`DEF-11`/`DEF-16`), order-6 periodic hidden worlds (`CE-32`/`CE-36`), and sequential World A → World B full-rank shift with zero raw replay (`CE-30`).
- **Mathematical foundations:** Joint intersection of Theorems 28/32 (`N07`), Theorems 29/33 (`N08`), and Theorems 30/31 (`N09`).
- **Experimental evidence (`exp_v4_4_unified_synergy_matrix.json`, 5 seeds `[7, 19, 41, 73, 101]`):**
  - **`N07 + N08 + N09` (Unified):** `Ret = 1.0000`, `WorldA_L16_Ret = 1.0000`, `WorldB_L16 = 1.0000`, **`UnifiedHarmonic = 1.0000`** (5/5 seeds).
  - **`N07 + N08` (missing N09):** Solves `WorldB_L16 = 1.0000` but catastrophically forgets `WorldA_L16_Ret = 0.0000` (`UnifiedH = 0.0000`).
  - **All other 6 incomplete subsets (`None`, `N07`, `N08`, `N09`, `N07+N09`, `N08+N09`):** `UnifiedHarmonic = 0.0000` (`WorldA = 0.0000`, `WorldB = 0.0000`).
- **Limitations:** Synthetic dual-world 6-state prototype; neural Transformer S20 end-to-end synergy replication is queued in Kaggle Campaign C.
- **Dependencies:** `DecoupledCompetenceRouter`, `AdaptiveFiberCDCE`, `GSNPExpandableDSRLayer`.
- **Exact source implementation:**
  - `anra-hexcore`: `research/gen_c_v4/exp_v4_4_unified_synergy_matrix.mjs`, `exp_v4_4_unified_synergy_matrix.json`
- **Integration & independent test protocol:** Run `node research/gen_c_v4/exp_v4_4_unified_synergy_matrix.mjs` or `python3 -m unittest tests/test_gen_c_v4_pure.py`; run Kaggle Campaign C for GPU neural confirmation.

---

#### `K-3.3` — Token-Anchored Routing, Training Basin Geometry (`Point-7`) & Distractor Robustness
- **Epistemic Status:** `[EMPIRICAL-SPECIALIZED]` · `[PROMISING-NEURAL]` *(Atlas ID: `M22`)*
- **What it does:** Prevents unlabeled distractor tokens from conjugating/permuting the internal state basis (`CE-28`) and improves depth-10 extrapolation stability across random seeds by diversifying distractor context distributions.
- **How it works:** Anchors operator selection to clean token embeddings (`token_embed`) instead of drifted contextual hidden states, and trains with varied distractor schedules (`varied` vs `fixed` / `anchor`) to flatten poor local basins.
- **Mathematical foundations:** Theorem 27 & `CE-28` (fixed unlabeled distractors absorb hidden conjugation permutations $P \neq I$, yielding `diag [0.043, 0, 0, 0.79]` collapse).
- **Experimental evidence:**
  - **Gen B (`D` Point-7):** 4/5 seeds stayed at `30%–47.5%` while 1/5 hit `100%` (high basin variance).
  - **Gen C (`NB1_FULL.json`, 10 seeds `0..9`, 800 steps GPU):** `varied` distractors drove L2 accuracy from `72.97%` (`neon_cdce`) / `76.56%` (`qios_v2`) under `fixed` to **`100.00%` across all 10/10 seeds**, lifted unseen L10 mean from `24.69%–27.50%` to **`31.56%–32.11%`**, and raised the worst-seed floor (`min_l10`: `20.3%–21.1%` → `25.8%–28.9%`).
- **Limitations:** Still achieves only `~32%` L10 extrapolation under final-token CE alone; training distribution diversity repairs L2 convergence reliability but does not by itself induce full OOD length generalization.
- **Dependencies:** `build_fixed_monoid_batch` distractor curriculum.
- **Exact source implementation:**
  - `anra-hexcore`: `anra/core/hexcore_state.py` (`ARCTStateBlock` with `token_embed` anchor)
  - `neon/hexcore-grand-discovery`: `research/neon_hexcore_program/experiments/exp_nb1_mechanisms.py` (`run_point7_basin_probe`)
- **Integration & independent test protocol:** Always evaluate multi-seed compositional learners under `varied` distractors (`>= 5–10` seeds) and report `min` across seeds alongside mean.

---

#### `K-3.4` — Cross-Branch Hybrids (`PointerRoPE` Grafts & `HitchhikerHexcoreDecomposedModel` / `Y8`)
- **Epistemic Status:** `[PROMISING-NEURAL]` (`PointerRoPE` + `Elendril X6` graft) / `[UNRESOLVED]` (`NB3 HitchhikerHexcore` & `NB4` unconverged parent) *(Atlas IDs: `D04`, `D05`)*
- **What it does:** Combines Elendril's prefix pointer-copy Transformer (`PointerRoPE`, `+30 pp` on `X2`) or Hitchhiker's cosine-addressed graph executor (`Y8`, fixing ~20M dot-product key-magnitude collapse) with Hexcore state cores.
- **How it works:** `ElendrilHexcoreGraftWrapper` grafts `CDCEByteAdapter` into FP32 `log_p_unified`; `HitchhikerHexcoreDecomposedModel` pairs a BiGRU/encoder reader with cosine-vs-dot edge addressing (`use_cosine`) and a `CDCE` executor.
- **Mathematical foundations:** Prefix pointer-copy likelihood mixture (`log_p_unified` FP32 additive log-odds preserves probability normalization cleanly without softmax rank collapse), and Hitchhiker `Y8` cosine-normalized Q/K inner products ($q^\top k / (\|q\|_2 \|k\|_2)$) preventing high-width dot-product key-magnitude dominance at ~20M scale.
- **Experimental evidence:**
  - **Gen B (`E-graft` on Elendril `X6`, 1 seed `7`, 20.4M params):** Graft scored **`206/352 (58.52%)`** vs Parent `53.69%` (**`+4.83 pp`**), Sham `45.45%` (`+13.07 pp`), Dense `46.02%` (`+12.50 pp`) — largest gains on `X10 (+5/16)` and `X12 (+4/16)`, though `8/10` `C`-families stayed `0/16` and single-seed + missing frozen donor-off check prevent promotion.
  - **Gen C (`NB3` & `NB4` GPU, 3 seeds):**
    - `PointerRoPE` significantly beat `baseline_rope` at `S3` (`22.69%` vs `18.29%`, Holm `p = 0.0154`), matching `qios_v2` at `S9` (`23.96%`) and leading `S20` (`22.92%`).
    - `HitchhikerHexcoreDecomposedModel` collapsed to a single-token `'A'` basin (`18.06%`, `0%` world-resp, `top_pred_conc = 1.000`) across all 7 runs (`S3/S9/S20`) and both `use_cosine ∈ {False, True}` (`[0.0, 0.0]` swap deltas), preventing `Y8`'s width transition from expressing before step supervision is added.
    - `NB4` `S20` `graft_cdce` onto unconverged `PointerRoPE` (`21.09%` confirm) achieved `19.01%` confirm (`-2.08 pp`, `p = 0.2869`, `0%` joint) despite genuine `55%–61%` causal donor flip rates.
- **Limitations:** Grafting onto an unconverged parent (`~21%` confirm) cannot test compositional rescue; `HitchhikerHexcoreDecomposedModel` requires residual skip connections or step-level supervision to escape majority-class collapse.
- **Dependencies:** Healthy `1/sqrt(d)` init, broad-fresh curriculum (`+20.22 pp` from Elendril `X6`), competent parent (`>= 80%`, e.g., Elendril `X7`), repaired `observatory.py::_set_switch`.
- **Exact source implementation:**
  - `neon/hexcore-grand-discovery`: `research/neon_hexcore_program/architectures/models.py` (`PointerRoPEModel`, `ElendrilHexcoreGraftWrapper`, `HitchhikerHexcoreDecomposedModel`), `experiments/exp_nb3_architectures.py`, `experiments/exp_nb4_graft_and_confirm.py`
  - `anra-hexcore`: `research/hexcore-grand-validation/results/kaggle-review/historical.md` (`E-graft` forensic ledger)
- **Integration & independent test protocol:** Re-run `E-graft` quartet (`parent`, `graft_cdce`, `dense_ctrl`, `sham_ctrl`) across `>= 3` seeds on a converged `X7` parent (`>= 80%` joint) with frozen `disable_donor` evaluation and `ConfirmLock`.

---

### Domain 4: Learning Algorithms, Algebraic Initialization & Certified Optimization

#### `K-4.1` — `HexCoreMuonV2` & Certified Hölder-SVD Spectral Guard (`CE-25` Repair)
- **Epistemic Status:** `[PROVEN-MATH]` (guard bound) · `[PROMISING-NEURAL]` (optimizer acceleration) · `[ENGINEERED-CAPABILITY]` *(Atlas ID: `M18`)*
- **What it does:** Applies Newton-Schulz orthogonalized updates (`HexCoreMuonV2`) strictly to hidden 2D+ trunk/operator weights while routing embeddings, norms, readouts, and DSR heads to `AdamW`, paired with a mathematically certified spectral norm guard that eliminates the legacy 1-step power-iteration blind spot (`CE-25`).
- **How it works:** Computes deterministic upper bound $B(W) = \min(\|W\|_F, \sqrt{\|W\|_1 \|W\|_\infty})$ (Hölder inequality). Only when $B(W) > \tau$ does it trigger exact spectral norm verification (`exact_spectral_norm`) and rescale $W \leftarrow W \cdot (\tau / \sigma_{\max}(W))$. Supports opt-in `activity_gated_wd` (skips decay on dormant rows/parameters).
- **Mathematical foundations:**
  - **Theorem 25 & `CE-25`:** Legacy `ones`-initialized 1-step power iteration reports $\hat{\sigma} = 0$ on anti-symmetric matrices satisfying $W^\top \mathbf{1} = 0$ with true $\sigma_{\max} = 10$ (allowing `4.345e11` norm explosion over `L=64` rollouts). Since $\sigma_{\max}(W) \le \min(\|W\|_F, \sqrt{\|W\|_1 \|W\|_\infty})$, the Hölder trigger has **zero false negatives**.
- **Experimental evidence:**
  - **Gen A (`C4-05`):** Certified Hölder guard catches `CE-25` (`10.0 -> 1.000000`) and warm-start spikes (`8.0 -> 1.000000`), bounding `L=64` rollout norms strictly to `1.000000`.
  - **Gen B (`native.md` `O` campaign):** `O-certified` (`4.59%`) underperformed `O-adamw` (`6.84%`) because Gen B mistakenly put `MemorylessDSR.w1/w2` inside Muon at AdamW LR and capped all layers globally at `1.5` (jumping step-1 loss `233.37 -> 238.17`).
  - **Gen C (`NB1_FULL.json` & `NB2_FULL.json` GPU, 3 seeds):**
    - Directly reproduced Gen B's bug (`genb_buggy_certified` step-100 acc `58.07%` at `S3 lr=3e-4` vs **`99.74%`** for `muon_v2` & `certified_v2`; `74.48%` for `adamw` vs `96.61%` `certified_v2` at `lr=3e-3`).
    - On `NB2` `S3` Arch×Opt matrix (`800` steps), `muon_v2` and `certified_v2` delivered **`+2.43 to +3.13 pp`** over `adamw` across all 3 architectures (`baseline_rope`, `qios_v2`, `neon_cdce`), and `certified_v2` halved `qios_v2`'s cross-seed std (`±1.59%` vs `±3.76%`).
- **Limitations:** Domain spectral cap $\tau$ must respect task geometry (never cap discrete 2-to-1 merge operators below $\sqrt{k}$; e.g., use $\tau \ge 2.5$ on general recurrent layers).
- **Dependencies:** PyTorch (`torch.linalg.matrix_norm` / `svdvals`).
- **Exact source implementation:**
  - `anra-hexcore`: `training/hexcore_muon.py` (`HexCoreMuon`, `holder_spectral_upper_bound`, `exact_spectral_norm`), `training/anra_optimizer.py` (`_is_muon_param` fixed to `p.dim() >= 2`)
  - `neon/hexcore-grand-discovery`: `research/neon_hexcore_program/core/learning_algorithms.py` (`HexCoreMuonV2`, `build_hexcore_optimizer`), `core/geometries.py` (`certified_spectral_clip_`)
- **Integration & independent test protocol:** Drop `build_hexcore_optimizer(model, kind="certified_v2", ...)` into any PyTorch transformer/SSM trainer. Verify parameter partitioning via `pytest research/neon_hexcore_program/tests/test_algorithms_dsr_metacog.py -k muon` and `CE-25` guard via `test_parallel_scan_and_geometries.py -k ce25`.

---

#### `K-4.2` — Algebraic Quotient Deconvolution (`SQFL`) & `Koopman-SQFL`
- **Epistemic Status:** `[EMPIRICAL-SPECIALIZED]` (connected non-chaotic regimes) / `[FAILED-HYPOTHESIS]` (disconnected graphs `CE-22` or chaotic maps `CE-23`) *(Atlas IDs: `M16`, `M17`, `M23`)*
- **What it does:** Recovers unknown latent operators directly from overlapping `L=2` composition observations ($M_{ab} = M_b M_a$) via algebraic deconvolution, or lifts nonlinear flows into finite polynomial Koopman observables before deconvolution.
- **How it works:** Forms empirical transition matrices for observed primitives and pairs, solves $M_b = M_{ab} M_a^+$ across connected edges of the composition factor graph, and uses the recovered operators as a warm initialization or structural regularizer for neural training.
- **Mathematical foundations:** Bilinear factor-graph identifiability; **Theorem 22 / `CE-22`** (disconnected bipartite factor graphs leave unidentifiable invertible gauges between components); **Theorem 23 / `CE-23`** (chaotic maps like logistic $r=3.9$ or $z^2+c$ possess continuous spectra with no finite-degree invariant Koopman subspace).
- **Experimental evidence:**
  - **Gen A (Cycles 6 & 7 `exp1`, `exp2`):** Faster bilinear convergence than pure SGD on connected linear monoids; `KL-SQFL` blew up on logistic map (`L10 = 17.72`).
  - **Gen C (`NB1_FULL.json` GPU):** Connected `SQFL` deconvolution exact (`max_err = 9.54e-7`), `CE-22` disconnected witness caught (`true`). `Koopman-SQFL` depth-8 rollout achieved **`0.0190 ± 0.0263`** MSE on conjugable rational maps vs catastrophic **`4,410.29 ± 2,981.52`** MSE on chaotic logistic `r=3.9`.
- **Limitations:** Strictly an **algebraic initializer / regularizer** for connected, linearizable or smoothly conjugable transitions—**not** a general replacement for backpropagation on raw perceptual or chaotic domains.
- **Dependencies:** PyTorch / SciPy linear least squares; connected composition graph audit.
- **Exact source implementation:**
  - `neon/hexcore-grand-discovery`: `research/neon_hexcore_program/core/learning_algorithms.py` (`sqfl_quotient_deconvolve`, `KoopmanLiftedSQFL`)
- **Integration & independent test protocol:** Run factor-graph connectivity check (`CE-22`) and Lyapunov/conjugacy check (`CE-23`) before invoking `SQFL`/`KoopmanLiftedSQFL`.

#### `K-4.3` — Law I: $\mu$P-Bilinear Spectral Scaling, SFPE Zero-Drift Expansion & Effective-Rank Capacity Budgeting (`Thm 39–40`)
- **Epistemic Status:** `[PROVEN-MATH]` *(Primary; Supporting: `[EMPIRICAL-SPECIALIZED]` 5-seed bridge `exp_v6_1`)*
- **What it does:** Explains and cures Hitchhiker Y8's catastrophic `25k (100%) -> 19.31M (3.125%)` categorical scaling collapse, enables zero-drift function-preserving model growth with immediate step-1 gradients, and separates redundant gauge width (`99.98%` nullspace at `D=3091, V=64`) from genuine functional rank expansion.
- **How it works:** (1) `MuPBilinearConfig` enforces unit-norm embeddings, QK-RMSNorm with bounded gain, and width-scaled AdamW rates `lr_E = lr_0 / sqrt(D)`, `lr_W = lr_0 / D` (removing `clamp_min(1e-7)` zero-grad cutoff); (2) `SpectralFunctionPreservingExpander` initializes `E_new` orthogonal to `E_old`, `W_Q_new = 0`, and `W_K_new` full-rank nonzero; (3) capacity scales via independent-softmax multi-relation heads rather than redundant single-head width.
- **Mathematical foundations:** Exact $\mathbb{Q}$ proofs (`proof_gen_c_v6_theorems.py`): `Thm 39` / `CE-42` proves constant-LR AdamW creates $\Theta(\eta D^{3/2})$ linear (`182.7×` at `D=3091` vs `d=96`) and $\Theta(\eta^2 D^{5/2})$ quadratic (`5,882×`) logit shocks causing softmax saturation (`p_wrong=0.9998`), clamp-zero gradients, and `99.9788%` redundant nullspace for `V=64`, while $\mu$P-Bilinear makes step updates exact width invariants (`1/10`, `1/100` for all `D`); `Thm 40` / `CE-43` proves symmetric zero-padding has `0` new-block gradient forever while asymmetric SFPE gives exact `0` step-0 drift and nonzero step-1/step-2 gradients.
- **Experimental evidence (5 seeds):** `exp_v6_1A` reproduces Y8 collapse (`w=64: 1.000 -> w=768: 0.202`, `p_max=0.996`, `step1_dM=14.262`, `kCV=0.463`) while `mup` holds **`1.000`** across `w=16, 64, 256, 768` (`step1_dM=1.986`, `kCV=0.080`); `exp_v6_1B` (`d=12 -> D=48`): `naive_random` destroys Task 1 (`0.300`), `sym_zero` has `0.0000` step-1 grad (`0.167` Task 2), **`sfpe` hits `0.000000` drift, `0.3713` step-1 grad, `1.000` Task 1, `0.967` Task 2**; `exp_v6_1C`: `two_heads` (`1,408` params, `6.4×` fewer) hits **`1.000`** vs `bloated_single_head` (`8,960` params, `0.500`).
- **Limitations:** Verified in controlled bilinear/categorical neural bridges up to `w=768`; 1B-parameter deep nonlinear Transformer GPU confirmation with $1/\sqrt{L}$ depth scaling remains pending `[UNRESOLVED]`.
- **Dependencies:** Pure Python (`hexcore_foundations.py`); directly portable to PyTorch `AvendiY7Executor` and `anra_brain.py`.
- **Exact source implementation:** `research/gen_c_v6_foundations/hexcore_foundations.py`, `proof_gen_c_v6_theorems.py`, `exp_v6_1_scale_stability_and_sfpe.mjs`.
- **Integration & independent test protocol:** Run `python3 -m unittest tests/test_gen_c_v6_foundations_pure.py`.

---

#### `K-4.4` — `HexCoreMuonV4` Strict 2D/1D Decoupling, Per-Layer Weyl Caps & Two-Phase Pure-CE → RLVR/GRPO Training (Donor `D25`) — **Gen C-V10 §2 Optimization Upgrade**
- **Epistemic Status:** `[ENGINEERED-CAPABILITY]` *(Primary; Supporting: `[EMPIRICAL-SPECIALIZED]`; Readiness: `PROTOTYPE_VERIFIED_NEEDS_GPU_REPLICATION`)*
- **What it does:** Eliminates X9A's frozen router/gate starvation (`alpha = 0.503`) and detached multi-term loss corruption (Defect #3) by strictly decoupling 2D hidden matrix orthogonalization from 1D/embedding/head/gate `AdamW` updates, enforcing per-layer Weyl spectral caps (`tau_state <= 1.0`, `tau_attn ~ 2.0`, `tau_ffn ~ 3.0`), and separating training into Phase 1 pure sequence CE followed by Phase 2 KL-anchored RLVR/GRPO on verifiable outcomes.
- **How it works:** `HexCoreMuonV4` routes ONLY 2D hidden matrices through Newton-Schulz + Weyl-amortized spectral projection (`97.22%` SVD skip rate), routes 1D norms/biases/embeddings/LM-head/router/halting gates through un-starved `AdamW` with linear warmup + cosine decay (`2k–10k` steps); `TwoPhaseTrainer` trains backbone purely on CE before applying group-normalized RLVR/GRPO advantages (`+1 / -1 / +0.1 / -cost / -compute_cost`) anchored by a reference KL penalty.
- **Mathematical foundations:** Combines Weyl singular-value perturbation amortization (`Thm 35`) with per-layer contractive caps (`tau_state <= 1.0`) preventing deep recurrence blowup while keeping scalar gate gradients strictly un-damped.
- **Experimental evidence (`gen_c_v10_verification_results.json`, Gate `G5`):** Verified `sigma_state = 0.7977 <= 1.0`, `sigma_attn <= 2.0`, `sigma_ffn <= 3.0`, un-starved `gate_alpha` moving **`0.503 -> 2.345`**, Weyl SVD skip rate **`97.22%`**, non-negative GRPO KL divergence, and exact verifiable reward ordering.
- **Limitations:** Verified on CPU reference modules; multi-thousand-step `S9/S20/S50` T4 GPU convergence curves await live CUDA execution.
- **Dependencies:** Pure Python stdlib (`hexcore_muon_v4.py`).
- **Exact source implementation:** `research/gen_c_v10_nextgen/hexcore_muon_v4.py`, `research/gen_c_v10_nextgen/verify_gen_c_v10_all_gates.py`.
- **Integration & independent test protocol:** Run `PYTHONPATH=research/gen_c_v10_nextgen python3 research/gen_c_v10_nextgen/verify_gen_c_v10_all_gates.py`.

---

### Domain 5: Continual Learning, Memoryless Dormant Retention & Capacity Boundaries

#### `K-5.1` — Memoryless Dormant-Subspace Retention (`MemorylessDSR-V2` + `CE-30` Cure)
- **Epistemic Status:** `[PROVEN-MATH]` (exact invariance + contradiction ceiling) · `[EMPIRICAL-SPECIALIZED]` (orthogonal / moderate-overlap regimes) *(Atlas ID: `M21`)*
- **What it does:** Prevents catastrophic forgetting of dormant past skills across hundreds of un-replayed updates with **zero replay buffers, zero episodic/information memory, and zero task IDs at inference**.
- **How it works:** Eliminates **five distinct memoryless forgetting mechanisms** discovered across Cycles 4P and Gen C:
  1. **Silent Weight-Decay Amnesia** ($(1-\eta\lambda)^T$ decay on dormant weights) → fixed by `activity_gated_wd` / `no_standard_wd` tagging.
  2. **Cascading Representation Drift** (layer-1 updates shifting downstream inputs) → fixed by layer-by-layer right-nullspace projection $\Delta W_\ell \leftarrow \Delta W_\ell (I - Q_\ell^\top Q_\ell)$.
  3. **Noise-Driven Nullspace Collapse** (raw Gram-Schmidt absorbing $\sigma=0.04$ jitter across all dims) → fixed by Principal-Energy Covariance Subspace Consolidation (keeping eigenvectors capturing target variance energy).
  4. **Shared-Bias Logit Hijacking & Cosine-Norm Invariance Breakage** → fixed by bias-free Activation-Normalized readout $s \cdot W_2 (h / \|h\|_2)$.
  5. **`CE-30` Adaptive Optimizer & Normalized-CSE Nullspace Leakage** (discovered in Gen C!) → `AdamW`'s coordinate-wise `exp_avg / sqrt(exp_avg_sq)` breaks nullspace invariance even with exact backward gradient hooks (`drift = 0.8728` vs `7.15e-7` SGD), and unprojected `CSE` hidden expansion shifts $\|h\|_2$ (`drift = 1.535`). Fixed in `MemorylessDSRLayerV2` via post-step `enforce_nullspace_invariance_()` snapshot restoration in the protected subspace + nullspace-projected new `w1` rows ($\ker(Q_1)$).
- **Mathematical foundations:**
  - **Theorem 26 & `CE-26` (`proof_c4_and_retention.py`):** Proves exact zero forgetting (`cascading_relu_memoryless_forgetting_sq = 0` vs naive `27812`) when new tasks have orthogonal/disjoint support, and proves the hard information-theoretic ceiling `CE-26`: identical inputs requiring contradictory labels without context have minimum squared error `2` (`<= 0.50` accuracy ceiling).
  - **Theorem 19 (Rank Saturation Bound):** Once protected subspace rank $\operatorname{rank}(Q_1)$ reaches ambient dimension $d_{\text{in}}$, full-rank nullspace protection guarantees `0%` forgetting at the cost of `0%` plasticity (`new_acc = 0%`).
- **Experimental evidence:**
  - **Gen A (`P0`, 5 seeds, 6 blind tasks, 500 dormant steps):** `Memoryless_DSR_Full` achieved **`0.0000` dormant forgetting** (`1.0000` across all 6 tasks, 5/5 seeds, auto width `8 -> 12`) vs `Naive_AdamW` (`0.3000` forgetting), `EWC_Memoryless` (`0.0750`), `SharedSoftmax` (`0.1000`), and `Fixed_Nullspace_With_WD` (`0.1487` MSE vs `0.000060` NoWD).
  - **Gen B (`R` campaign):** Completely untested (all 9 `R` jobs hit `GATED_PARENT_COMPETENCE` at `6.0%–6.5%` parent acc, and `scientific_worker.py` had 3 wiring bugs).
  - **Gen C (`NB2_FULL.json` GPU, 3 seeds, 100% competent parent verified, 4 sequential tasks):**
    - Confirmed Theorem 19 starkly: Full-rank `dsr_v2` achieved **`100.00%` old / `0.00%` forgetting** across all 3 regimes, **but froze plasticity** once `rank(Q1)` accumulated (`new_acc = 4.17%` on `orthogonal_low_rank`, `5.03%` on `moderate_overlap`, `0.00%` on `correlated_high_rank` at `rank=32`).
- **Limitations:** Full-rank `Q1` freezes plasticity rapidly in multi-task streams unless paired with bounded-rank sketching (`K-5.2: LowRankSubspaceDSR`) or width expansion (`CSE`). Note explicitly: "memoryless" means **zero episodic data replay**, while storing compact $O(r \cdot d)$ orthonormal subspace bases $Q_\ell$.
- **Dependencies:** Live post-parent activation capture, `no_standard_wd`, `enforce_nullspace_invariance_()` hook after every `AdamW` step.
- **Exact source implementation:**
  - `anra-hexcore`: `anra/core/hexcore_state.py` (`MemorylessDSRLayer`, `CSEExpandableLinear`), `research/c4_priorities_and_retention/proof_c4_and_retention.py`, `exp_p0_memoryless_retention.mjs`
  - `neon/hexcore-grand-discovery`: `research/neon_hexcore_program/core/memory_dsr.py` (`MemorylessDSRLayerV2`)
- **Integration & independent test protocol:** Always require a competent parent (`>= 85%` old accuracy) before measuring retention. Verify `CE-30` AdamW guard via `pytest research/neon_hexcore_program/tests/test_algorithms_dsr_metacog.py -k dsr`.

---

#### `K-5.2` — Bounded-Rank Spectral Sketch Retention (`LowRankSubspaceDSR`) — **Gen C Clear Breakthrough**
- **Epistemic Status:** `[EMPIRICAL-SPECIALIZED]` · `[PROMISING-NEURAL]` *(Atlas ID: `N03`)*
- **What it does:** Solves full-rank `dsr_v2`'s plasticity freeze (`4.2%–5.0%` new acc) while maintaining near-zero replay-free forgetting—beating 64-sample experience replay on both orthogonal and moderately overlapping continual task streams.
- **How it works:** Caps the consolidated orthonormal protection basis `Q1` strictly to the top-$r$ principal singular vectors (`max_rank ∈ {8, 16}` in ambient $d=32$) via spectral sketching, guaranteeing at least $d - r$ free orthogonal dimensions remain plastic for incoming tasks while `enforce_nullspace_invariance_()` protects the dominant task subspace against `AdamW` drift.
- **Mathematical foundations:** Eckart-Young optimal rank-$r$ subspace approximation coupled to Theorem 19's exact plasticity-stability tradeoff: $\dim(\ker Q_1) \ge d - r > 0$.
- **Experimental evidence (`NB2_FULL.json` GPU, 3 seeds, 4 sequential tasks, `100%` parent competence gate cleared):**
  - **`orthogonal_low_rank`:**
    - **`low_rank_dsr_16` & `low_rank_dsr_8`:** **`100.00%` old / `100.00%` new (`0.00%` forgetting, Harmonic = `1.0000`)** with **zero replay**!
    - Baselines: `replay_64` (`87.15%` old / `100%` new, `12.85%` forget), `dsr_v2` (`100%` old / `4.17%` new), `ewc` (`2.78%` old, `97.22%` forget), `lora` (`0.69%` old, `99.31%` forget), `finetune_wd` (`0.52%` old, `99.48%` forget).
  - **`moderate_overlap` (hard stress test):**
    - **`low_rank_dsr_8`:** **`99.83% ± 0.30%` old / `96.35% ± 2.60%` new (`0.17%` forgetting, Harmonic = `0.9806`)** — beats **`replay_64`** (`81.42%` old, `18.58%` forget, Harmonic `0.8976`) with **zero replay buffer**!
    - **`low_rank_dsr_16`:** **`100.00% ± 0.00%` old / `95.14% ± 2.62%` new (`0.00%` forgetting, Harmonic = `0.9751`)**.
  - **`correlated_high_rank` (exact geometric boundary exposed):**
    - When task covariance spans all 32 ambient dimensions, `low_rank_dsr_16` drops to `2.43%` old (`100%` new), `dsr_v2` locks at `100%` old / `0%` new, and `replay_64` leads (`38.37%` old / `100%` new, Harmonic `0.5546`).
- **Limitations:** Strictly governed by intrinsic feature rank relative to ambient width $d$. When dense tasks saturate all $d$ dimensions (`correlated_high_rank`), subspace projection alone cannot protect all directions without either width expansion (`CSE`) or episodic replay.
- **Dependencies:** Same as `MemorylessDSRLayerV2` (`no_standard_wd`, `enforce_nullspace_invariance_()`).
- **Exact source implementation:**
  - `neon/hexcore-grand-discovery`: `research/neon_hexcore_program/core/memory_dsr.py` (`LowRankSubspaceDSR`), `experiments/exp_nb2_interactions.py` (`run_continual_retention_suite`)
- **Integration & independent test protocol:** **Top priority donor for immediate transfer** into Elendril/Transformer MLP or LoRA adapter layers (`rank = 0.25*d` to `0.5*d`). Test against `replay_64`, `ewc`, and `lora` on sequential reasoning splits after verifying parent competence `>= 85%`.

---

#### `K-5.3` — Blockwise-Normalized Expandable GSNP-DSR (`GSNPExpandableDSRLayer` / `N09-v4`) — **Gen C-V3/V4 Continual Breakthrough (`Q-P0.3`)**
- **Epistemic Status:** `[EMPIRICAL-SPECIALIZED]` *(Primary; Supporting: `[PROVEN-MATH]` Thm 30 & 31, `[ENGINEERED-CAPABILITY]` Donor `D14`; Readiness: `PROTOTYPE_VERIFIED_NEEDS_GPU_REPLICATION`)*
- **What it does:** Breaks ambient input-rank saturation (`correlated_high_rank` & `zero_mean_anisotropic`) with **zero raw replay**, **zero task IDs at inference**, **exact `0.000000` expansion drift (Theorem 31)**, **complete optimizer-state migration (`DEF-14`)**, **full fresh-process checkpoint round-trip (`DEF-15`)**, compact `low_rank` sketches (`32%` RAM savings), and **unknown task-boundary detection (`detect_regime_shift`)**.
- **How it works:** Replaces Gen C-V3's global hidden normalization (which caused `DEF-13` / `CE-34` output drift upon expansion) with **Theorem 31 Blockwise-Normalized Residual Readout** (`block_ranges` normalized per block independently so `W2_new = 0` gives mathematically exact `0` drift on all inputs); migrates AdamW/SGD/HexCoreMuon momentum & variance buffers cleanly via `migrate_optimizer_state()`; persists full dynamic topology + Gaussian sketches via versioned `get_extra_state()`/`export_adaptation_state()`/`from_adaptation_state()`; supports `sketch_mode in {"full", "low_rank", "diagonal"}` (exact Woodbury log-det & Mahalanobis precision for `low_rank`); and detects unseen regimes online via `detect_regime_shift()`.
- **Mathematical foundations:**
  - **Theorem 30 & `CE-33` (`proof_gen_c_v3_theorems.py`):** Nonlinear hidden expansion escapes `rank(Q1) = d` saturation; sharply bounded by `CE-33` ($P_1 \equiv P_2 \implies \text{err}^2 \ge 2$).
  - **Theorem 31 & `CE-34` (`proof_gen_c_v4_theorems.py`):** Exact Pythagorean $\mathbb{Q}$ witness (`y_before = 3`): global normalization shrinks old outputs to `15/13` (`drift^2 = 576/169`), whereas blockwise normalization preserves `y_after = 3` (`drift^2 = 0` identically!).
- **Experimental evidence (`exp_v4_3_n09_continual_deep_matrix.json`, 5 seeds `[7, 19, 41, 73, 101]`, `T=8` sequential blind tasks, zero raw replay):**
  - **`correlated_full_rank` (`T=8`):** `n09_v3_legacy_globalnorm = 74.0%` avg8 (`50.6%` worst) → **`n09_v4_blockwise_full = 85.5%` avg8 (`65.0%` worst, `0.0000` fgt, `0.000000` drift)** → **`n09_v4_blockwise_lowrank8 = 88.0%` avg8 (`75.0%` worst, `0.0000` fgt, `88.7 KB` vs `129.9 KB` = `-32%` RAM!)**. Ablations: `expand_freeze_nogate = 55.6%` (`32.9%` fgt), `static_equal_cap_272 = 81.8%` (`19.7%` fgt), memoryful `equal_cap_272_replay16` upper bound = `93.4%` (`3.0%` fgt).
  - **`zero_mean_anisotropic` (`T=8`, $\mu_t \equiv 0$):** `n09_v3_legacy_globalnorm = 56.1%` (`drift = 0.0100`) → **`n09_v4_blockwise_full = 72.0%` (`+15.9 pp`, `0.0009` fgt, `0.000000` drift)**; `n09_v4_blockwise_lowrank8 = 69.2%` (`0.0000` fgt); honest negative finding: `diagonal` sketch drops to `49.3%` because zero-mean anisotropy requires cross-feature covariance!
  - **Unknown Task-Boundary Stream (`T0→T1→T0→T2→T1→T3`):** **`all4MeanAcc = 92.1%`**, **`3/3` true novel expansions**, **`0/2` false triggers on returning tasks**.
  - **Exact JS–Python Parity:** `parity_fixture_n09` matches independent Python recomputation to `< 1e-10`.
- **Limitations:** Strictly bounded by `CE-33`; `diagonal` sketches are unsuitable for zero-mean anisotropic correlation shifts (use `low_rank`); equal-capacity replay-16 outperforms replay-free when storing raw examples is allowed; neural Transformer FFN/adapter GPU confirmation awaits Kaggle Campaign B.
- **Dependencies:** `GSNPExpandableDSRLayer` in `anra/core/hexcore_state.py`, `no_standard_wd`, `migrate_optimizer_state()`.
- **Exact source implementation:**
  - `anra-hexcore`: `anra/core/hexcore_state.py` (`GSNPExpandableDSRLayer`), `research/gen_c_v4/proof_gen_c_v4_theorems.py`, `exp_v4_3_n09_continual_deep_matrix.mjs`
- **Integration & independent test protocol:** Call `expand_novel_block(extra_units, optimizer=opt)` on regime shift, `project_gradients_()` pre-step, `enforce_nullspace_invariance_()` post-step, and `export_adaptation_state()`/`from_adaptation_state()` for checkpoints; verify via `tests/test_gen_c_v4_pure.py` and `tests/test_gen_c_v4_pytorch_runtime.py`.

#### `K-5.4` — Law IV: Consolidated Shared-Basis Continual Learning (`CSB-CL`) & Equivariant Bounded Meta-Learning (`Thm 44, 47`)
- **Epistemic Status:** `[PROVEN-MATH]` *(Primary; Supporting: `[EMPIRICAL-SPECIALIZED]` 5-seed bridge `exp_v6_4`)*
- **What it does:** Moves finite-capacity continual learning beyond static nullspace exhaustion (`T > d/r`) by consolidating shared task factors to recover free dimensions and unlock positive forward transfer, and separates genuine transferable meta-learning from coordinate meta-overfitting via permutation/scale equivariance + a 3-Axis Transfer Certificate.
- **How it works:** (1) `SharedBasisConsolidator` adapts new tasks rapidly inside an incrementally consolidated orthonormal basis `U` (positive transfer) and allocates a new basis vector only when orthogonal residual exceeds `tol`; (2) `EquivariantMetaUpdateRule` restricts meta-learned updates to `O(1)` permutation-equivariant, width-scale-invariant, step-norm-bounded scalars evaluated on unseen tasks, unseen `8×` widths, and unseen ill-conditioned horizons.
- **Mathematical foundations:** Exact $\mathbb{Q}$ proofs (`proof_gen_c_v6_theorems.py`): `Thm 44` / `CE-47` proves static freezing hits `0` nullspace at `T = d/r`, whereas shared-basis consolidation packs 6 tasks on a 2D manifold in $\mathbb{R}^4$ with `2` recovered free dims and `0` error, while proving the exact irreducible conflict floor (`MSE = 14/9`) when contradictory unlabeled tasks exceed finite capacity; `Thm 47` / `CE-50` proves coordinate-specific meta-optimizers achieve `0` train error yet diverge (`rho = 3`) under permutation, whereas `O(1)` equivariant secant-normalized rules achieve exact `0` error across permutations and unseen widths.
- **Experimental evidence (5 seeds):** `exp_v6_4A` (10 tasks in `d=12`): `naive_ft` `0.182`, `static_freeze` `0.240` (`0.000` on late 6 tasks, `0` free dims), **`csb_shared_basis` `0.986` all-10 (`0.971` early-4, `0.996` late-6, `0.802` 5-step forward transfer, `2.8` free dims recovered)**, plus irreducible conflict boundary (`0.9370` MSE on 16 orthogonal tasks in 1 unlabeled vector); `exp_v6_4B`: `unconstrained_coord_meta` `0.00000` train -> `10000.0` blowup on all 3 transfer axes, while **`equivariant_bounded_meta` beats Adam by `9.4×` (unseen task), `21.3×` (`d=128`), and `5.3×` (ill-conditioned)**.
- **Limitations:** `CSB-CL` requires compact per-task routing coordinates (`alpha_t`); task-ID-free deep nonlinear consolidation and non-convex Transformer meta-learning remain open `[UNRESOLVED]`.
- **Dependencies:** Pure Python (`hexcore_foundations.py`).
- **Exact source implementation:** `research/gen_c_v6_foundations/hexcore_foundations.py`, `proof_gen_c_v6_theorems.py`, `exp_v6_4_continual_consolidation_and_meta_learning.mjs`.
- **Integration & independent test protocol:** Run `python3 -m unittest tests/test_gen_c_v6_foundations_pure.py`.

---

#### `K-5.5` — Layerwise Shared-Basis Consolidating GSNP (`LayerwiseCSBGSNPAdapter` / `N09-v6`, `Thm 50`, `CE-53`, Donor `D19`) — **Gen C-V7 `Q-P2.2` Breakthrough**
- **Epistemic Status:** `[PROVEN-MATH]` *(Primary; Supporting: `[EMPIRICAL-SPECIALIZED]` 5-seed deep 20-task bridge `exp_v7_3`, `[ENGINEERED-CAPABILITY]` Donor `D19`; Readiness: `PROTOTYPE_VERIFIED_NEEDS_GPU_REPLICATION`)*
- **What it does:** Unifies Gen C-V5's all-layer trunk protection (`N09-v5`) with Gen C-V6's shared-basis consolidation (`CSB-CL`) to enable **high-plasticity, sub-linear continual learning across deep multi-layer nonlinear trunks far beyond ambient capacity ($T = 20 \gg d/r = 4$)** with **exact `0.0000` forgetting** and **exact `0.0000` Layer-1 trunk drift**.
- **How it works:** Each layer maintains a **frozen consolidated shared basis** of rank-1 semantic atoms $\{u_j v_j^\top\}_{j=1}^k$ plus lightweight per-task coefficients $c_t \in \mathbb{R}^k$ ($O(k)$ scalars per task). New tasks first adapt inside the frozen basis; only when residual energy exceeds $\tau_{\text{novel}}$ does the layer extract up to `max_new_atoms` novel frozen atoms (padding prior tasks with `0.0` for exact zero drift) and polish the new task's own $O(k)$ coefficients end-to-end through the nonlinear trunk.
- **Mathematical foundations:** Exact $\mathbb{Q}$ proof (`proof_gen_c_v7_theorems.py`, **Theorem 50 & `CE-53`**): proves `0` Layer-1 and output drift across tasks, sub-linear $O(L k d + T L k)$ scaling (`8.2×` smaller than static per-task adapters at `d=16, T=20`), AND proves **`CE-53`** (continuously fine-tuning a shared basis / naive shared LoRA leaks `5/4` Layer-1 drift and amplifies `4×` to `5` through Layer 2).
- **Experimental evidence (`exp_v7_3_layerwise_csb_gsnp_deep_continual.json`, 5 seeds, `T=20` sequential tasks in 2-layer `d=16` nonlinear trunk = `5×` beyond static `d/r = 4` capacity):** **`layerwise_csb_gsnp_n09v6` (`D19`) achieves `0.8446` avg20 (`0.8952` early4, `0.9102` mid8, `0.7537` late8), `0.0000` forgetting, `0.0000` Layer-1 drift, `2,080` adapter params (`4.92×` smaller than full per-task `10,240`)**, decisively beating `static_layerwise_gsnp4` (`0.1904`), `naive_ft` (`0.2229`), `equal_param_replay` (`0.4632`), `unfrozen_shared_lora` (`0.6776`, `0.2953` forget, `CE-53`), and `2.6×`-larger `head_only_dsr` (`0.7550`, `0.2197` forget, `0.4312` drift, `5,376` params).
- **Limitations:** When unbounded streams continuously inject strictly orthogonal novel atoms exceeding `max_atoms`, late-task accuracy saturates (`late8=0.7537` vs `mid8=0.9102` after the Task-12 shift) unless paired with dynamic basis expansion; full S20/S50 GPU Transformer validation remains pending.
- **Dependencies:** Pure Python (`hexcore_v7_mechanisms.py`); integrates with Palantiri L8 `DynamicCapacityProtocol`.
- **Exact source implementation:** `research/gen_c_v7_breakthroughs/hexcore_v7_mechanisms.py`, `proof_gen_c_v7_theorems.py`, `exp_v7_3_layerwise_csb_gsnp_deep_continual.mjs`, `gauntlet_hexcore_v7_pack.py` (`HX13`).
- **Integration & independent test protocol:** Run `python3 -m unittest tests/test_gen_c_v7_pure.py` and `python3 research/gen_c_v7_breakthroughs/gauntlet_hexcore_v7_pack.py`.

---

#### `K-5.6` — Three-Part Continual Retention: `15%` Replay + Post-Preconditioning `CSB-GSNP v2` + Auto-`SFPE` on Multiplicative GLU Blocks (`Thm V10-2..4`, `CE-62..64`, Donor `D26`) — **Gen C-V10 §4 Continual Upgrade**
- **Epistemic Status:** `[PROVEN-MATH]` *(Primary; Supporting: `[EMPIRICAL-SPECIALIZED]`, `[ENGINEERED-CAPABILITY]`; Readiness: `PROTOTYPE_VERIFIED_NEEDS_GPU_REPLICATION`)*
- **What it does:** Eliminates X9A Defect #5 (`CSB-GSNP` dropping `50% -> 0%` on Task 0) and achieves **`>= 90%`** Task-0 retention across 3 sequential task switches (`T0 -> T1 -> T2 -> T3`) while beating BOTH naive fine-tuning AND a strictly matched `15%` replay-only control on Task-0 retention AND mean all-4-task accuracy.
- **How it works:** Combines (1) `15%` Algorithm-R episodic reservoir replay (`3` replay + `17` new in matched `batch_size=20`), (2) `CSB-GSNP v2` full-width contextualized nullspace projection applied **post-Adam preconditioning** strictly to new-task updates (`P_perp(delta_W2_new) + delta_W2_replay`), and (3) automatic exact `0.0`-drift `SFPE` expansion whenever protected subspace rank exceeds `75%` of block width on a multiplicatively gated contextual GLU block (`h = sigmoid(Wg x + bg) * tanh(Wu x + bu)`).
- **Mathematical foundations:** **Theorem V10-2** proves split-gradient replay preservation; **Theorem V10-3a/b** exposes **`CE-62`** (zero-padding `U` after SFPE leaves `h_new(x_old)` unprotected) and **`CE-63`** (Adam's diagonal preconditioner `D^{-1}` destroys raw-gradient orthogonality unless projection is applied post-preconditioning); **Theorem V10-4** exposes **`CE-64`** (additive `tanh(W_c c + W_z z)` layers share identical content Jacobians across tasks, deadlocking Task 3 at `26.7%`, whereas multiplicative GLU/SwiGLU lifts activations into orthogonalizable $\mathcal{C} \otimes \mathcal{Z}$ subspaces).
- **Experimental evidence (`gen_c_v10_verification_results.json`, Gate `G7`, 3 seeds `[7, 19, 41]`, matched `batch_size=20`, `steps=75`, paired batch streams):** `naive_finetune` Task-0 retention **`50.14%`** (`all4 = 61.18%`); `replay_only_15pct` **`76.08%`** (`all4 = 70.28%`); **`CSB-GSNP v2 + 15% Replay + Auto-SFPE` = `93.65%`** (`>= 90%` hard gate!, `all4 = 78.82%`, `9` auto-SFPE expansions triggered at `>75%` rank, exact **`max_drift = 0.0`**).
- **Limitations:** Requires multiplicatively gated contextual blocks (`SwiGLU`/`GLU`, native in `HexBlock-v8`); full `S20/S50` GPU continual sequence-LM validation remains pending.
- **Dependencies:** Pure Python stdlib (`continual_csb_gsnp_v2.py`).
- **Exact source implementation:** `research/gen_c_v10_nextgen/continual_csb_gsnp_v2.py`, `research/gen_c_v10_nextgen/verify_gen_c_v10_all_gates.py`, `research/gen_c_v10_nextgen/HEXCORE_GEN_C_V10_REPORT.md`.
- **Integration & independent test protocol:** Run `PYTHONPATH=research/gen_c_v10_nextgen python3 research/gen_c_v10_nextgen/verify_gen_c_v10_all_gates.py`.

---

### Domain 6: Grounded Metacognition, Verification & Counterfactual Fault Localization

#### `K-6.1` — No-Free-Lunch Internal Metacognition Theorem & `VerifierResidualStoppingController`
- **Epistemic Status:** `[PROVEN-MATH]` (impossibility) · `[EMPIRICAL-SPECIALIZED]` · `[PROMISING-NEURAL]` *(Atlas IDs: `M20`, `N04`)*
- **What it does:** Proves why internal confidence/entropy/contraction halting fails catastrophically on wrong stable attractors, and replaces it with a 4-action grounded controller `{CONTINUE, ANSWER, QUERY, ABSTAIN}` driven by partial external structural verifier residuals and gauge ambiguity.
- **How it works:** Extracts `[log|F|, is_singleton, conflict_flag, verifier_residual, gauge_ambiguity]` from `PartialStructuralVerifier` and trains `VerifierResidualStoppingController` (`N04`) to decide whether to compute further, emit an answer, request an active query, or abstain.
- **Mathematical foundations:**
  - **Theorem 12 (`CE-14` `SWAP` Isometry):** An exact rational involution swaps the correct attractor with a wrong attractor while preserving **every** internal metric (norm, entropy, contraction rate, conservation residual) identically over $\mathbb{Q}$.
  - **Theorem 18 (`CE-18`):** Partial verifiers still admit wrong fixed points inside $V \setminus S^*$; therefore stopping requires pairing partial verifiers with verifier-respecting gauge challengers.
- **Experimental evidence:**
  - **Gen A (Cycle 5 Audit):** Refuted Cycle 4's label-free `classify_halting_step` (`IMPROVING` emitted while accuracy dropped `100% -> 75%`).
  - **Gen B (`mechanisms.md`):** Public-table verifier lifted raw accuracy `6.84% -> 15.61%` vs `5.68%` shifted-mask sham (`+9.93 pp`), though analytical random-ranking control scored `14.82%` (showing the gain came from public constraints rather than the unconverged model's top-4 shortlist).
  - **Gen C (`NB2_FULL.json` GPU, 5 seeds):** `VerifierResidualStoppingController` (`N04`) hit **`100.00% ± 0.00%`** across all 3 stopping regimes vs `PureInternalStoppingController` (`CE-14`-blind):
    - `ce18_adversarial`: **`100.00%`** vs `33.33%` (**`+66.67 pp`**)
    - `clean`: **`100.00%`** vs `66.67%` (**`+33.33 pp`**)
    - `noisy_logits`: **`100.00%`** vs `98.78%` (`+1.22 pp`)
- **Limitations:** Operational safety is strictly bounded by verifier soundness and coverage (`CE-18`); never claim verified correctness when the partial verifier has unmonitored degrees of freedom.
- **Dependencies:** Domain-appropriate `PartialStructuralVerifier` (symbolic checker, type/invariant checker, unit test runner, or public transition table).
- **Exact source implementation:**
  - `anra-hexcore`: `anra/core/hexcore_state.py` (`classify_grounded_thinking_step`, `classify_metacognitive_action`)
  - `neon/hexcore-grand-discovery`: `research/neon_hexcore_program/core/metacognition.py` (`PartialStructuralVerifier`, `VerifierResidualStoppingController`, `PureInternalStoppingController`)
- **Integration & independent test protocol:** Never use softmax entropy or state-delta norm alone as a halting/correctness certificate. Wire `VerifierResidualStoppingController` to any available partial checker and benchmark against both `PureInternal` and a shifted-mask sham (`NB2`).

---

#### `K-6.2` — $O(\log_2 L)$ Counterfactual Fault Bisection & Erasure-Masking Bound
- **Epistemic Status:** `[PROVEN-MATH]` · `[ENGINEERED-CAPABILITY]` *(Atlas ID: `M20`)*
- **What it does:** Localizes the exact first step $t^*$ where a multi-step reasoning trace diverged from a valid trajectory in $\lceil \log_2 L \rceil + 1$ queries, while explicitly flagging irreversible erasure masking (`CE-19`).
- **How it works:** Performs binary search over trajectory prefixes comparing intermediate state invariants against counterfactual transitions (`counterfactual_bisection_localize`), returning `masked_at_end: true` when many-to-one state erasure collapses two distinct intermediate states onto the same final answer.
- **Mathematical foundations:** Binary search optimality over monotone divergence predicates + **`CE-19` Erasure-Masking Theorem** (non-injective transitions destroy endpoint observability of upstream faults).
- **Experimental evidence (`NB2_FULL.json` GPU):** Localized `found_step = 2 == true_first_divergence` in exact logarithmic query counts: **`4`** queries (`L=8`), **`5`** (`L=16`), **`6`** (`L=32`), **`7`** (`L=64`), and cleanly detected `CE-19` (`masked_at_end = true`, endpoint-only monitor fails in `1` query).
- **Limitations:** Requires inspectable intermediate state representations or step checkpoints; endpoint-only monitoring cannot defeat `CE-19`.
- **Dependencies:** Trajectory state checkpoints or deterministic step replay.
- **Exact source implementation:**
  - `anra-hexcore`: `anra/core/hexcore_state.py` (`localize_fault_bisection`)
  - `neon/hexcore-grand-discovery`: `research/neon_hexcore_program/core/metacognition.py` (`counterfactual_bisection_localize`)
- **Integration & independent test protocol:** Use on long-horizon reasoning traces (`L >= 16`) to generate exact step-level error attribution rather than sparse terminal penalties. Verify via `python3 tests/test_hexcore_cycle6_pure.py` and `exp_nb2_interactions.py`.

#### `K-6.3` — Law III: Rollout-Calibrated Grounded POMDP Executive Control & Compositional Interface Contracts (`Thm 43, 46`)
- **Epistemic Status:** `[PROVEN-MATH]` *(Primary; Supporting: `[EMPIRICAL-SPECIALIZED]` 5-seed bridge `exp_v6_3B–C`)*
- **What it does:** Explains and fixes Hitchhiker Y7's learned stopping collapse (`0/320` vs `320/320` engineered) and resolves why individually accurate Reader, Memory, Executor, and Controller modules fail when composed end-to-end.
- **How it works:** `RolloutGroundedPOMDPController` combines (1) grounded structural verifier evidence (`has_edge`, `terminal_cert`, `conflict/cycle`, hard `CE-14` verifier-residual veto), (2) on-policy training on actual soft rollout states (eliminating teacher-forced exposure bias), and (3) cost-sensitive Bayes action selection over `{CONTINUE, STOP_ANSWER, REVISE, QUERY_INFO, ABSTAIN}`. Paired with 4 Compositional Integration Laws (rollout interface calibration, residual-delta scale isolation, conflict-free gradient projection, and verified canonical interfaces).
- **Mathematical foundations:** Exact $\mathbb{Q}$ proofs (`proof_gen_c_v6_theorems.py`): `Thm 43` / `CE-46` proves a teacher-forced separator (`-5 < 0` continue, `+5 > 0` halt) flips sign (`+1/2 > 0`) on valid soft rollout states (`norm=9/10`, diluted `max_match`), triggering premature halt -> non-terminal -> forced `ABSTAIN`, while grounded Bayes control lifts exact utility from `-1/5` to `+18/25`; `Thm 46` / `CE-49` proves two `100%` isolated modules collapse to `0%` under uncalibrated interface thresholds and negative joint gradient inner product (`g_A · (g_A + g_B) = -1 < 0`), cured by rollout calibration + orthogonal gradient projection.
- **Experimental evidence (5 seeds):** `exp_v6_3B`: `y7_teacher_forced` suffers `0.489` false abstention (`0.600` acc, `util=+0.351`), `internal_conf_only` fails CE-14 (`0.570` safe, `util=+0.143`), **`rollout_grounded_pomdp` achieves `1.000` acc, `0.000` false abstain, `1.000` CE-14 safe, `util=+0.730`**; `exp_v6_3C`: `naive_open_loop_e2e` collapses to `0.262` vs **`contract_verified_e2e = 0.975`**.
- **Limitations:** Safety against confident wrong attractors remains bounded by partial verifier coverage (`CE-18`); learning grounded verifiers in unstructured domains remains open `[UNRESOLVED]`.
- **Dependencies:** Pure Python (`hexcore_foundations.py`); aligns directly with `ExecutedMetacognitiveController` (`D04`) and Palantiri L8 `ClosedLoopReasonerProtocol`.
- **Exact source implementation:** `research/gen_c_v6_foundations/hexcore_foundations.py`, `proof_gen_c_v6_theorems.py`, `exp_v6_3_representation_invariance_and_control.mjs`.
- **Integration & independent test protocol:** Run `python3 -m unittest tests/test_gen_c_v6_foundations_pure.py`.

---

#### `K-6.4` — Policy Observability (`DEF-23` Cure), Factored Single-Crossing VoC (`D20`) & Causal Units-Swap Localization (`Thm 51, 53`, `CE-54`)
- **Epistemic Status:** `[PROVEN-MATH]` *(Primary; Supporting: `[EMPIRICAL-SPECIALIZED]` 5-seed bridge `exp_v8_1`, `[ENGINEERED-CAPABILITY]` opt-in PyTorch `FactoredVoCActionHead`)*
- **What it does:** Enforces strict public-observation-only metacognitive control (`TV == 0` on identical reachable observations across hidden regimes), proves the exact identical-$z$ minimax regret floor when price units are dropped (`CE-54`), and provides a value-calibrated single-crossing VoC head with causal units-swap localization and decomposed fallback-vs-crossover diagnostics.
- **How it works:** (1) `StrictPublicMetacognitivePolicy` accepts only a frozen `PublicPolicyObservation` (zero hidden regime/oracle access, repairing `DEF-23` in `exp_v5_4`); (2) `FactoredVoCActionHead` (`D20`) computes $s_{\text{QUERY}}(h, c) = b_Q(h) - \operatorname{softplus}(s) \cdot c$ and $s_a(h, c) = b_a(h)$, trained with **pre-fee expected-value supervision** `[R, R_abs, (2p-1)R, -(2p-1)R]` + unit-slope anchor + strict opposite-label crossing hinge (rejecting same-label broken pairs); (3) `decompose_voc_diagnostics` scores fallback accuracy separately from crossover MAE (with full-span missing-switch penalty) alongside `causal_units_swap_audit`.
- **Mathematical foundations:** Exact $\mathbb{Q}$ proofs (`proof_gen_c_v8_theorems.py`, `Thm 51`, `Thm 53A`, `CE-54`): identical representation $z$ across `c in {4/100, 104/100}` at `P(A)=3/5, R=±1, R_abs=1/10` enforces exact minimax regret `min(19/25, 6/25)/2 = 3/25 = 0.12` regardless of downstream MLP width; pre-fee value calibration sets exact crossing `c*(h) = R - max(R_abs, |2p-1|R) = EVPI`.
- **Experimental evidence (5 seeds, `exp_v8_1`, unseen novel stakes `{0.65, 1.45, 2.10, 3.20}`):** `cents_only_blind` (`CE-54`): `0.000` pair acc, `50.51c` regret, `0.000` causal flip; `free_matched_init` (`[-ln2,0,0,0]`): `0.857` pair, `0.714` fallback, `2.17c` regret; `factored_ce_only`: `1.000` monotone yet `12.94c` crossover MAE & `1.29c` regret (proving monotonicity alone != calibration!); **`factored_value_supervised` (`D20`)**: **`1.000` seen / `0.993` novel pair acc, `0.993` novel fallback, `1.000` monotone, `5.87c` crossover MAE, `0.13c` regret (`10×` below CE-only, `112×` below `cheap_fee_heuristic` `14.60c`), `1.000` causal units-swap flip**.
- **Limitations:** Single-query linear fee subtraction is provably suboptimal under 2+ imperfect sensors with a shared budget (`CE-56`, solved by `K-6.5`); full text-token S9/S20 GPU replication remains `[UNRESOLVED]`.
- **Dependencies:** Pure Python (`hexcore_voc_controller.py`) and optional PyTorch (`anra/core/hexcore_state.py::FactoredVoCActionHead`, preserves `use_hexcore=False`).
- **Exact source implementation:** `research/gen_c_v8_decision_voc/hexcore_voc_controller.py`, `anra/core/hexcore_state.py` (`FactoredVoCActionHead`), `research/gen_c_v8_decision_voc/exp_v8_1_factored_voc_and_causal_localization.mjs`, `gauntlet_hexcore_v8_pack.py` (`HX14`, `HX16`).
- **Integration & independent test protocol:** Run `python3 research/gen_c_v8_decision_voc/gauntlet_hexcore_v8_pack.py` and `python3 -m unittest tests/test_gen_c_v8_pure.py`.

---

#### `K-6.5` — Double-Bank CRN Advantage Estimation (`D21a`, `DEF-24`/`CE-55` Cure) & Multi-Sensor Shared-Budget Bellman VoC (`D21b`, `CE-56` Cure)
- **Epistemic Status:** `[PROVEN-MATH]` *(Primary; Supporting: `[EMPIRICAL-SPECIALIZED]` 5-seed bridge `exp_v8_2`)*
- **What it does:** Repairs both single-class stopping BCE collapse (`DEF-24`, X9 `6,144/6,144` positive labels) and single-bank max-of-noise optimism (`CE-55`) when learning stopping/intervention controllers from rollouts, and solves multi-sensor shared-budget sequential inquiry (`CE-56`) where myopic single-query linear fee heads choose the wrong first sensor.
- **How it works:** (1) `DoubleBankCRNAdvantageEstimator` (`D21a`) runs matched-branch Common-Random-Numbers paired rollouts across two independent banks—Bank 1 selects `j* = argmax_j D_j^{(1)}`, independent Bank 2 estimates unbiased `D_{j*}^{(2)}`—with tie margin masking and a hard two-class balance gate rejecting single-class batches before gradient updates; (2) `BellmanMultiSensorVoCPlanner` (`D21b`) & neural Bellman TD backup compute nonlinear continuation value $V^*(b, p, m)$ over remaining budget $b$ and posterior belief $p$.
- **Mathematical foundations:** Exact $\mathbb{Q}$ proofs (`proof_gen_c_v8_theorems.py`, `Thm 52`, `Thm 53B`, `CE-55`, `CE-56`): (a) single-class BCE has `dBCE/dh = sigmoid(h) - 1 < 0` everywhere; CRN cancels world variance `2 -> 0`; single-bank `E[max(D_1, D_2)] = +1/4` exact positive bias vs double-bank cross-fit `E[D_{j*}^{(2)}] = 0`; (b) for `p0 = 3/5`, `S1=(q=4/5, c=1/25)`, `S2=(q=19/20, c=33/100)`, `B=37/100`, myopic linear ranking selects `S2` (`57/100 > 56/100`), whereas exact Bellman DP selects `S1` first -> `STOP` on confirm / `BUY_S2` on contradict, achieving **`1527/2500 = 0.6108`** (`+4.08c` strictly above every one-shot or unconditional policy).
- **Experimental evidence (5 seeds, `exp_v8_2`):**
  - *Part A (CRN Advantage):* `legacy_single_class_bce` (`DEF-24`): `balGate = 0.00` (rejected), `acc = 0.572`, `reg = 9.22c`; `indep_rng_single_bank`: `nullBias = +0.6590`, `acc = 0.718`; `crn_single_bank_max` (`CE-55`): `nullBias = +0.2580`, `acc = 0.893`; **`double_bank_crn_d21`**: **`nullBias = +0.0100`, `balGate = 1.00`, `acc = 0.908`, `reg = 0.54c`**.
  - *Part B (2-Sensor Shared Budget):* `one_shot_no_query` `EV=24.00c`; `myopic_linear_fee_head` `EV=56.80c`, **`rev1stAcc = 0.000`**; `stale_obs_control` `EV=-5.60c`; **`neural_recurrent_bellman_voc`**: **`EV=59.93c`, `reg=0.10c`, `revReg=0.00c`, `rev1stAcc=1.000`** (exact DP `D21b`: `60.04c`).
- **Limitations:** Exact Bellman DP scales exponentially in sensor count without function approximation; neural Bellman TD scaling to multi-turn text-tool loops on S20/S50 GPU remains `[UNRESOLVED]`.
- **Dependencies:** Pure Python (`hexcore_voc_controller.py`); zero external dependencies.
- **Exact source implementation:** `research/gen_c_v8_decision_voc/hexcore_voc_controller.py` (`DoubleBankCRNAdvantageEstimator`, `BellmanMultiSensorVoCPlanner`), `exp_v8_2_double_bank_crn_and_two_sensor_bellman.mjs`, `gauntlet_hexcore_v8_pack.py` (`HX15`, `HX16`).
- **Integration & independent test protocol:** Run `python3 research/gen_c_v8_decision_voc/gauntlet_hexcore_v8_pack.py` and `node research/gen_c_v8_decision_voc/exp_v8_2_double_bank_crn_and_two_sensor_bellman.mjs`.

---

#### `K-6.6` — Grounded RLVR/GRPO Value-of-Compute Controller, Complete-Sequence `L04` EOS Decoding, `Curator v3` & `GAUNTLET v2` 9-Profile Bridge (Donor `D27`) — **Gen C-V10 §3/§5/§6 Upgrade**
- **Epistemic Status:** `[ENGINEERED-CAPABILITY]` *(Primary; Supporting: `[EMPIRICAL-SPECIALIZED]`; Readiness: `READY_NOW`)*
- **What it does:** Eliminates X9A Defects #4 and #6 by combining continuous high-entropy `Curator v3` generators + symbol/format-invariant `CanonicalOODFirewall`, complete-sequence `LegalSequenceDecoder` with explicit EOS log-probs (`0.0%` malformed syntax, fixing `L04`), real interactive `QUERY` execution trained via RLVR/GRPO (`ValueOfComputeController`), `10,000`-resample whole-pair bootstrap CIs, Palantiri L8 SHA-256 weight custody, and `GauntletBridgeV2` scoring all **9/9** `GAUNTLET v2` rating profiles.
- **How it works:** `Curator v3` hashes canonical task structures independent of symbol naming (`0` cross-split leakage) and samples the `[25%, 75%]` competence frontier paired with a uniform same-family control; `ValueOfComputeController` scores full legal strings including EOS (`<BOS> ... <EOS>`), executes real `QUERY` observations in `InteractiveObservationEnv` (zero oracle leakage), and updates via Phase-1 CE → Phase-2 GRPO on realized net utility.
- **Mathematical foundations:** Complete-sequence EOS likelihood ratio closes the `L04` prefix-scoring gap; whole-pair resampling preserves counterfactual pair correlation for valid 95% CIs (`N >= 96`).
- **Experimental evidence (`gen_c_v10_verification_results.json`, Gates `G6, G8, G9`):** `G6` (`Curator v3`): `0` overlap across all splits, renamed duplicate blocked, frontier sampler + uniform control verified; `G8` (`96`-pair zero-overlap counterfactual panel × `3` seeds `[7, 19, 41]`): **`rlvr = 100.0% [100.0, 100.0]`** vs same-weights fixed 1-shot legal decoder **`33.33% [23.96, 42.71]`**, **`C4-01` causal drop = `+66.67 pp`**, realized net utility rises `+0.147..+0.201` on every seed, `0.0%` malformed syntax; `G9` (`GAUNTLET v2`): **`9/9` rating profiles scored (`0` `None`), mean `98.99`**, `L04_EOS=True`, Palantiri L8 `zero_weight_mutation=True`.
- **Limitations:** Verified end-to-end on CPU prototype policies; raw-text LLM policy rollout integration awaits Elendril `S9/S20` GPU deployment.
- **Dependencies:** Pure Python stdlib (`curator_v3.py`, `grounded_voc_and_gauntlet_v2.py`).
- **Exact source implementation:** `research/gen_c_v10_nextgen/curator_v3.py`, `research/gen_c_v10_nextgen/grounded_voc_and_gauntlet_v2.py`, `research/gen_c_v10_nextgen/verify_gen_c_v10_all_gates.py`.
- **Integration & independent test protocol:** Run `PYTHONPATH=research/gen_c_v10_nextgen python3 research/gen_c_v10_nextgen/verify_gen_c_v10_all_gates.py`.

---

### Domain 7: Representation-Independent Benchmarks, Verification Shields & Observatory

#### `K-7.1` — `HEX-V3` Zero-Leakage 4-View Crossed Benchmark Suite
- **Epistemic Status:** `[ENGINEERED-CAPABILITY]` *(Gen C + Hitchhiker anti-shortcut design)*
- **What it does:** Evaluates genuine multi-hop compositional state tracking without surface shortcuts, renderer memorization, or train/test world leakage across 4 diverse computational families (`automata`, `register_alu`, `pointer_graph`, `dyck_stack`).
- **How it works:** Generates crossed 4-view families `(world_A / world_B) × (renderer_1 / renderer_2)` where `world_edit` is guaranteed to flip the exact target answer while `renderer_edit` preserves semantics under different formatting; computes a **5-stage process funnel** (`valid_state`, `view_acc`, `world_responsive_rate`, `renderer_invariance`, `4-view joint`) plus `top_pred_concentration`, and exports exact `intermediate_states[0..L]` for future trajectory-supervised training.
- **Experimental evidence (`NB1–NB4` GPU):** `audit_benchmark_integrity` verified **1,024/1,024 (100%)** public-oracle exactness and **0** canonical table overlaps across train/dev/confirm splits (after fixing `dyck_stack` overlap in commit `1fbd225`).
- **Limitations:** Current `NB3/NB4` training loops only consume the final answer token, leaving `intermediate_states[0..L]` unused—a key `Gen C-V3` opportunity.
- **Dependencies:** Pure Python + PyTorch collation.
- **Exact source implementation:**
  - `neon/hexcore-grand-discovery`: `research/neon_hexcore_program/benchmarks/identifiable_worlds.py` (`build_incontext_4view_family`, `audit_benchmark_integrity`, `stream_execution_batch`)
- **Integration & independent test protocol:** Any branch claiming compositional reasoning gains must report the full 5-stage process funnel (never single-view accuracy alone, which majority-token collapse can inflate to `18%–25%`).

---

#### `K-7.2` — Palantiri Level-7 Scientific Observatory & Forensic Causal Switch Harness
- **Epistemic Status:** `[ENGINEERED-CAPABILITY]` *(Palantiri `576322e9` + Gen C commit `395d52ec`)*
- **What it does:** Prevents silent numerical, statistical, and experimental-custody failures via static FP16 AST audits, CPU Half-precision forward/backward emulation, Truth Firewall leak checks, paired McNemar / 4-view cluster bootstrap / Holm-Bonferroni correction, `ConfirmLock` split custody, and isolated frozen causal interventions (`run_frozen_causal_suite`).
- **How it works:** Runs AST static inspection (`audit_fp16_autocast_source`) and CPU Half emulation before training, enforces strict split separation via `ConfirmLock`, isolates every runtime causal switch by traversing unique module objects (`_set_switch` / `_restore_switch`), and computes exact two-sided McNemar, 10,000-replicate paired family bootstrap, and Holm-Bonferroni adjusted p-values.
- **Experimental evidence:** Caught and prevented FP16 scan bugs at preflight (`u0000` passed all 9 architectures), caught `DEF-10` (the `_set_switch` causal leak on `NB4` that had fabricated `30.99%` raw confirm accuracy), and enabled exact forensic rescoring of all **43 GPU checkpoints** (`31` NB3 + `12` NB4).
- **Limitations:** Exact McNemar / paired bootstrap power still requires `>= 3` independent seeds and non-degenerate 4-view joint variance (`DEGENERATE_ZERO_VARIANCE` when both arms score `0/96`).
- **Dependencies:** Pure Python + PyTorch (`anra_v5.planthir.studio` optional for standalone CLI shields).
- **Exact source implementation:**
  - `neon/hexcore-grand-discovery`: `research/neon_hexcore_program/observatory.py` (`run_preflight_shields`, `run_frozen_causal_suite`, `compute_process_funnel`, `paired_statistical_report`, `holm_adjust_map`), `anra_v5/planthir/studio.py`
  - `neon/hexcore-grand-discovery`: `tools/analyze_gen_c_campaign.py`, `tools/rescore_nb4_graft_archive.py`
- **Integration & independent test protocol:** Run `run_preflight_shields` before any GPU launch and `test_frozen_causal_suite_restores_all_switches_and_isolates_fibers` after modifying any model wrapper.

---

#### `K-7.3` — Palantiri V9 6-Identity Replication Accounting & Cluster Effective Sample Size (`Thm 57`, `CE-61`, Donor `D23`) — **Gen C-V9 Audit Infrastructure**
- **Epistemic Status:** `[PROVEN-MATH]` *(Primary; Supporting: `[ENGINEERED-CAPABILITY]` zero-dep ledger, `[EMPIRICAL-SPECIALIZED]` 5-seed Monte Carlo `exp_v9_3`; Readiness: `READY_NOW`)*
- **What it does:** Implements Palantiri V9's (`palantiri 386c26f`, `REPLICATION_ACCOUNTING.md`) 6-identity canonical receipt contract and exact cluster-correlated variance / effective sample size accounting, preventing pseudoreplication false positives (A15/G-CORR) and deduplicating identical transformed-input inference without inflating sample size.
- **How it works:** Computes 6 separate typed SHA-256 identities (`treatment`, `stochastic_ancestry` split into `init_lineage(init_param_digest, parent_id)` + `data_stream`, `sampling`, `evaluation`, `execution`, `selection`), strictly excluding non-scientific fields (`job_id`, `attempt_id`, `timestamp`, `abs_path`, `worker_id`) from scientific digests. Enforces atomic reservation + single compare-and-swap (CAS) winner selection with crash-resume reconciliation (`reconcile_after_crash()`), rejects missing lineage anchors with explicit `UNKNOWN_DEPENDENCE` (`claim_unresolved=True`), detects copied initial weights with spoofed seed labels (`copied_init_with_varied_seed_detected`), and computes exact cluster $n_{\text{eff}}$ (`effective_sample_size_cluster`).
- **Mathematical foundations:** Exact $\mathbb{Q}$ covariance double-sum proof (`proof_gen_c_v9_theorems.py`, **Theorem 57 & `CE-61`**): for $n$ independent init groups each replicated $m$ times with correlation $\rho \in [0,1]$, $\operatorname{Var}(\bar{X}) = \sigma^2(1 + (m-1)\rho)/(nm)$, $n_{\text{eff}} = nm/(1 + (m-1)\rho)$, and naive SE underestimation factor $= \sqrt{1 + (m-1)\rho}$. For A15/G-CORR ($n=2, m=2, \rho=1$), exact variance inflation $= 2$, SE underestimation $= \sqrt{2} \approx 1.4142\times$, and $n_{\text{eff}} = 2$ (not `4`).
- **Experimental evidence (`exp_v9_3_results.json`, 5 seeds × 2,000 null trials at $\alpha=0.05$, & `HX19`):**
  - *A15/G-CORR (`n=2, m=2, rho=1.0`):* Empirical $\text{Var}/\text{Var}_{\text{naive}} = 2.008$ (theory `2.000`); naive $z$-FPR inflates `3.3×` to **`0.166`** (empirical naive $t$-FPR explodes **`6.5×`** to **`0.327`**!), while cluster-corrected $z$-FPR (`0.052`) and cluster-$t$ FPR (`0.049`) restore exact nominal calibration.
  - *Cluster (`n=4, m=3, rho=1.0`):* Naive $z$-FPR = **`0.254`** (`5.1×`), naive $t$-FPR = **`0.334`** (`6.7×`), vs calibrated cluster-corrected `0.048` / `0.050`.
  - *A13 Dedup Inference Cache:* `88` edited rows collapse to `32` unique evaluations (`63.64%` compute savings) while strictly reporting `effective_independent_items = 32` (`inflated_n_prevented = true`).
  - *Palantiri V9 Acceptance Suite (`HX19`):* Passes **`5/5`** specialist acceptance fixtures (A15/G-CORR + paired AdamW, checkpoint fork + spoofed seed-name detection, simultaneous worker CAS crash-resume with 0 double-billing, eval-swap rejection, missing-anchor `UNKNOWN_DEPENDENCE`).
- **Limitations:** Pure evaluation/accounting infrastructure; prevents statistical false positives and custody bugs across branches, does not modify model architectures.
- **Dependencies:** Zero external dependencies (Pure Python `hashlib` + `json` + `dataclasses`).
- **Exact source implementation:** `research/gen_c_v9_nonmarkovian_semigroup/hexcore_replication_ledger.py` (`CanonicalReceipt`, `ReplicationAccountingLedger`, `effective_sample_size_cluster`, `se_underestimation_factor`), `proof_gen_c_v9_theorems.py`, `exp_v9_3_replication_accounting_and_pseudoreplication.mjs`, `gauntlet_hexcore_v9_pack.py` (`HX19`).
- **Integration & independent test protocol:** Run `python3 -m unittest tests/test_gen_c_v9_pure.py` and `python3 research/gen_c_v9_nonmarkovian_semigroup/gauntlet_hexcore_v9_pack.py`.

---

## 3. Transferable Donor Registry (`D01–D27`)

Every donor below is ready for independent cross-branch reuse (zero full-branch merge required) with **honest readiness classification** distinguishing GPU-confirmed modules from static/prototype-verified modules pending owner Kaggle GPU replication:

| Donor ID | Symbol & Branch | Source Path | Readiness Tier | Best Target Architectures | Critical Prerequisite / Risk | Verification Command |
|---|---|---|---|---|---|---|
| **D01** | `LowRankSubspaceDSR` (`neon/hexcore-grand-discovery`) | `research/neon_hexcore_program/core/memory_dsr.py` | **CONDITIONAL_LAYERWISE_ONLY** *(X8 `CE-39` audit)* | Inside layerwise `N09-v5` adapters ONLY | **Do NOT deploy head-only** (`75 pp` X8 forgetting under trunk drift); pair with `enforce_nullspace_invariance_()` | `pytest research/neon_hexcore_program/tests/test_algorithms_dsr_metacog.py` |
| **D02** | `associative_affine_scan` & `multiplicative_reset_scan` (`neon/hexcore-grand-discovery`) | `research/neon_hexcore_program/core/parallel_scan.py` | **READY NOW (Drop-In Kernel)** | Any RNN, SSM, Hexcore, or Hitchhiker state core | Keep per-head $d_h \le 16$; FP32 enforced internally | `pytest research/neon_hexcore_program/tests/test_parallel_scan_and_geometries.py` |
| **D03** | `HexCoreMuonV3` & `WeylAmortizedSpectralGuard` (`anra-hexcore`, Thm 35; supersedes X8-slow `V2`) | `training/hexcore_muon.py` | **PROTOTYPE_VERIFIED_NEEDS_GPU_REPLICATION** | Recurrent/operator 2D matrices requiring spectral bounds | Use plain `AdamW` where no spectral cap is needed (`0.00000` MSE); `V2` caused `11x–29x` X8 slowdown; `V3` cuts checks `34.6x` with `0` violations | `python3 -m unittest tests/test_gen_c_v5_pure.py` |
| **D04** | `ExecutedMetacognitiveController` (`D04-v2`) & `VerifierResidualStoppingController` (`anra-hexcore`) | `anra/core/hexcore_state.py`, `research/neon_hexcore_program/core/metacognition.py` | **READY NOW (Closed-Loop Control)** | Tool-calling agents, Hitchhiker, Elendril inference loops | Must wire real non-zero partial verifier into execution loop (fixes X8 `DEF-22`); bounded by `CE-18`/`CE-19` | `python3 -m unittest tests/test_gen_c_v5_pure.py` |
| **D05** | `ContractiveOperatorBank` (`Delta1`, `Polar`, `Signed-L1`, `DualFiber`) (`neon/hexcore-grand-discovery`) | `research/neon_hexcore_program/core/geometries.py` | **CONDITIONAL (Pair with `N07-v5` & `N08-v5`)** | Compositional state blocks, world models | Match geometry to task (Thm 13 / CE-16); router collapse starves fibers if unpaired (`DEF-11/16`) | `pytest research/neon_hexcore_program/tests/test_parallel_scan_and_geometries.py` |
| **D06** | `Palantiri Observatory` + **`GAUNTLET HX01–HX19` Packs** + `HEX-V3` (`anra-hexcore`, `palantiri`) | `research/gen_c_v5_neural_bridge/gauntlet_hexcore_pack.py`, `research/gen_c_v7_breakthroughs/gauntlet_hexcore_v7_pack.py`, `research/gen_c_v8_decision_voc/gauntlet_hexcore_v8_pack.py`, `research/gen_c_v9_nonmarkovian_semigroup/gauntlet_hexcore_v9_pack.py` | **READY NOW (Audit Infra)** | All An-Ra branches (`Elendril`, `Hitchhiker`, `Hexcore`, `Palantiri`, `GAUNTLET`) | Register `HX01–HX19` (`19/19` dual-gate PASS; `6` already promoted in Palantiri GAUNTLET v2.0.0 `ceec62e`) + Palantiri L8/V9 contracts before GPU spend | `python3 research/gen_c_v5_neural_bridge/gauntlet_hexcore_pack.py && python3 research/gen_c_v7_breakthroughs/gauntlet_hexcore_v7_pack.py && python3 research/gen_c_v8_decision_voc/gauntlet_hexcore_v8_pack.py && python3 research/gen_c_v9_nonmarkovian_semigroup/gauntlet_hexcore_v9_pack.py` |
| **D07** | **Curator v2** (`CanonicalSplitCustody` + `AdaptiveEpistemicCurator` + `SNF/Hankel/RBA`, `anra-hexcore`) | `training/hexcore_curator.py` | **READY_SPECIALIZED (Zero-Dep Diagnostic)** | Structured dataset curation & preflight identifiability | Fixes X8 `DEF-21` split leaks & `CE-41` `5/138` identical-answer collisions; wins scarce `N=4`, saturates `N>=8` | `python3 -m unittest tests/test_gen_c_v5_pure.py` |
| **D08** | `repaired_continuous_sgrba` (`neon/hexcore-grand-discovery`) | `research/neon_hexcore_program/core/learning_algorithms.py` | **READY_SPECIALIZED** | Continuous coordinate-invariant diagnostics | Assumes near-orthogonal coordinate gauges | `pytest research/neon_hexcore_program/tests/test_algorithms_dsr_metacog.py -k sgrba` |
| **D09** | `ContextualDualConeExecutor` (`CDCE`) & `CDCEByteAdapter` (`neon/hexcore-grand-discovery`) | `research/neon_hexcore_program/core/contextual_compiler.py` | **CONDITIONAL (Pair with `N08-v5` / Competent Parent)** | Converged `Elendril X7B` graft; format-invariant hybrids | Do NOT train with final-token CE alone (`CE-32`) or format-shifted trace targets (`CE-40`) | `pytest research/neon_hexcore_program/tests/test_cdce_and_architectures.py` |
| **D10** | `NonDilutedCognitiveRouter` (`neon/hexcore-grand-discovery`) | `research/neon_hexcore_program/core/contextual_compiler.py` | **SUPERSEDED_BY_D13** | Legacy `QIOSv2`, `NeonCDCE` | Early polarization causes `DEF-11`/`CE-31` collapse; upgrade to `D13` (`ResidualCompetenceRouter`) | Log `alpha_mean` & `state_only` acc every eval |
| **D11** | `PointerRoPEModel` + `log_p_unified` Graft Interface (`Elendril` + `neon/hexcore-grand-discovery`) | `research/neon_hexcore_program/architectures/models.py`, `experiments/x7/models.py` | **READY_TRUNK** | Sequence-to-state readers, byte-level hybrids | Always calibrate `log_p_unified` via Soft-RMS before routing (`DEF-16`) | `pytest research/neon_hexcore_program/tests/test_cdce_and_architectures.py` |
| **D12** | `ARCTStateBlock` + Runtime C4-01 Causal Switches (`REG-03..07` Repaired, `anra-hexcore`) | `anra/core/hexcore_state.py`, `anra_brain.py` | **OPT_IN_PYTORCH_STATIC_QUALIFIED** | `CausalTransformerV2` (`use_hexcore=False` default preserved) | Pair with stream-isolated head (`CE-21`); never enable `allow_skip_slot` (`CE-27`) | `python3 -m unittest tests/test_gen_c_v4_pure.py` |
| **D13** | `ResidualCompetenceRouter` (`N07-v5` Thm 34 Soft-RMS Residual-Delta, `anra-hexcore`) | `anra/core/hexcore_state.py` | **PROTOTYPE_VERIFIED_NEEDS_GPU_REPLICATION** | Shared-backbone LM + State hybrids (`S20`/`S50`, `QIOSv2`) | Eliminates `CE-37` 80/20 syntax collapse & `DEF-16`; requires independent optimizer receipt (`DEF-17`) & C4-01 eval | `python3 -m unittest tests/test_gen_c_v5_pure.py` |
| **D14** | `LayerwiseGSNPAdapter` & `GSNPExpandableDSRLayer` (`N09-v5` Thm 36 All-Layer, `anra-hexcore`) | `anra/core/hexcore_state.py` | **PROTOTYPE_VERIFIED_NEEDS_GPU_REPLICATION** | Multi-layer continual Transformer backbones + multimodal unknown boundaries | Cuts trunk drift `359x` (`0.000` forget, beats larger replay `0.597` vs `0.511`); trades off `rank=4` peak plasticity (`0.597` vs `0.757`); needs Palantiri L8 `DynamicCapacityProtocol` | `python3 -m unittest tests/test_gen_c_v5_pure.py` |
| **D15** | `LatentInternalizedCDCE` & `AdaptiveFiberCDCE` (`N08-v5` Thm 37 Format-Invariant, `anra-hexcore`) | `anra/core/hexcore_state.py` | **PROTOTYPE_VERIFIED_NEEDS_GPU_REPLICATION** | Autonomous compositional transfer (`L=3 -> L=12+`) without trace format shift | Fixes `DEF-19` (`1.5x` weight no-op) & `CE-40` trace cliff; `1.000` autonomous `L=12` in bridge; requires training-time coprime latent targets | `python3 -m unittest tests/test_gen_c_v5_pure.py` |
| **D16** | `MuPBilinearConfig` & `SpectralFunctionPreservingExpander` (`Law I`, Thm 39–40, `anra-hexcore`) | `research/gen_c_v6_foundations/hexcore_foundations.py` | **PROTOTYPE_VERIFIED_NEEDS_GPU_REPLICATION** | Scaling `AvendiY6`/`Y8` & bilinear attention heads (`w=16..1B`) + zero-drift width growth | Eliminates `CE-42` $D^{3/2}$ logit shock (`182.7x` at `D=3091`) & `CE-43` dead-grad zero-pad; full 19.31M–1B GPU validation pending | `python3 -m unittest tests/test_gen_c_v6_foundations_pure.py` |
| **D17** | **Gen C-V6 Foundations Suite** (`FourCell`, `QuotientInferencer`, `RolloutPOMDP`, `CSB-CL`, `ActiveRank`, `EquivariantMeta`, `anra-hexcore`) | `research/gen_c_v6_foundations/hexcore_foundations.py` | **READY_SPECIALIZED** | Program learning, unseen-format readers, executive halting, continual shared-basis reuse, active data synthesis, bounded meta-learning | Pure-Python reference modules verified by 9 exact proofs (`Thm 39–47`) & 4 five-seed bridges (`CE-42..50`); neural GPU transfer pending | `python3 -m unittest tests/test_gen_c_v6_foundations_pure.py` |
| **D18** | `ProjectiveDeltaTombstoneMemory` (`PDTAM`) & `RecencySinkSoftmaxMemory` (`Thm 48 / Q-P1.2`, `anra-hexcore`) | `research/gen_c_v7_breakthroughs/hexcore_v7_mechanisms.py` | **PROTOTYPE_VERIFIED_NEEDS_GPU_REPLICATION** | Hitchhiker `Y8B` KV-bank & fixed-size associative state cores requiring overwrite, deletion & multi-hop erasure | Solves Y8B `0/384` `erase_relevant` & `221/384` `conflict_last_write` (`1.000` ortho / `0.9969` dense); exact $O(\log_2 T)$ parallel scan; GPU integration pending | `python3 -m unittest tests/test_gen_c_v7_pure.py` |
| **D19** | `LayerwiseCSBGSNPAdapter` (`N09-v6` Thm 50) & `bezout_transpose_factorize` (`Thm 49b`, `anra-hexcore`) | `research/gen_c_v7_breakthroughs/hexcore_v7_mechanisms.py` | **PROTOTYPE_VERIFIED_NEEDS_GPU_REPLICATION** | Deep multi-layer continual trunks (`T >> d/r`) & zero-step-label coprime-depth invertible operator learners | `0.8446` avg20 (`0.0000` forget/drift, `4.9x` compression) across `T=20` in `d=16`; Bézout-Transpose hits `1.0000` `L1..L32` (`0` step labels, bounded by `CE-52`); GPU scaling pending | `python3 -m unittest tests/test_gen_c_v7_pure.py` |
| **D20** | `FactoredVoCActionHead` & `StrictPublicMetacognitivePolicy` (`Thm 51/53`, `anra-hexcore`) | `anra/core/hexcore_state.py`, `research/gen_c_v8_decision_voc/hexcore_voc_controller.py` | **PROTOTYPE_VERIFIED_NEEDS_GPU_REPLICATION** | Single-query VoC action heads, tool-cost decision controllers, Elendril V9/V9.1 S9/S20 backbones | Enforces `TV == 0` public observability (`DEF-23`) & strict single crossing; MUST pair with pre-fee expected-value calibration (`0.13c` vs `1.29c` CE-only) & causal units-swap; single-query linear fee breaks on 2-sensor shared budget (`CE-56`); S9/S20 GPU replication pending | `python3 -m unittest tests/test_gen_c_v8_pure.py` |
| **D21** | `DoubleBankCRNAdvantageEstimator`, `BellmanMultiSensorVoCPlanner` & `VariableStakeUnitIdentifier` (`Thm 52/53b/54`, `anra-hexcore`) | `research/gen_c_v8_decision_voc/hexcore_voc_controller.py` | **PROTOTYPE_VERIFIED_NEEDS_GPU_REPLICATION** | Learned stopping/intervention rollouts (`DEF-24`/`CE-55`), multi-sensor shared-budget inquiry (`CE-56`), active unit discovery (`CE-57`) | Eliminates `+0.25` single-bank optimism & single-class BCE collapse; reverses myopic `S2` choice to exact Bellman `S1 -> cond S2` (`0.6108 > 0.57`); neural GPU text-loop replication pending | `python3 -m unittest tests/test_gen_c_v8_pure.py` |
| **D22** | `DifferentiableTombstoneStackGraphCore`, `group_catalyzed_semigroup_recover` & `DifferentiableTombstoneStackGraphBlock` (`Thm 55–56`, `anra-hexcore`) | `research/gen_c_v9_nonmarkovian_semigroup/hexcore_dtsg_and_semigroup.py`, `anra/core/hexcore_state.py` | **PROTOTYPE_VERIFIED_NEEDS_GPU_REPLICATION** | Non-Markovian stacks (`CE-59A/B`), shuffled multi-hop pointer graphs, Gauntlet 2.1 relevant-edit sensitivity (`CE-60`), & group-catalyzed semigroup discovery (`CE-52`) | Enforces exact Tombstone Margin Inequality (`3.9e-5` deleted mass, `0.9996` live mass, zero horizon drift) & `100%` Gauntlet 2.1 rel-edit in bridge; S20/S50 raw-text GPU replication pending | `python3 -m unittest tests/test_gen_c_v9_pure.py` |
| **D23** | `ReplicationAccountingLedger` & `CanonicalReceipt` (`Thm 57`, `CE-61`, Palantiri V9 `386c26f`, `anra-hexcore`) | `research/gen_c_v9_nonmarkovian_semigroup/hexcore_replication_ledger.py` | **READY_NOW** | All An-Ra training/eval runners (`Elendril`, `Hitchhiker`, `Hexcore`, `Palantiri`) | Zero external deps; passes `5/5` Palantiri V9 specialist fixtures (A15/G-CORR `n_eff=2`, spoofed-seed fork detection, CAS crash-resume, eval-swap rejection, `UNKNOWN_DEPENDENCE`) + A13 dedup cache | `python3 -m unittest tests/test_gen_c_v9_pure.py` |
| **D24** | `HexBlockV8`, `LatentRecurrentCore`, `FastDeltaKVMemory` (WY/Tombstone) & `MultiLayerSFPE` (`Thm V10-1`, `anra-hexcore`) | `research/gen_c_v10_nextgen/hexblock_v8.py` | **PROTOTYPE_VERIFIED_NEEDS_GPU_REPLICATION** | Native in-block `S9 -> S20 -> S50` hybrid backbones replacing X9A layer-0 bolt-on sidecars | Bans X9A Defects #1/#2; Blelloch `4.44e-16`, depth extrapolation `25% -> 100%`, WY FastDeltaKV `100%` vs `84.9%` RecencySink, 3-layer SFPE `0.0` drift; T4 FP16 CUDA benchmark pending | `PYTHONPATH=research/gen_c_v10_nextgen python3 research/gen_c_v10_nextgen/verify_gen_c_v10_all_gates.py` |
| **D25** | `HexCoreMuonV4` (2D/1D Decoupled + Per-Layer Weyl Caps) & `TwoPhaseTrainer` (Pure CE → RLVR/GRPO, `anra-hexcore`) | `research/gen_c_v10_nextgen/hexcore_muon_v4.py` | **PROTOTYPE_VERIFIED_NEEDS_GPU_REPLICATION** | `2k–10k`-step `S9/S20/S50` pretraining + post-training RLVR/GRPO | Un-starves X9A frozen gates (`0.503 -> 2.345`), enforces `tau_state <= 1.0` with `97.22%` Weyl SVD skip rate; T4 GPU convergence runs pending | `PYTHONPATH=research/gen_c_v10_nextgen python3 research/gen_c_v10_nextgen/verify_gen_c_v10_all_gates.py` |
| **D26** | `ContextualNullspaceProtector` (`CSB-GSNP v2`), `EpisodicReservoir` (`15%`) & `ContinualHexModel` Auto-`SFPE` (`Thm V10-2..4`, `CE-62..64`, `anra-hexcore`) | `research/gen_c_v10_nextgen/continual_csb_gsnp_v2.py` | **PROTOTYPE_VERIFIED_NEEDS_GPU_REPLICATION** | Multi-task continual `HexBlock-v8` SwiGLU/GLU models across sequential task switches | Requires multiplicative contextual gating (`CE-64`) & post-preconditioning projection (`CE-63`); hits `93.65%` Task-0 retention vs `76.08%` 15% replay-only & `50.14%` naive (`0.0` SFPE drift); GPU scaling pending | `PYTHONPATH=research/gen_c_v10_nextgen python3 research/gen_c_v10_nextgen/verify_gen_c_v10_all_gates.py` |
| **D27** | `CuratorV3`, `CanonicalOODFirewall`, `LegalSequenceDecoder` (`L04` EOS), `ValueOfComputeController` & `GauntletBridgeV2` (`9/9` Profiles, `anra-hexcore`) | `research/gen_c_v10_nextgen/grounded_voc_and_gauntlet_v2.py`, `research/gen_c_v10_nextgen/curator_v3.py` | **READY_NOW** | All Gen C-V10 / Elendril `S9/S20/S50` data generation, RLVR metacognition & GAUNTLET v2 evaluation | Zero external deps; `0` OOD overlap, `100.0%` vs `33.33%` 1-shot on `96`-pair × `3` seeds (`+66.67 pp` C4-01 drop, 10k bootstrap), `9/9` GAUNTLET v2 profiles (mean `98.99`, `0` `None`), Palantiri L8 `0` weight mutation | `PYTHONPATH=research/gen_c_v10_nextgen python3 research/gen_c_v10_nextgen/verify_gen_c_v10_all_gates.py` |

---

## 4. Compatibility & Interference Map

### A. Confirmed Synergies (Safe & Mutually Reinforcing)
1. **`HexCoreMuonV2` / `certified_v2` + Any Transformer / State Architecture (`NB1`, `NB2`):** Additive `+2.43 to +3.13 pp` accuracy gain and `2×` lower cross-seed variance when embeddings, readouts, and DSR parameters stay on `AdamW`.
2. **`LowRankSubspaceDSR` (`max_rank = 8..16`) + `AdamW` + `enforce_nullspace_invariance_()` (`NB2`):** Eliminates `CE-30` adaptive-optimizer leakage and unlocks `95%–100%` plasticity with `0.00%–0.17%` forgetting on orthogonal and moderately overlapping streams.
3. **`DualFiber` (`Polar L2` ⊕ `Delta1`) + `associative_affine_scan` (`NB1`, `NB2`):** Combines signed continuous transport and nonnegative discrete merges at $O(\log_2 T)$ depth without Theorem 13 geometry collision (`cos0_pol1_nd1` peaked NB2 factorial at `25.35%`).
4. **`PartialStructuralVerifier` + `VerifierResidualStoppingController` + `Symmetry-Twin VOI` (`NB1`, `NB2`):** Eliminates `CE-14` wrong-attractor halting (`+33.3 to +66.7 pp`) and queries only when ambiguity is cheap to resolve.
5. **`Varied` Distractor Curriculum (`Point-7`, `NB1`) + `PointerRoPE` / `QIOSv2` / `NeonCDCE`:** Eliminates brittle L2 local basins (`73% -> 100%` across 10/10 seeds) and lifts worst-seed L10 floor.

### B. Mutual Exclusions & Hard Incompatibilities (DO NOT COMBINE)
| Incompatible Pairing | Severity | Exact Failure Mechanism | Safe Alternative |
|---|---|---|---|
| **Residual Additive `HexCoreStateBlock` + Standard Transformer Attention** | **CRITICAL** | `CE-10` / Thm 15: $\rho^{2(L-1)}$ gradient starvation; disabling Attention *raises* L10 (`0.40 -> 0.53`). | Stream-isolated `MST` / `AR-CT` + separate `state_head` (`K-3.1`). |
| **`NonDilutedCognitiveRouter` Early Polarization (`0.05 * a * (1-a)`) + Slower Recurrent Core** | **CRITICAL** | `DEF-11` (`NB3`): Locks $\alpha \to 0.002–0.013$ (`100%` of checkpoints), starving `state_head` (`0` transport flips). | Warm-start `alpha = 1` or supervise `state_head` independently before unlocking $\alpha$. |
| **`HexCoreMuon` on Embeddings / Readouts / `MemorylessDSR` + Global `1.5` Spectral Cap** | **CRITICAL** | `DEF-07` (`Gen B O` & `NB1`): Jumps init loss `233 -> 238`, stalls convergence (`58.1%` vs `99.7%` at step 100). | Use `HexCoreMuonV2` parameter routing (`AdamW` for embeds/heads/DSR) + domain cap $\ge 2.5$. |
| **`AdamW` + `MemorylessDSR` Without Post-Step `enforce_nullspace_invariance_()`** | **CRITICAL** | `CE-30`: Adaptive coordinate rescaling leaks `0.8728` drift into protected nullspace. | Use `MemorylessDSRLayerV2` / `LowRankSubspaceDSR` (`K-5.1`, `K-5.2`). |
| **Standard Weight Decay + Any Dormant Nullspace Retention Layer** | **CRITICAL** | Thm 26: Un-gated WD decays dormant weights as $(1-\eta\lambda)^T$ (`0.1487` MSE amnesia). | Tag `no_standard_wd` or enable `activity_gated_wd=True`. |
| **Full-Rank `MemorylessDSR` + High-Rank Correlated Features (`rank -> d`)** | **HIGH** | Thm 19 (`NB2`): Total plasticity freeze (`new_acc = 0.00%–5.03%`). | Use `LowRankSubspaceDSR` (`max_rank <= 0.5*d`), `CSE` width expansion, or hybrid replay. |
| **Polar $\ell_2$ ($\sigma_{\max} \le 1$) + Discrete $k$-to-$1$ State Merges** | **HIGH** | Thm 13: Exact merge has $\|P\|_2 = \sqrt{k} > 1$; causes truncation MSE (`0.244` vs `0.0003` for `Delta1`). | Route discrete merges to `Delta1` fiber and rotations to `Polar` fiber (`DualFiber`). |
| **`StinespringCPTP` Density Transport + Signed Classical / $SO(3)$ Dynamics** | **HIGH** | `CE-15`: $\psi\psi^\top$ quotients out sign (`42%` sign acc) at $12\times$ FLOPs. | Use `PolarVectorStateBlock` (`O(d^2)`). |
| **`AR-CT` Softmax `skip` Slot Enabled by Default** | **HIGH** | `CE-27`: Operators collapse `100%` onto `skip` and hijack `reset_gate` (`0.45–0.88`). | Hard-disable `allow_skip_slot=False`. |
| **Purely Internal Halting Metric + Isomorphic Wrong Attractors** | **CRITICAL** | `CE-14` / Thm 12: `SWAP` isometry preserves all internal signals (`33.3%` acc on `ce18_adversarial`). | Pair with `PartialStructuralVerifier` (`N04`, `100%`). |
| **Single Final-Token CE Only + Multi-Hop `L=1..3 -> L=16` Induction** | **HIGH** | `NB3`/`NB4`: Induces marginal token-bias collapse (`top_pred_conc = 0.77–1.00`, `<= 25.5%` confirm). | Supervise intermediate trajectory states `intermediate_states[0..L]`. |
| **`CDCE` Grafting + Unconverged Parent (`< 80%` Base Competence)** | **HIGH** | `NB4`: Donor adapts into per-state logit bias offsets (`-2.08 pp`, `0%` joint), indistinguishable from sham bias. | Require `>= 80%` parent competence gate (e.g., Elendril `X7`) before grafting. |

---

## 5. Negative-Knowledge, Counterexample & Defect Registry

*Rule: No future branch may re-propose a mechanism broken by an entry below without explicitly addressing its root mathematical or engineering cause.*

### A. Complete Mathematical Counterexample Ledger (`CE-1` through `CE-57`)

| ID | Target Broken | Gen | Root Cause & Quantitative Witness | Current Cure / Status |
|---|---|---|---|---|
| **CE-1..6** | Naive linear GD, WD, balanced rank, homotopy | A (C1) | Scale nullity ($\gamma^*=(L/k)^{1/(L+2)}$), nuclear rank sabotage, centralizer torsion, $-I$ capture | Resolved by contractive cones & SNF diagnostics |
| **CE-7, 8** | Standalone `EndoPGC` on $C_4$ & noise $\sigma \ge 0.05$ | A (C2) | Centralizer reflection ambiguity; off-manifold noise blowup | Standalone PGC retired (`K-2.4`) |
| **CE-9** | Undamped Muon / $\rho(A)<1$ on non-normal monoid | A (C2) | Transient Jordan norm explosion (`9.25e14`; $\|J_4^{15}\|_2=1754.9$ at $\rho=0.85$) | Contractive cones + Certified Spectral Guard (`K-4.1`) |
| **CE-10** | Residual `HexCoreStateBlock` inside Transformer | A (C3) | $\rho^{2(L-1)}$ gradient starvation (`4.5e-7`); attention shortcut poisons L10 | Stream-isolated `MST`/`AR-CT` (`K-3.1`) |
| **CE-11** | Complex/Quantum $C_4$ gauge on $S_4$ | A (C4) | Skew-conference $C_4^2=-I$ gives 0 $L=2$ loss & 0 odd-depth accuracy | Real Dual-Cone + odd-depth/SNF witnesses (`K-1.1`) |
| **CE-12** | Standard ensemble QBC active learning | A (C4) | Collapsed ensemble prior yields `0` disagreement on hidden $C_4$ symmetry | `Symmetry-Twin` gauge challenger (`K-1.2`) |
| **CE-13** | Unsegmented $L \ge 2$ primitive recovery | A (C5) | $\mathbb{Z}_4$ & nilpotent product collisions make factors unidentifiable | Explicit witness / SNF audit (`K-1.1`) |
| **CE-14** | Label-free internal halting (`classify_halting_step`) | A (C5) | Exact $\mathbb{Q}$ `SWAP(p,1-p)` isometry preserves all internal trajectory metrics | `VerifierResidualStoppingController` (`K-6.1`) |
| **CE-15** | `StinespringCPTP` on signed/$SO(3)$ dynamics | A (C5) | Density map $\psi\psi^\top$ erases sign (`42%` sign acc, $12\times$ FLOPs, `1860×` MSE) | `PolarVectorStateBlock` / `DualFiber` (`K-2.1`) |
| **CE-16** | Nonnegative $\Delta_+$ / $\Delta_1$ on signed merges | A (C6) | Cone positivity excludes `-1`; signed $\ell_1$ needed (`0.077` vs `0.151` MSE in NB1) | Separate `signed_l1` fiber when signed merges occur |
| **CE-17** | Unanchored symmetric `RBA` | A (C6) | $|\operatorname{Aut}|=8$ enforces `0.25` alignment floor without symmetry-breaking anchors | Anchor-guided `RBA` (`K-1.3`) |
| **CE-18** | Incomplete partial verifier alone | A (C6) | Wrong attractors exist inside unmonitored subspace $V \setminus S^*$ | Pair verifier with verifier-respecting challengers (`K-6.1`) |
| **CE-19** | Endpoint-only error localization | A (C6) | Many-to-one state erasure masks upstream step-2 fault at final step $L$ | Intermediate checkpoints + `counterfactual_bisection_localize` (`K-6.2`) |
| **CE-20** | Sub-Hankel latent width $r < \operatorname{rank}(H)$ | A (C6) | Eckart-Young approximation floor makes exact realization impossible | Check `exact_hankel_rank_q` before sizing state dim (`K-1.1`) |
| **CE-21** | Shared LM / State readout head (`lm_head`) | A (C7) | Shared projection leaks `1/262,145` LM interference into compositional state | Separate `S_lang` and `S_state` heads (`K-3.1`) |
| **CE-22** | `SQFL` on disconnected composition graph | A (C7) | Disconnected bipartite `[3,2]` leaves unidentifiable component gauge | Connectivity check prior to `SQFL` (`K-4.2`) |
| **CE-23** | `Koopman-SQFL` on chaotic maps (`r=3.9`, $z^2+c$) | A (C7) | No finite invariant polynomial subspace (`4,410` MSE at `L=8` in NB1) | Restrict Koopman lifting to non-chaotic conjugable flows (`K-4.2`) |
| **CE-24** | Continuous `SG-RBA` on commuting $SO(2)^2$ | A (C7) | Unfixed eigenplane rotation; C7 2-anchor heuristic gave `0.6957` err | Repaired Procrustes `repaired_continuous_sgrba` (`0.0000` err in NB1, `K-1.3`) |
| **CE-25** | Legacy `ones`-seeded 1-step spectral guard | A (C4P) | $W^\top\mathbf{1}=0$ hides $\sigma_{\max}=10$ (`0.0` reported → `4.35e11` `L=64` blowup) | Certified Hölder-SVD Guard (`K-4.1`, `100%` caught) |
| **CE-26** | Memoryless DSR on contradictory identical inputs | A (C4P) | Deterministic contradiction without context enforces `0.50` accuracy ceiling (`err_sq >= 2`) | Irreducible limit; requires context token / task cue |
| **CE-27** | Softmax `skip` slot in `AR-CT` | A (Pt7) | `100%` operator collapse onto `skip` + `reset_gate` hijacking (`0.45–0.88`) | Hard-disable `allow_skip_slot=False` (`K-3.1`) |
| **CE-28** | Fixed-slot unlabeled distractors (`L <= 2`) | A (Pt7) | Distractors absorb hidden conjugation permutation $P \neq I$ | Token-anchored routing + `varied` distractor curriculum (`K-3.3`) |
| **CE-29** | Static $K$-matrix operator bank on in-context worlds | **C (Gen C)** | Fixed $K=8$ global matrices cannot represent episode-specific rules ($|S_4|=24$, $|S_{16}|\approx 2\times 10^{13}$) | Contextual Dual-Cone Compiler (`CDCE`, `K-2.3`) |
| **CE-30** | `AdamW` & unprojected `CSE` on `MemorylessDSR` | **C (Gen C)** | Coordinate-wise `exp_avg/sqrt(v)` leaks `0.8728` drift; unprojected `CSE` shifts $\|h\|_2$ (`1.535`) | `MemorylessDSRLayerV2` `enforce_nullspace_invariance_()` + $\ker(Q_1)$ CSE rows (`K-5.1`) |
| **CE-31** | Coupled `0.05 * alpha * (1 - alpha)` router polarization | **C-V3** | Traps `alpha -> 0` (`+391/10000 > 0`) even vs 100%-perfect `state_head`; `198×` gradient starvation (`Thm 28`) | `DecoupledCompetenceRouter` (`N07` / `D13` / `K-3.5`, `1.0000` 5/5 seeds) |
| **CE-32** | Terminal-only `L=3/6` CE on periodic operators | **C-V3** | `I^3 = P^3` (`P^6 = I`) achieves `0` terminal loss & `0/3` unseen `L=16` (`0.00%` 4-view joint in Exp 2) | `TrajSup-CDCE` (`N08` / `K-2.5`: `step1_sq_err = 6 > 0`, `67.5%` L3 / `49.5%` L32 OOD) |
| **CE-33** | Zero-task-ID continual separation under $P_1 \equiv P_2$ | **C-V3** | Identical full input distributions with contradictory labels enforce `min_err_sq = 2` (`Thm 30`) | Sharp boundary; `GSNPExpandableDSRLayer` (`N09-v4` / `D14` / `K-5.3`) solves all distinguishable full-rank & zero-mean anisotropic regimes |
| **CE-34** | Global hidden normalization under dynamic width expansion | **C-V4** | Adding active `h_new` with `W2_new = 0` shrinks old logits from `3` to `15/13` (`drift^2 = 576/169`, `DEF-13`) | Theorem 31 **Blockwise-Normalized Readout** (`drift^2 = 0` identically in `GSNPExpandableDSRLayer` `N09-v4`) |
| **CE-35** | Pure-shortcut observability barrier ($\rho = 0\%$) in passive routing | **C-V4** | When `lang` shortcut has `0%` error on training distribution, BOTH coupled & passive `N07` receive exact `0` state signal (`Thm 32`) | Active Shortcut Querying (`propose_active_shortcut_query()`, rescues `23.0% -> 85.3%` L10 at `rho = 0%`) |
| **CE-36** | Non-coprime intermediate step supervision ($\gcd(t, m) > 1$) | **C-V4** | Over $\mathbb{Z}_6$ at `L=6`, step-2 leaves `2` indistinguishable ops (`34.7%` L32) and step-3 leaves `3` ops despite equal `2.0 tgt/ex` budget (`Thm 33`) | Coprime step supervision ($\gcd(t, m) = 1$, e.g., `t=1`: `97.8%` L32 at `3×` fewer labels than full traj) |
| **CE-37** | Convex router mixing on 80–95% syntax / 5–20% comp LM streams | **C-V5** | Exact $\mathbb{Q}$ expected `dL/dalpha = +22/125 > 0` drives `alpha -> 0.005` in X8 `H7`/`G-FEEDBACK`/`H-S50-INT` (`Thm 34`) | `ResidualCompetenceRouter` (`N07-v5` / `D13`): `0` syntax gradient, `-12/25 < 0` lifts `alpha`; `compL4=0.728` / `drop=0.558` |
| **CE-38** | Uncertified naive periodic-$K$ spectral clipping | **C-V5** | Periodic-16 clipping breaches `tau=1.0` on 15/16 steps (`max sigma = 19/4 = 4.75`, `110.2/180` violations in Exp V5-1B1) (`Thm 35`) | `WeylAmortizedSpectralGuard` / `HexCoreMuonV3` (`c_NS = 5/4`): **exact `0` violations**, `34.6×` fewer checks on typical ceiling |
| **CE-39** | Head-only N09 DSR under unconstrained shared neural trunk | **C-V5** | Exact $\mathbb{Q}$ witness: `0` head drift on `Q_old` (`4.61e-9` in X8) yet **`100%` (`1`) Task-0 output error** & `75.0 pp` X8 forgetting (`Thm 36`) | `LayerwiseGSNPAdapter` (`N09-v5` / `D14`): cuts trunk drift `359×`, `0.000` forgetting, beats strictly larger replay (`0.597` vs `0.511`) |
| **CE-40** | Format-shifted trace imitation (`STEP1..STEPL ANSWER:val`) vs autonomous transfer | **C-V5** | Trace length `8*L + 10` truncates at `L=4` (`42 > 32`), reproducing X8 `31.25% -> 1.04%` transfer cliff (`0.000` in Exp V5-2) (`Thm 37`) | `LatentInternalizedCDCE` (`N08-v5` / `D15`): identical autonomous terminal format + training-only coprime latent probe (`1.000` at `L=12`) |
| **CE-41** | Degenerate counterfactual pairs with identical answers (`y_a == y_b`) | **C-V5** | `DBL(0) == NEG(0) == 0` (`5/138 = 3.62%` of X8 depth-1 pairs) yields `0` bits EIG (`Thm 38`) | `AdaptiveEpistemicCurator` (`D07`): strict `y_a != y_b` verification (`0` degenerate pairs) + `CanonicalSplitCustody` (`0` leaks) |
| **CE-42** | Constant-LR AdamW bilinear width explosion & `1e-7` clamp starvation | **C-V6** | Aligned AdamW induces $\Theta(\eta D^{3/2})$ (`182.7×` at `D=3091` vs `d=96`) logit shock -> `p_wrong=0.9998`, `clamp_min(1e-7)` zero-grad & `99.98%` redundant nullspace (`Thm 39`, Hitchhiker Y8) | `MuPBilinearConfig` (`D16`): unit embeddings + QK-RMSNorm + `lr_W = lr_0/D` (`1.000` across `w=16..768`) |
| **CE-43** | Symmetric zero-pad width expansion dead-gradient symmetry trap | **C-V6** | Setting `E_new=0, W_Q_new=0, W_K_new=0` preserves step-0 output but leaves exact `0` gradient on all new parameters forever (`Thm 40`) | `SpectralFunctionPreservingExpander` (`SFPE` / `D16`): orthogonal `E_new`, `W_Q_new=0`, full-rank `W_K_new!=0` (`0` drift, nonzero step-1 grad, `1.000` old / `0.967` new) |
| **CE-44** | 1-bit opposite-answer program twins enable exact `1/2` parity shortcut | **C-V6** | Flipping 1 bit & always flipping output forces `parity(x) XOR parity(x') == y XOR y'` -> instruction-ignoring parity hits exact `1/2` (`193/384` in Hitchhiker Y8, `Thm 41`) | `FourCellProgramOrthogonalizer` (`D17`) + latent step factorization (parity `0.000`, learner `1.000` on 4-cell depth-4) |
| **CE-45** | Zero-shot surface-syntax reversal collapse & bare-chain shift involution | **C-V6** | Fixed `FWD_LAST` reader fails `REV_LAST` (`0/384` Y8); on bare unsegmented chains `[(A,B),(B,C)]`, 1-token pair shift creates exact `(FWD,LAST) <-> (REV,FIRST)` involution (`Thm 42`) | `QuotientConventionInferencer` (`D17`): 1 grounded demo with flanking distractors or clause segmentation uniquely pins all 4 conventions (`1.000`, `0.00` ambiguity) |
| **CE-46** | Teacher-forced halting boundary collapse on soft rollout states | **C-V6** | Linear halt head trained on 1-hot states (`norm=1`, `max_match~9.5`) flips sign (`+1/2>0`) on valid soft rollout states (`norm=0.9`, diluted `max_match`), causing premature halt -> `ABSTAIN` (`0/320` Hitchhiker Y7, `Thm 43`) | `RolloutGroundedPOMDPController` (`D17`): on-policy rollout training + grounded structural verifier + Bayes utility (`1.000` acc, `0.000` false abstain, `1.000` CE-14 safe) |
| **CE-47** | Static orthogonal nullspace exhaustion at `T = d/r` tasks | **C-V6** | Freezing `r` orthogonal dimensions per task exhausts ambient `d` in `d/r` tasks (`0` free dims, `0.000` plasticity on late tasks, `Thm 44`) | `SharedBasisConsolidator` (`CSB-CL` / `D17`): consolidates shared basis `U` (`0.986` across 10 tasks in `d=12`, `+0.802` 5-step forward transfer, bounded by Eckart-Young floor) |
| **CE-48** | Fixed-dataset rank underdetermination (zero train MSE, arbitrary transfer error) | **C-V6** | Repeating rank-deficient fixed graphs (`r_data < r_algo`) leaves `m(m-r_data)` zero-loss shortcuts (`0.00000` train MSE, `0.075` 4-hop transfer; Hitchhiker `0/192 -> 192/192`, `Thm 45`) | `ActiveInformationRankSampler` (`D17`): orthogonal-complement + D-optimal Fisher balancing (`1.000` at `N=8`, exact `H_m` speedup over random fresh) |
| **CE-49** | `100%` isolated Module A + `100%` isolated Module B -> `0%` naive composition | **C-V6** | Soft calibrated outputs (`p_A=(3/5,2/5)`) fail uncalibrated oracle threshold (`4/5`), and opposing joint gradients (`g_A·(g_A+g_B)=-1<0`) destroy Module A (`Thm 46`) | 4 Compositional Integration Laws (rollout interface calibration + conflict-free gradient projection + verified canonical contracts: `0.262 -> 0.975` E2E) |
| **CE-50** | Unconstrained coordinate meta-optimizer divergence under permutation | **C-V6** | Per-coordinate meta-LR `H_train^{-1}` gets `0.00000` meta-train loss yet hits spectral radius `rho=3` (`10000.0` blowup) on permuted tasks & wider widths (`Thm 47`) | `EquivariantMetaUpdateRule` (`D17`): `O(1)` permutation/scale-equivariant rule passing 3-Axis Transfer Certificate (`9.4×`, `21.3×`, `5.3×` lower loss than Adam across all 3 axes) |
| **CE-51** | Position-free closed-world softmax & additive linear attention on overwrite/erasure | **C-V7** | Content-only softmax ties duplicate keys (`tie_gap=0` -> Hitchhiker Y8B `221/384`) & has `0` null mass (`0/384` erase); additive state $M+=vk^\top$ leaves exact ghost `diff^2=2` (`Thm 48`) | `ProjectiveDeltaTombstoneMemory` (`PDTAM` / `D18`, `1.000` ortho / `0.9969` dense, exact $O(\log_2 T)$ scan) & `RecencySinkSoftmaxMemory` (`D18b`, `1.000` all 6 ops) |
| **CE-52** | Unsupervised coprime-depth ($L \ge 2$) recovery on non-invertible absorbing semigroups | **C-V7** | Exact 3-state witness $T_1 \neq T_2$ (`0->1->2->2` vs `0->2, 1->2, 2->2`) satisfies $T_1^L = T_2^L$ for EVERY $L \ge 2$ (`L1=0.6667` without `L=1` vs `1.000` with `L=1`, `Thm 49`) | Exact algebraic boundary: `bezout_transpose_factorize` (`Thm 49b`, `1.000` `L1..L32` zero step labels) solves invertible/group dynamics; `detect_semigroup_absorption_risk()` flags non-invertible semigroups needing `L=1` |
| **CE-53** | Unfrozen shared-basis / naive shared-LoRA continual fine-tuning | **C-V7** | Updating shared atom $B_1 \mapsto B_1 + \frac{1}{2} B_2$ on Task 2 leaks exact `5/4` Layer-1 drift into Task 1 and amplifies `4×` (`5`) through Layer 2 (`0.2953` forget in `exp_v7_3`, `Thm 50`) | `LayerwiseCSBGSNPAdapter` (`N09-v6` / `D19`): frozen consolidated shared basis + novelty-triggered atoms + per-task $O(k)$ coeffs (`0.8446` avg20, `0.0000` forget/drift, `4.9×` compression) |
| **CE-54** | Representation-blind VoC controller dropping price units (cents-only) | **C-V8** | Identical $z$ across `c in {4/100, 104/100}` at `P(A)=3/5, R=±1, R_abs=1/10` forces minimax regret floor `min(19/25, 6/25)/2 = 3/25 = 0.12` regardless of downstream width (`0.000` pair acc, `50.51c` regret in `exp_v8_1`, `Thm 51`) | Full-units representation + `FactoredVoCActionHead` (`D20`, `0.13c` novel regret, `1.000` causal units-swap flip) + `HX16` |
| **CE-55** | Single-bank max-of-rollout advantage estimation on null interventions | **C-V8** | Selecting `j*` and valuing `D_{j*}` on the SAME rollout bank gives exact `E[max(D_1, D_2)] = +1/4` optimism bias (`+0.2580` in `exp_v8_2`, `Thm 52`) | `DoubleBankCRNAdvantageEstimator` (`D21a`): Bank 1 selects `j*`, independent Bank 2 evaluates `E[D_{j*}^{(2)}] = 0` (`+0.0100` empirical, `HX15`) |
| **CE-56** | Myopic single-query linear fee subtraction on 2-sensor shared-budget inquiry | **C-V8** | On `p0=3/5, S1=(4/5, 1/25), S2=(19/20, 33/100), B=37/100`, myopic linear picks `S2` (`57/100 > 56/100`, `0.000` reversal-zone acc), missing conditional `S1 -> cond S2` (`1527/2500 = 0.6108`, `+4.08c` gain, `Thm 53b`) | `BellmanMultiSensorVoCPlanner` (`D21b`) & neural Bellman TD (`EV=59.93c`, `1.000` reversal 1st-action acc, `HX16`) |
| **CE-57** | Fixed-prize unit identification ($R = 100, R_{\text{abs}} = 10$) over $g_u(w,f)=uw+f$ | **C-V8** | All `111` rules $u \ge 90$ never buy for any $w \ge 1, f \ge 0$ -> hard ceiling `90/201` unique rules (`89/201` at `k=8`, `0.733` transfer in `exp_v8_3`, `Thm 54`) | Variable-stake active bisection (`201/201` in `<= 8` offers) + counterfactual distractor-invariant neural transfer (`0.947` clean, `0.923` 5× OOD distractors, `0.944` reversal) |
| **CE-58** | Purely-singular multi-generator semigroup $\{A, B\}$ with shared absorbing image | **C-V9** | Distinct generators $A_1 \ne A_2$ collide identically on **100% of all $L \ge 2$ words** over $\{A, B\}$ (`100%` collision in `exp_v9_1`, `Thm 55`) | Observe alongside an invertible catalyst $G$ at coprime depths (`group_catalyzed_semigroup_recover` `D22a`: `100%` `L=1` & `(H*T)^4`) or flag via `detect_purely_singular_barrier()` (`HX17`) |
| **CE-59** | Fixed-dimension linear recurrence (`CE-59A`) & recency softmax without tombstones (`CE-59B`) on LIFO stacks | **C-V9** | Depth-$h$ binary LIFO stack requires Hankel rank $\ge 2^h$ (`0.0%` at $h=16,32$ for $d=8$); recency softmax without tombstones gives popped ghost weight $w_{\text{ghost}} = 0.832 > 0.5$ (`13.3%` at $h=16$, `Thm 56`) | `DTSG-Core` (`D22`) pointer-indexed slots + horizon-independent differentiable associative tombstone masking (`100%` at $h=4..32$, `HX18`) |
| **CE-60** | Gauntlet 2.1 stale-evidence mirage (`Elendril 19a3e69`) | **C-V9** | Answering from unedited base evidence yields `192/256 = 75.0%` view acc, `32/64 = 50%` problem acc, yet **`0/64 = 0.0%`** relevant-edit responsiveness (`exp_v9_2`, `Thm 56`) | `DTSG-Core` (`D22`) associative tombstone overwrite/deletion (`100%` view, paired, irrel-edit, and `100%` rel-edit responsiveness; `3.9e-5` deleted live mass, `HX18`) |
| **CE-61** | Cluster pseudoreplication treating correlated retries/forks as independent draws (`Palantiri V9 386c26f`) | **C-V9** | On A15/G-CORR ($n=2, m=2, \rho=1$), naive job-count SE underestimates true SE by exact $\sqrt{2} \approx 1.4142\times$, inflating $n_{\text{eff}}$ `2 -> 4` and empirical null FPR `3.3×` (`z: 0.166`) to `6.5×` (`t: 0.327`, `exp_v9_3`, `Thm 57`) | `ReplicationAccountingLedger` (`D23`): 6-identity canonical receipts, exact $n_{\text{eff}} = nm/(1+(m-1)\rho)$, CAS crash-resume & `5/5` Palantiri V9 acceptance fixtures (`HX19`) |
| **CE-62** | Zero-padding prior-task nullspace basis `U` after SFPE width expansion | **C-V10** | Newly added SFPE neurons activate on Task-0 inputs (`h_new(x_0) != 0`), so unconstrained `W2_new @ h_new(x_0)` drops Task-0 retention to `61.35%` despite `0.0` drift at expansion (`Thm V10-3a`) | Rebuild full-width contextualized basis `U` on `h_full(x_past)` immediately after SFPE expansion and refresh periodically (`D26`) |
| **CE-63** | Applying `CSB-GSNP` nullspace projection BEFORE Adam diagonal preconditioning | **C-V10** | Coordinate-wise scaling $D^{-1} = \operatorname{diag}(1/(\sqrt{\hat{v}}+\epsilon))$ rotates orthogonal gradient $P_\perp(g_{\text{new}})$ right back into $\operatorname{span}(U)$ (`Thm V10-3b`) | Split new-task vs 15% replay Adam streams and project **post-preconditioning** $\Delta W_{2,\text{new}} \leftarrow P_\perp(\Delta W_{2,\text{new}}^{\text{Adam}})$ (`D26`) |
| **CE-64** | Linear nullspace continual projection on purely additive `tanh(W_c c + W_z z)` blocks | **C-V10** | Shared content Jacobian $\partial h/\partial z \approx W_z$ across tasks forces any linear projector blocking $h(x_0)$ to annihilate future-task content gradients (`Task 3 -> 26.7%`, `Thm V10-4`) | Multiplicatively gated contextual blocks (`HexBlock-v8` SwiGLU/GLU: $\mathcal{C} \otimes \mathcal{Z}$) + auto-SFPE (`93.65%` Task-0 retention, `78.82%` all-4 mean, `D26`) |

### B. Refuted Hypotheses & Dead Ends (`FH-01` through `FH-08`)
- **`FH-01` (Universal Single-Geometry Contraction):** Refuted by Theorem 13, `CE-15`, `CE-16`, and NB1 8-Geometry GPU bakeoff. No single norm ball handles both orthogonal rotations and $k$-to-$1$ merges.
- **`FH-02` (Residual Sidecar Composition in Transformers):** Refuted by `CE-10`, C4-01 causal intervention, and Gen B `0/6,144` flips. Adding a recurrent sidecar into an existing residual stream starves the recurrent core.
- **`FH-03` (Label-Free Internal Confidence / Contraction Halting):** Refuted by Theorem 12 (`CE-14`), Cycle 5 audit (`100% -> 75%` labeled `IMPROVING`), and NB2 (`33.3%` vs `100%` verifier-grounded).
- **`FH-04` (Full-Rank Nullspace Projection Alone Solves Continual Learning):** Refuted by Theorem 19 and NB2 GPU (`dsr_v2` froze plasticity to `0.0%–5.0%` new acc as `rank(Q1)` accumulated; requires bounded-rank `N03` or `GSNPExpandableDSRLayer`).
- **`FH-05` (Final-Token CE on `L=1..3` Induces Zero-Shot `L=16` Execution):** Refuted across all 5 architectures and 43 checkpoints in Gen C `NB3` and `NB4` (`<= 27.9%` dev, `<= 25.5%` confirm, `0%–2.8%` 4-view joint).
- **`FH-06` (Unresidualized GRU Recurrence in Elendril `X2` / `HitchhikerHexcore` Without Step Supervision):** Refuted by Elendril `X2` (`U-k` `0.36%`) and Gen C `NB3` (`hitchhiker_hexcore` locked 100% onto `'A'` across all 7 runs).
- **`FH-07` (Post-Hoc Algebraic `PGC` Fixes Neural Quasi-Involution Saddles):** Refuted by Theorem 9 (`aperiodic_n8` $\lambda_{\min} \ge 0.235$).
- **`FH-08` (Finite-Degree `Koopman-SQFL` Handles Chaotic Maps):** Refuted by `CE-23` and NB1 GPU (`4,410` MSE at `L=8`).

### C. Forensic Implementation & Experimental Defects Ledger (`DEF-01` through `DEF-24` & `REG-01` through `REG-07`)

| Defect ID | Branch / Campaign | Exact Bug Discovered | Scientific Impact | Status |
|---|---|---|---|---|
| **DEF-01** | `anra-hexcore` (`training/anra_optimizer.py:25`) | `_is_muon_param` checked `p.dim() != 2`, excluding 3D/4D HexCore operator banks | Operator banks silently bypassed Muon & spectral guards | `[REPAIRED]` (`p.dim() < 2`) |
| **DEF-02** | `anra-hexcore` (`hexcore_state.py:1109`) | `ARCTStateBlock` named cache methods `enable_cache` instead of `enable_state_cache` | Broke `CausalTransformerV2.enable_kv_cache()` | `[REPAIRED]` |
| **DEF-03** | `anra-hexcore` (`hexcore_state.py:387`) | `StinespringCPTPStateBlock` sliced `inject[:, t, 0]` (5D → 3D crash) | Forward pass `RuntimeError` | `[REPAIRED]` |
| **DEF-04** | `anra-hexcore` (Cycle 6 vs Cycle 7 `exp1`) | Cycle 7 omitted Cycle 6's `MirrorU` PRNG draw, shifting initialization trajectory | Reported `1.000` instead of faithful `0.7813` baseline | `[DOCUMENTED]` (raw files preserved) |
| **DEF-05** | Gen B (`hexcore-grand-validation`) | Tied unscaled embedding init (`std=1.0`, `first_loss = 233..332`) + `0.58^t` reset decay | Locked native `S3/S9/S20` models into `~6%` constant-token collapse | `[REPAIRED]` in Gen C (`std <= 0.02`, `reset_bias = -4.0`) |
| **DEF-06** | Gen B (`public_machine`) | `policy="random"` left `53.6%` automata transitions unidentifiable | Native Gen B benchmarks unsolvable even by an oracle | `[REPAIRED]` in Gen C (`HEX-V3` `1,024/1,024` exact) |
| **DEF-07** | Gen B (`O-certified`) | Placed `MemorylessDSR.w1/w2` inside Muon at AdamW LR + global `1.5` cap | Spiked loss `233 -> 238`, caused `4.59%` vs `6.84%` AdamW | `[REPAIRED]` in Gen C (`HexCoreMuonV2`) |
| **DEF-08** | Gen B (`scientific_worker.py` `R` arms) | `token_embed.mean(1)` feature mismatch + post-step projection + WD overwrite | Latent DSR failure (masked because parents failed 85% gate) | `[REPAIRED]` in Gen C (`MemorylessDSRLayerV2`) |
| **DEF-09** | Gen B (`S` learning curves & cross-scale QIOS) | Overwrote single `curve_predictions.jsonl`; byte-identical QIOS preds across `S3/S9/S20` | Curve checkpoints unrescorable; cross-scale constant collapse | `[REPAIRED]` in Gen C (per-checkpoint hashes & archives) |
| **DEF-10** | Gen C (`observatory.py::_set_switch` pre-`395d52ec`) | Iterated `[model, *model.modules()]`, leaking `disable_donor=True` / `disable_state_transport=True` into `confirm` | Fabricated fake `30.99%` raw confirm on `NB4` `graft_cdce` & shifted `qios_v2` `invert_router` by `-20.1 pp` | `[REPAIRED]` (`395d52ec`; all 43 checkpoints rescored) |
| **DEF-11** | Gen C (`NB3` `NonDilutedCognitiveRouter`) | Symmetric `0.05 * alpha * (1 - alpha)` polarization locked `alpha < 0.05` in `100%` of 14 checkpoints | Suppressed `state_head` (`0` transport flips) on `QIOSv2` & `NeonCDCE` | `[REPAIRED-PROTOTYPE]` (`N07-v4` / `D13`; Campaign A GPU confirmation queued) |
| **DEF-12** | Gen C (`build_notebooks.py` `x7_bridge`) | Packaged `experiments/x7/` without `experiments/x6/` | `x7_bridge` unavailable in NB4 (blocks direct `X7` graft) | `[OPEN]` — fix before `X7` Graft V3 (`Q-P1.1`) |
| **DEF-13** | Gen C-V3 (`GSNPExpandableDSRLayer`) | Global hidden-vector normalization shrunk old-task logits upon adding active new hidden units (`CE-34`) | Nonzero immediate expansion drift (`-11.6pp` to `-15.9pp` avg8 on 8 tasks) | `[REPAIRED]` in Gen C-V4 (Thm 31 blockwise readout, `0.000000` drift) |
| **DEF-14** | Gen C-V3 (`GSNPExpandableDSRLayer`) | Dynamic `w1`/`w2` parameter replacement orphaned optimizer param-group references & AdamW `exp_avg`/`exp_avg_sq` | Silent training freeze or optimizer crash after expansion | `[REPAIRED]` in Gen C-V4 (`migrate_optimizer_state()` for AdamW/SGD/Muon) |
| **DEF-15** | Gen C-V3 (`GSNPExpandableDSRLayer`) | `state_dict()` omitted dynamic block topology, frozen counts, and Gaussian sketch lists | Fresh-process checkpoint reload failed or corrupted routing | `[REPAIRED]` in Gen C-V4 (`get_extra_state()`/`export_adaptation_state()`/`from_adaptation_state()`) |
| **DEF-16** | Gen C-V3 & Elendril X8 (`models.py:229`) | Logit-scale asymmetry (`log_p_unified` in `[-15, 0]` vs raw `z_state` `std=0.02`) drowned out state logits | Level 3 = `28.6%` in V3; X8 `alpha ~= 0.005` collapse | `[REPAIRED-PROTOTYPE]` (`N07-v5` Dual-Stream Soft-RMS + Residual-Delta) |
| **DEF-17** | Elendril V8-X8 (`experiments/x8/objectives.py:165`) | `build_x8_optimizer` routed BOTH `hexcore-combined` and `n07-decoupled-ce` (`G-FEEDBACK`, `1,495.7s`) to `HexCoreMuonV2`, yet rescue report attributed gain to "AdamW" | False optimizer attribution; `G-FEEDBACK` only beat `H7` because `traj_sup=False` avoided `CE-40` | `[DOCUMENTED & REPAIRED]` (`build_independent_optimizer()` + `HX02` + Palantiri L8 `OptimizerReceipt`) |
| **DEF-18** | Elendril V8-X8 (`experiments/x8/models.py` & `objectives.py`) | `hexcore_executor` damped at `0.2*muon_lr` and fed noisy `emb + 0.25*dec_h` -> even high `alpha` had weak causal contribution (`0.060` drop in bridge) | Conflated gradient availability (`576×` fixture) with state competence and causal contribution | `[REPAIRED-PROTOTYPE]` (`N07-v5` decoupled LR + `HX03` C4-01 causal gate) |
| **DEF-19** | Elendril V8-X8 (`experiments/x8/objectives.py::_trajectory_step_weights`) | Multiplied every eligible token by constant `1.5`, cancelling algebraically in `_masked_token_ce` (`249/160 == 249/160`, `Thm 37`) | Trajectory weighting was an exact zero-effect no-op | `[REPAIRED]` (`LatentInternalizedCDCE` + `HX05` T0 weight-variance lint) |
| **DEF-20** | Elendril V8-X8 (`experiments/x8/models.py` N09 integration) | Guarded ONLY tiny output head (`4.61e-9` head drift) while `20.4M` shared trunk rotated freely (`CE-39`) | `75.0 pp` catastrophic forgetting across FT, EWC, and head-only N09 DSR | `[REPAIRED-PROTOTYPE]` (`LayerwiseGSNPAdapter` `N09-v5` + `HX07`/`HX08` trunk-drift audit) |
| **DEF-21** | Elendril V8-X8 (`experiments/x8/data.py::x8_training_batch`) | Bypassed `_canonical_split_bucket` (leaking eval splits into training) and emitted `DBL(0)==NEG(0)==0` pairs (`CE-41`) | Contaminated training splits & zero-information counterfactuals | `[REPAIRED]` (`CanonicalSplitCustody` + `AdaptiveEpistemicCurator` + `HX10`) |
| **DEF-22** | Elendril V8-X8 (`experiments/x8/models.py:265` & eval loop) | Passed `struct_res = zeros_like(top1_p)` and never connected `halt_logit` to generation control flow | Metacognitive stopping was completely inert (`-0.386` utility, `0%` CE-14 safety) | `[REPAIRED]` (`ExecutedMetacognitiveController` `D04-v2` + `HX09` + Palantiri L8 `ClosedLoopReasonerProtocol`) |
| **DEF-23** | `anra-hexcore` Gen C-V5 (`exp_v5_4_curator_and_metacognition.mjs:280`, audited by Codex `da7b8f7`) | `QUERY_EVIDENCE` guard read hidden `regime === 3` instead of purely public observation state | Violated strict policy observability (`TV = 1.0` on identical reachable public observations) | `[REPAIRED]` in Gen C-V8 (`decidePublicOnly(obs)` + `StrictPublicMetacognitivePolicy` `D20` + `HX14`) |
| **DEF-24** | Elendril V9 / X9 stopping residual collection (`research/v9/DECISION_IDENTIFIABILITY.md`) | Computing stopping residuals on reference strings yielded `6,144/6,144` single-class positive halt labels (`dBCE/dh < 0` everywhere) | Zero discriminative VoC gradient; controller learned constant stopping rather than action advantage | `[REPAIRED-PROTOTYPE]` (`DoubleBankCRNAdvantageEstimator` `D21a` two-class balance gate + CRN rollouts + `HX15`) |
| **REG-01..07** | `anra-hexcore` commit `5c2dfb20` (reverted `7b6579e0`) | 7 historical regressions: Stinespring batch slice (`REG-01`), DualFiber simplex helper (`REG-02`), AR-CT semantics/cache (`REG-03/04`), LM-head isolation (`REG-05`), DSR normalized hidden directions (`REG-06`), missing Thm 27 test (`REG-07`) | Broke multi-batch CPTP, KV-cache, LM isolation, and Theorem 27 integration test | `[REPAIRED]` in Gen C-V4 (`anra/core/hexcore_state.py`, `anra_brain.py`, `tests/test_hexcore_integration.py`) |

---

## 6. Prioritized Research Queue (`Q-P0` through `Q-P3`)

Ordered strictly by **expected scientific information gain per GPU-hour** given all verified Gen A + Gen B + Gen C + Gen C-V3 + Gen C-V4 + **Elendril V8-X8 (`84570d50`)** + Gen C-V5 evidence:

### `Q-P0` — Platform & Falsification Gates BEFORE Any Further GPU Spend
1. **`Q-P0.1` — Wire Palantiri Level-8/V9 Contracts (`D23`) & Register GAUNTLET `HX01–HX19`:** Wire `ReplicationAccountingLedger` (`D23`, `5/5` Palantiri V9 specialist fixtures), `OptimizerReceipt`, `CanonicalSplitCustody`, native `C4-01` causal eval, and `ClosedLoopReasonerProtocol` in `anra_v5/planthir/runtime.py`, and register `HX01–HX19` (`19/19` dual-gate PASS; `6` already promoted in Palantiri GAUNTLET v2.0.0 `ceec62e`) before launching another GPU job.
2. **`Q-P0.2` — Single Focused S20 GPU Verification of `N07-v5` + `N08-v5` + `HexCoreMuonV3`:** Test `ResidualCompetenceRouter` + `LatentInternalizedCDCE` (identical autonomous eval) + `HexCoreMuonV3` vs genuinely independent `AdamW` with C4-01 causal intervention receipts (NOT a blind 69-job sweep).
3. **`Q-P0.3` — Focused S20 Continual Verification of `N09-v6` (`LayerwiseCSBGSNPAdapter` `D19`):** Validate all-layer shared-basis protected adapters vs equal-capacity replay and head-only DSR once Palantiri L8 `DynamicCapacityProtocol` + `StatefulMechanismProtocol` are live.

### `Q-P1` — High-Value Cross-Branch Transfers
4. **`Q-P1.1` — Multi-Seed `CDCE` Graft onto Converged Elendril `X7B` Parent:** Fix `build_notebooks.py` (`DEF-12`) to package `experiments/x6` + `experiments/x7`, then run matched 4-arm quartet targeting Elendril X7B's `0%–0.78%` 10-family DIAG wall.
5. **`Q-P1.2` — Integrate `PDTAM` / `RecencySinkSoftmaxMemory` (`D18`) into Hitchhiker `Y8B`:** Replicate our `1.000` / `0.9969` `erase_relevant` & `conflict_last_write` breakthrough on GPU.
6. **`Q-P1.3` — End-to-End GPU S9/S20 Replication of `FactoredVoCActionHead` (`D20`), `DoubleBankCRN` (`D21a`), `BellmanMultiSensorVoC` (`D21b`) & `DTSG-Core` (`D22`):** Replicate Gen C-V8 VoC value calibration + Gen C-V9 Gauntlet 2.1 relevant-edit responsiveness over raw text-token S9/S20 backbones.

### `Q-P2` — Deeper Foundational Open Problems
7. **`Q-P2.1` — Unsupervised Latent Process Discovery (`N08`):** Finite groups (`Thm 49b`) and group-catalyzed non-invertible semigroups (`Thm 55` / `D22a`) are now solved with zero `L=1` and zero step labels; continuous latent Transformer states and purely-singular alphabets (`CE-58`) remain open.
8. **`Q-P2.2` — High-Plasticity Sub-Linear Adapter Growth Under Unbounded Overlapping Streams ($T \gg 16$):** Close the `rank=4` plasticity gap (`0.597` vs `0.757` full-trunk replay) while preserving `0.000` forgetting.
9. **`Q-P2.3` — Non-Markovian Content-Addressable Compilation Beyond Finite State Spaces:** `DTSG-Core` (`Thm 56` / `D22`) now solves unbounded LIFO stacks (`CE-59A/B`), shuffled multi-hop graphs, and Gauntlet 2.1 relevant-edit sensitivity (`CE-60`) in pure-Python + opt-in PyTorch (`DifferentiableTombstoneStackGraphBlock`); end-to-end GPU training on raw natural-language ASTs/heaps remains open.

### `Q-P3` — Explicitly Deprioritized / Retired Directions (Do Not Spend GPU Budget)
- Multi-scale sweeps of `StinespringCPTPStateBlock` for general classical backbones (`CE-15`).
- Standalone `EndoPGC` / Wedderburn canonicalization on neural transformers (`Thm 9`).
- `Koopman-SQFL` on chaotic nonlinear dynamics (`CE-23`).
- Head-only `N09` DSR on trainable shared neural backbones (`DEF-20`, `CE-39`).
- Format-shifted trace imitation (`STEP1..STEPL`) evaluated as autonomous internalization (`CE-40`).
- Uncertified periodic-$K$ spectral clipping (`CE-38`) and unamortized `HexCoreMuonV2` on non-recurrent S20/S50 layers.

---

## 7. Maintenance & Update Protocol (Mandatory for All Future Iterations)

After **every** significant research iteration (proof, GPU run, forensic rescore, or cross-branch transfer):
1. **Update Affected Entries:** Edit the corresponding `K-*`, `D*`, `CE-*`, `DEF-*`, or `Q-P*` entry in both `RESEARCH_KNOWLEDGE_REGISTRY.md` and `RESEARCH_KNOWLEDGE_REGISTRY.json`.
2. **Never Delete Failed Runs:** Reclassify failed ideas to `[FAILED-HYPOTHESIS]` or `[IMPL-DEFECT]` with exact quantitative evidence and commit SHA.
3. **Preserve Strict Generation Separation:** Never mix local CPU/JS prototype verification with multi-seed GPU confirmation runs (`OWNER_RUN_*`) or unverified theoretical claims.
4. **Validate Integrity:** Run `python3 tests/test_research_knowledge_registry.py` before pushing.
5. **Log Revision Below:** Append a one-line entry to the changelog table.

### Registry Revision Changelog

| Date | Revision | Branch / Anchor Commits | Summary of Knowledge Added or Reclassified |
|---|---|---|---|
| `2026-12-07` | `v1.0` | `anra-hexcore` (`5c2dfb20`, `7b6579e0`) + `neon/hexcore-grand-discovery` (`f368f75a`, `395d52ec`) | Initial unified cross-generation classification covering Gen A (`Cycles 1–7`, `C4-01..08`, `P0`, `Thm 1–27`, `CE-1..28`), Gen B (Codex Kaggle validation `B/D/E/F/G/O/R/S`), Gen C (`NB1–NB4` V2 GPU runs, 43 rescored checkpoints, `N01–N06`, `CE-29..30`, `DEF-01..12`), 12 transferable donors (`D01–D12`), compatibility map, negative-knowledge ledger, and `Q-P0..Q-P3` queue. |
| `2026-12-07` | `v1.1` | `anra-hexcore` (`fd35efd9`) + synced to `neon/hexcore-grand-discovery` (`ca6f9f63`) | Added Gen C-V3 prototypes (`N07` / `K-3.5` / `D13`, `N08` / `K-2.5`, `N09` / `K-5.3` / `D14`, `Thm 28–30`, `CE-31..33`). |
| `2026-12-08` | `v2.0` | `anra-hexcore` (`0dc200a`) + registry-only sync to `neon/hexcore-grand-discovery` (`e2d42e6`) | Upgraded schema to `v2.0` (single `primary_status` + orthogonal maturity/readiness fields); honestly reclassified `D12–D15` readiness tiers; added Donor `D15` (`AdaptiveFiberCDCE`), `K-3.6` (Unified 8-Cell Synergy), `Thm 31–33`, `CE-34..36`, `DEF-13..16`, repaired `REG-01..07`, and queued Kaggle 2×T4 Campaigns A–C. |
| `2026-12-08` | `v2.1` | `anra-hexcore` (`6d97089`) + registry-only sync (`93e9097`); audited `Elendril` (`84570d50`), `palantiri` (`ca5bcef`), `GAUNTLET` (`e2c1bad`) | Incorporated all Elendril V8-X8 S20/S50 GPU negative discoveries (`DEF-17..DEF-22`, `CE-37..CE-41`); proved exact $\mathbb{Q}$ Theorems `34–38`; reconstructed `ResidualCompetenceRouter` (`N07-v5`), `LatentInternalizedCDCE` (`N08-v5`), `LayerwiseGSNPAdapter` (`N09-v5`), `HexCoreMuonV3` + `WeylAmortizedSpectralGuard`, `CanonicalSplitCustody` + `AdaptiveEpistemicCurator`, and `ExecutedMetacognitiveController` (`D04-v2`); downgraded head-only `D01` and unamortized `D03`; contributed permanent `GAUNTLET` `HX01–HX10` diagnostic pack (`10/10` dual-gate PASS) + `GAUNTLET_AGENT_FEEDBACK.md` + `PALANTIRI_L8_FEEDBACK_AND_SPEC.md`; completed 6-question audit of all 10 remaining HEXCORE mechanisms. |
| `2026-12-08` | `v2.2` | `anra-hexcore` (`f844c60`) + registry-only sync (`4826ed1`); audited `hitchhiker` (`f101d7f4`, Y7/Y8/Y8B) | Unified all 10 fundamental unresolved problems of AN-RA (`P1–P10`) into Four Invariance Laws (`K-1.4`, `K-4.3`, `K-5.4`, `K-6.3`); proved exact $\mathbb{Q}$ & combinatorial Theorems `39–47` and Counterexamples `CE-42..CE-50` (9/9 verified, including exact bare-chain shift-involution obstruction & `182.7×` $D^{3/2}$ AdamW bilinear shock); added Donors `D16–D17` (`hexcore_foundations.py`); verified via 4 controlled 5-seed neural/GD bridge experiments (`exp_v6_1..4`) and `HEXCORE_FUNDAMENTAL_PROBLEMS_OF_ANRA.md`. |
| `2026-12-08` | `v2.3` | `anra-hexcore` (`d98281b`) + registry-only sync (`c59663d`) | Solved three core prioritized queue problems (`Q-P1.2`, `Q-P2.1`, `Q-P2.2`) mathematically and in 5-seed bridges: added `K-2.6` (`PDTAM` & `RecencySinkSoftmaxMemory`, Donor `D18`, `Thm 48` / `CE-51` solving Hitchhiker Y8B `0/384` erase & `221/384` conflict + multi-hop erasure), `K-2.7` (`CD-N08` Convex Bézout-Transpose zero-step-label recovery `1.000` `L1..L32` + sharp `CE-52` non-invertible boundary, `Thm 49/49b`), `K-5.5` (`LayerwiseCSBGSNPAdapter N09-v6`, Donor `D19`, `Thm 50` / `CE-53`, `0.8446` avg20 with `0.0000` forget/drift across `T=20` in `d=16`), and GAUNTLET V7 extension `HX11–HX13` (`13/13` dual-gate PASS). |
| `2026-12-12` | `v2.4` | `anra-hexcore` (`20309f2`, `Gen C-V8`) + registry-only sync (`05ea171`) | Audited & upgraded `research/v9/DECISION_IDENTIFIABILITY.md`: repaired `DEF-23` (`exp_v5_4` hidden `regime===3` leak) & `DEF-24` (X9 `6,144/6,144` single-class stopping BCE); proved exact $\mathbb{Q}$ `Thm 51–54` & `CE-54..57` (`3/25` identical-$z$ minimax regret floor, `+1/4` single-bank optimism vs `0` double-bank CRN, `1527/2500` vs `57/100` 2-sensor Bellman action-ranking reversal, `90/201` fixed-prize unit ceiling); added `K-1.5`, `K-6.4`, `K-6.5`, Donors `D20–D21` (including opt-in PyTorch `FactoredVoCActionHead` in `anra/core/hexcore_state.py`), 3 controlled 5-seed bridges (`exp_v8_1..3` including counterfactual distractor-invariant neural transfer `0.923` vs `0.736`), and GAUNTLET `HX14–HX16` (`16/16` dual-gate PASS). |
| `2026-12-12` | `v2.5` | `anra-hexcore` (`Gen C-V9`, synced with `Elendril 19a3e69`, `palantiri 386c26f`/`ceec62e`, `hitchhiker 41de50d`) | Solved `Q-P2.1` non-invertible semigroups via Group-Catalyzed Bézout Left-Cancellation (`K-2.8`, `Thm 55` / `CE-58`: `100%` `L=1` & `(H*T)^4` recovery at $\sigma \in \{0, 0.05, 0.15\}$ vs `10%` / `42.5%` no-catalyst GD); solved `Q-P2.3` & Elendril Gauntlet 2.1 (`19a3e69`) via horizon-independent associative tombstone `DTSG-Core` (`K-2.9`, `Thm 56` / `CE-59..60`, Donor `D22` + opt-in PyTorch `DifferentiableTombstoneStackGraphBlock` enforcing exact Tombstone Margin Inequality: `100%` stack depths `4..32`, shuffled 8-hop graphs, deletion `3.9e-5` live mass, & `100%` Gauntlet 2.1 relevant-edit vs `0%` stale mirage); implemented Palantiri V9 (`386c26f`) 6-Identity Replication Accounting Ledger (`K-7.3`, `Thm 57` / `CE-61`, Donor `D23` `READY_NOW`: `5/5` specialist fixtures, A15/G-CORR exact $\sqrt{2}$ SE collapse & `6.5×` empirical $t$-FPR inflation cured, A13 `63.6%` dedup cache savings); added GAUNTLET `HX17–HX19` (`19/19` dual-gate PASS). |
| `2026-12-15` | `v2.6` | `anra-hexcore` (`Gen C-V10` Next-Gen Mandate, `research/gen_c_v10_nextgen/`) | Eliminated all 6 empirical V8–X9A defects across 6 upgrade pillars (`K-2.10`, `K-4.4`, `K-5.6`, `K-6.6`, Donors `D24–D27`, `Thm V10-1..V10-4`, `CE-62..64`) passing **9/9 hard verification gates**: native in-block `HexBlock-v8` (`4.44e-16` Blelloch parity, `max||A||=0.9275`, `0.0` init-gate drift), `LatentRecurrentCore` depth extrapolation (`25.0% -> 100.0%` on `k=6..12`), chunkwise WY `FastDeltaKVMemory` (`100.0%` vs `84.9%` RecencySink, `5.55e-16` WY parity, `0.00` erase norm), 3-layer `MultiLayerSFPE` (`0.0` drift), `HexCoreMuonV4` 2D/1D decoupling (`gate_alpha 0.503 -> 2.345`, `97.22%` Weyl SVD skip), `Curator v3` (`0` overlap), 3-switch continual `CSB-GSNP v2 + 15% Replay + Auto-SFPE` (`93.65%` Task-0 retention vs `76.08%` 15% replay-only & `50.14%` naive, `78.82%` all-4, `0.0` SFPE drift), grounded RLVR VoC (`100.0%` vs `33.33%` 1-shot across `96`-pair × `3` seeds, `+66.67 pp` C4-01 drop, `L04` EOS, Palantiri L8 `0` mutation), and `GAUNTLET v2` (`9/9` rating profiles scored, mean `98.99`). |
