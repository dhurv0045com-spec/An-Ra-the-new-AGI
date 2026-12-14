# Avendi V8-Y9 — Scientific Audit, Hypothesis Register & Execution Specification

> **Campaign ID:** `avendi_v8_y9`
> **Target Git Branch:** `hitchhiker`
> **Platform Baseline:** Palantiri Level 8 (`PLANTHIR_LEVEL = 8`, `anra-planthir-level8-v1`) + GAUNTLET v3.0 (`73` testers)
> **Design Guidance Selection (`anra_v5/planthir/EXPERIMENT_DESIGN.md`):** `core`, `decisions`, `mechanism`, `training`, `transfer`, `measurement`, `confirmation`, `delivery`
> **Companion Manuals:** [`orchestrator_agent.md`](../../orchestrator_agent.md), [`execution_agent.md`](../../execution_agent.md), [`agent.md`](../../agent.md)

---

## 1. Independent Research Audit of V8-Y8B

A direct audit of Y8B's verified owner run (`465/465` jobs at `c5c25f9d`) and source code (`experiments/avendi_y8b/*.py`) identified seven structural, mathematical, and experimental defects that constrain Y8B's conclusions:

1. **Unconfirmed Fresh Scaling Repairs & Tie-Break Bias (`confirmation.py`):**
   - `select(...)` breaks equal development scores `(sum_score, name)` by alphabetical tuple order and evaluates only one winner per architecture on sealed confirmation/transfer splits. Thus `expanded_unfrozen` (384/384, inheriting 8,192 donor presentations + 8,192 child presentations) masked fresh large-model repairs (`lr_1e4`, `cosine`, `cosine_log`, all 384/384 on dev) from sealed confirmation.
   - **Y9 Fix:** Eliminate single-winner tie-breaking. Confirm ALL four cells of the `{native, cosine} × {lr=1e-3, lr=1e-4}` factorial plus the compact reference (`w=96`), width-aware LR control (`w=3091`), both expansion arms (with full donor + child compute disclosed), and repaired cross-architectures on independent sealed panels and fresh seeds.
2. **Cross-Architecture Collapse Mechanism (`architectures.py`, `experiments/avendi_y8/scale.py`):**
   - `IndependentHeads`, `NormalizedRecurrent`, `GatedHybrid`, and `BoundTransformer` scored 9/384, 0/384, 0/384, and 0/384 on confirmation. Inspection shows:
     - `IndependentHeads` kept unnormalized dot-product `q @ k / sqrt(width)` at `lr=1e-3`, inheriting the exact AdamW step-norm and attention-logit explosion of `native 3091`.
     - `NormalizedRecurrent` applied `F.layer_norm` to the state vector *after* each transition, destroying norm-based confidence and still using unnormalized `q_proj/k_proj` at `lr=1e-3`.
     - `GatedHybrid` mixed a `dense` proposal (unnormalized `width=1189`) with a `GRUCell` at `lr=1e-3` without residual scaling or cosine addressing.
     - `BoundTransformer` marked `(ids == ids[:, :1]) & (roles == 2)` only for the *initial* query token (hop 0), failing multi-hop composition, and ran at `lr=1e-3` without warmup or cosine attention.
   - **Y9 Fix:** Test each architecture's specific failure mechanism with matched un-repaired vs repaired arms (`per-head cosine + learned head gating`, `cosine + residual RMSNorm`, `cosine proposal + gated residual`, `cosine attention + iterative hop-state linking + warmup`).
3. **Useful Capacity Ceiling & Doubly-Confounded Curriculum (`surface.py`):**
   - `TypedExecutor` computes `logits = normalize(state @ eq + rq[op]) · normalize(ek[src] + rk[rel])`: regardless of embedding width `W` (96 vs 3091), a single vector sum cannot represent multi-slot conditional branching, and widening `W` from 96 to 3091 at fixed `lr=3e-4` degraded performance (`182/384 -> 133/384`) due to over-parameterized step variance on a rank-bounded lookup operator.
   - `route="curriculum"` changed *both* the `(n, k, d)` difficulty schedule (`(8,2,1)->...->(64,8,6)` vs random `(8,16,32) x (2,4) x (1,2,4)`) *and* switched routing from `joint` to `factorized` (`joint = self.route == "joint"`).
   - **Y9 Fix:** Deconfound `width × routing × lr_scaling` and compare `staged_curriculum` against an *exact random permutation* (`shuffled_curriculum`) of the identical multiset of `(n, k, d)` batches and updates. Construct a genuine useful-capacity task (`compositional memory-branching`, up to 128 entities, 16 relations, 2–4 working-memory slots, conditional branching) and compare width-only `TypedExecutor-3091` against `FactorizedModularCore` (`FMC`: independent cosine relation heads + modular op bank + differentiable working memory + learned router) plus causal router lesions.
4. **Program-Learning Shortcut (`learning.py`):**
   - `program_cases(...)` appended `("xor", query, "f")` to the end of every program family, allowing a zero-instruction heuristic (`init[query] ^ init[f]`) to solve `211/384` complete families while the strongest neural learner solved `151/384`.
   - **Y9 Fix:** Remove the fixed final XOR motif; randomize final operation across `{copy, swap, if, not, xor, and, or}`, include unmarked reusable subprograms (`copy->xor`, `if->swap`), enforce 4-way counterfactual interventions (superficial change vs single-op/intermediate-state intervention), and require every shortcut baseline (`init_query`, `init_query_xor_f`, `majority_bit`, `last_op_only`) to score `<= 35%` before training. Compare flat `GRU` against `RegisterSlotExecutor` (6-slot differentiable register memory + op-conditioned transition heads) across `endpoint_ce`, `intermediate_state_sup`, `counterfactual_margin`, `error_driven_corrective`, and `sham_shuffled_intermediate`.
5. **Memory Absence Defect & Recency Blindness (`cognition.py`):**
   - `frozen_memory` mapped a 64-entity softmax readout, making `erase_relevant` (target `-1`) mathematically impossible (`0/384`), and lacked any temporal recency signal (`conflict_last_write` scored `57.2%`).
   - **Y9 Fix:** Expand output space to `65` classes (`0..63` entities + `64 = ABSENT`) and introduce learned key-value-recency attention (`TemporalAbsentMemory`), testing retention, overwrite, irrelevant/relevant deletion, and conflicting last writes across capacities `(4, 8, 16, 32, 64)`.
6. **Executive Control Recovery & Engineered Acquisition (`control.py`, `cognition.py`):**
   - Y8B's executive controller lacked a `REVISE_RESTART` action and never trained on error trajectories (`99.7% -> 71.4%` on wrong-state injection); Y8B's acquisition policy was given exact Bayesian posterior updates externally.
   - **Y9 Fix:** Train a 5-action controller (`CONTINUE, ANSWER, QUERY, ABSTAIN, REVISE_RESTART`) with a state-consistency verifier on both natural and model-generated/injected error trajectories; compare an end-to-end `LearnedBeliefAcquisition` (learned belief update + cost-aware policy) against `engineered_posterior_policy`, `never_buy`, and exact Bellman DP (`solve_bellman_dp`).
7. **Missing Checkpoint Custody (`confirmation.py`, `campaign.py`):**
   - Y8B's evidence archive excluded 372 `.pt` files, preventing independent weight reloading and fresh inference.
   - **Y9 Fix:** Store SHA-256-indexed `.pt` checkpoints (`weights_only` / `inference_only` leaf compaction after job completion, preserving full optimizer checkpoints for growth/continuation donors) in the evidence/checkpoint manifest and verify checkpoint reload + fresh inference in `verify.py`.

---

## 2. Cross-Branch Ecosystem Synthesis

- **From `Elendril` & `GAUNTLET v3.0/v3.2`:** Fresh unseen-stake / out-of-distribution panel generation without duplicate views, decision-regret decomposition (`solve_bellman_dp` / `decompose_decision_regret`), `GauntletBridge` independent qualification (`73` testers), and `ScientificObligationLedger` separating `training_complete` from `scientifically_complete`.
- **From `neon/hexcore-grand-discovery`:** Falsifiable causal mechanism testing — never trust an unlesioned architecture; every new mechanism (cosine addressing, modular heads, router, working memory, recency bias, state-consistency verifier) is paired with a parameter-matched baseline, a sham/shuffled control, and a runtime ablation/lesion.

---

## 3. Revised Y9 Hypothesis Register & Preregistered Pass/Fail Gates

All primary claims use seeds `(7, 19, 41)` with `N >= 128` families per seed (`384` total per split) on independent sealed `confirm` and `transfer` panels.

| Stage | ID | Hypothesis & Causal Mechanism | Controls & Shams | Preregistered Pass/Fail Gate |
|---|---|---|---|---|
| **S1** | **H1a** | Fixed-gain cosine addressing (`q,k` L2-norm × `sqrt(96)`) rescues width-3091 learning at both `lr=1e-3` and `lr=1e-4` on sealed `confirm` & `transfer`, whereas `native` fails at `lr=1e-3`. | `native` (`1e-3`, `1e-4`), `compact_ref` (`w=96`), `width_aware`, `expanded_unfrozen`, `expanded_gradual` (with donor compute disclosed). | Cosine (`1e-3` & `1e-4`) `>= 95%` complete families (`>= 365/384`) on both `confirm` and `transfer`; Holm-Bonferroni `p < 0.01` vs `native 1e-3`. |
| **S1** | **H1b** | Transferring scale-invariant addressing + architectural failure fixes rescues large (`~19M`) `multihead`, `continuous`, `hybrid`, and `transformer` executors. | Paired un-repaired large baselines + `sham` head/link ablation. | Repaired large arms beat their un-repaired large baselines by `>= +30` percentage points (`p < 0.01`, McNemar) on sealed `confirm`. |
| **S2** | **H2a** | Deconfounded curriculum ordering (same multiset of examples & updates as `shuffled_curriculum`) yields a real sample-efficiency or accuracy gain, independent of factorized routing. | `width ∈ {96, 3091}` × `routing ∈ {joint, factorized}` × `lr_scaled`, plus `shuffled_curriculum` (exact multiset match). | Report exact paired delta `staged - shuffled` on held-out `(relations, depth)` & unseen permutation (positive gate: `>= +5pp`, `95% CI > 0`; if `|delta| < 5pp`, falsify pure-order hypothesis honestly). |
| **S2** | **H2b** | True useful capacity requires modular computational pathways (`FactorizedModularCore`: multi-head relation attention + op bank + 4-slot working memory + learned router) rather than widening a rank-bounded operator. | `FMC-small` (~80K), `TypedExecutor-3091` (~19M width-only), `FMC-large` (~19M), `FMC-large-ablated` (shuffled router / lesioned memory). | `FMC-large` beats `FMC-small` and `TypedExecutor-3091` by `>= +15pp` (`p < 0.01`, `95% CI > 0`) on compositional memory-branching; router/memory lesion drops accuracy by `>= 20pp`. |
| **S3** | **H3** | Function-preserving expansion `expand_modular_fmc(Small -> Large)` preserves `>= 99%` of Stage-A skill (`max_abs_diff < 1e-6` at step 0) while achieving faster/higher Stage-B acquisition than `compact_continued` and higher retention than `scratch_large`. | `compact_continued`, `scratch_large`, `expanded_unfrozen`, `expanded_selective_freeze`, `expanded_gradual_unfreeze`, `expanded_replay_consolidation`, `two_step_growth (S->M->L)`. | Best expanded arm retains `>= 95%` Stage-A, beats `compact_continued` on Stage-B by `>= +10pp`, and new-pathway lesion causes `>= 15pp` drop on Stage-B with `< 2pp` drop on Stage-A. |
| **S4** | **H4** | Removing the final XOR shortcut + adopting `RegisterSlotExecutor` with intermediate/error-driven corrective supervision solves general compositional programs and counterfactuals. | Shortcuts (`<= 35%` gate), `GRU` baseline, `endpoint_ce`, `intermediate_sup`, `counterfactual_margin`, `error_driven_corrective`, `sham_shuffled_intermediate`. | `RegisterSlotExecutor` + corrective/intermediate beats `GRU` and `endpoint_ce` by `>= +20pp` on held-out skeletons & depth `8-10`; sham scores `< 45%`; operator lesion drops target-op families by `>= 25pp`. |
| **S5** | **H5** | Selective plasticity + replay / modular expansion achieves positive forward transfer and `>= 90%` retention across 3 sequential skills + composition; competence-adaptive data beats uniform sampling; learned meta-selector outperforms random & best-fixed on held-out regimes. | `scratch_joint`, `sequential_ft`, `freeze_all`, `replay_35`, `selective_plasticity_replay`, `expanded_modular_replay`; `fixed`/`fresh`/`staged`/`shuffled`/`adaptive`; `random`/`best_fixed`/`oracle`. | `expanded_modular_replay` retains `>= 90%` old skills while scoring `>= 85%` on Skill 3 & Composition; adaptive data improves hardest-tier mastery; meta-selector beats best-fixed by `>= +5pp` on unfamiliar regimes. |
| **S6** | **H6** | Explicit `ABSENT` state + temporal recency fixes memory deletion & conflict writes (`>= 90%`); canonical slot-aligned reader transfers across unseen syntax; 5-action `REVISE_RESTART` control recovers from wrong-state injection (`>= 85%`); `LearnedBeliefAcquisition` recovers `>= 60%` of DP-over-never-buy gap. | Cross-syntax reader + frozen executor separation; natural vs wrong-state vs contradictory control; 65-class memory vs engineered ref; learned belief vs engineered posterior vs Bellman DP. | Memory `erase_relevant` & `conflict_last_write` `>= 90%`; control wrong-state `>= 85%`; unseen-syntax reader improves over unaligned baseline by `>= +25pp`; acquisition regret gap recovery `>= 60%` (`regret` tracked). |

---

## 4. Hardware, Disk & Wall-Clock Budget (Kaggle 2×T4)

- **Job Ledger:** `189` registered development jobs (`S1: 51`, `S2: 36`, `S3: 21`, `S4: 27`, `S5: 27`, `S6: 27`) across seeds `(7, 19, 41)` + sealed confirmation/transfer scoring executed once upon 100% completion.
- **Disk Math (`<= 19.5 GiB` Kaggle `/kaggle/working`):**
  - Peak ~19M-param job (`w=3091` / `FMC-large`): FP32 weights `~77 MB` (`~232 MB` during training with AdamW).
  - Leaf optimizer stripping (`resume_kind="inference_only"`) immediately upon job completion shrinks saved `.pt` checkpoints from `~232 MB` to `~77 MB` (except donor parents needed by `S1` expansion and `S3` growth, which retain compact weights or full state only until child jobs finish).
  - `~70` large-width jobs × `77 MB` + `~119` compact/cognitive jobs × `2 MB` ≈ `5.6 GiB` total saved checkpoints (`< 6.5 GiB` compressed `AVENDI_V8_Y9_RUN_FULL.zip`), well inside Kaggle's `19.5 GiB` disk cap.
  - `export_session_archives` writes `ANALYSIS`, `EVIDENCE`, and `FULL` before capped `SUMMARY.zip` (`5 MiB` cap), mirrored via zero-copy `os.link`.
- **Wall-Clock Math (`2×T4`, `SESSION_MINUTES = 600`, `reserve_minutes = 30`):**
  - Compact jobs (`~119` jobs, 256–512 updates, batch 16–32): `~15–45s` each on T4 → `~35 min` on 2 GPUs.
  - Large 19M jobs (`~70` jobs, 512 updates, batch 16, AMP FP16 where supported): `~120–240s` each on T4 → `~100 min` on 2 GPUs.
  - Batched confirmation/transfer evaluation (`batch_size=32..64`, `verify_serial_parity_n=8`): `~15 min`.
  - Total expected 2×T4 wall time: `~2.5–3.5 hours` (fits comfortably in a single `600`-minute session, while retaining full atomic mid-job checkpointing and `AVENDI_V8_Y9_RUN_FULL.zip` multi-session resume if interrupted).

---

## 5. `PALANTIRI_GAPS_AND_OVERRIDES`

- **Reused directly from `anra_v5.palantiri`:** `ExperimentModule`, `ConfirmLock`, `ScientificObligationLedger`, `ScientificObligation`, `ObligationKind`, `ObligationStatus`, `GauntletBridge`, `CampaignOrchestrator`, `SessionJob`, `UTF8` (`decode_lossy`), `batched_rollout`, `solve_bellman_dp`, `bootstrap_paired_families`, `exact_mcnemar_test`, `holm_bonferroni_adjust`, `validate_paired_arm_records_preflight`, `validate_fp16_autocast_forward_backward`, `amp_autocast_context`, `export_session_archives`, `verify_session_archive`, `build_pinned_kaggle_notebook`, `dump_json_safe`, `write_json_safe`, `sanitize_for_json`, `verify_split_disjointness`, `canonical_graph_isomorphism_hash`.
- **Pre-authorized Overrides:**
  1. *Heterogeneous Multi-Stage Worker Dispatch:* Y9 spans 6 distinct custom PyTorch architectures/environments (`S1`–`S6`) with explicit donor dependencies (`S1_expansion`, `S3_growth`, `S6_reader_exec`). We wrap `CampaignOrchestrator.admit_slice` + `run_waves` (and support `in_process_runner` testing for `verify_full_mode_dispatch`) with an explicit per-job DAG scheduler (`campaign.py`), preserving atomic per-job `.pt` checkpoints, `DONE.json` SHA-256 receipts, `PENDING_QUEUE.json`, `ConfirmLock` complete-cohort gating, and `export_session_archives`.
  2. *Tier-L Package Layout:* Split cleanly into `experiments/avendi_y9/{__init__,plan,models,scaling,capacity,growth,programs,continual,cognition,confirmation,campaign,module,verify}.py` + `tests/test_avendi_y9.py` so every stage has zero stubs and clear separation of concerns.
