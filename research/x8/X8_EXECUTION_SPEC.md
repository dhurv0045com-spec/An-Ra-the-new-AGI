# V8-X8 — Deep Integration of HEXCORE and GAUNTLET (Execution Specification)

## 0. Execution Directive
- **Target Git Branch:** `Elendril` (verified active tracking branch `origin/Elendril`, starting from `c1626853dcb208c3e2387b31c1dad5709f5dae54`).
- **Platform Baseline:** Palantiri / Planthir Level 7 (`PLANTHIR_LEVEL = 7`, `anra-planthir-level7-v1`).
- **Scope:** Genuine end-to-end implementation, verification, and Kaggle 2×T4 release of **V8-X8**, actively integrating verified **HEXCORE** mechanisms (`D01`–`D14`, including Gen C-V3 `N07`/`N08`/`N09`) and **GAUNTLET** (pre-training qualification, in-training milestone diagnostics, post-training causal evaluation, and auditable feedback routing) directly into Elendril's `X7`/`X7B` architecture, training, data, and Palantiri execution engine.
- **Honest Provenance Law:** CPU micro-scale training, mechanism qualification, negative-discovery tests, and Palantiri CLI replay are executed and reported as **CPU engineering & micro-scale behavioral evidence**. Full `S20`/`S50` 2×T4 scientific claims remain **PENDING_OWNER_GPU** until `ELENDRIL_V8_X8A_KAGGLE_T4X2.ipynb` and `ELENDRIL_V8_X8B_KAGGLE_T4X2.ipynb` are executed by the owner on Kaggle.

---

## 1. Scientific Questions, Hypotheses, & Falsifiers

1. **H-ARCH (HEXCORE Architecture Integration):** Integrating `DecoupledCompetenceRouter` (`N07` / `D13`) + `HexCoreStateExecutor` (`D02` associative parallel scan + `D05` contractive dual-cone operator bank) + `VerifierResidualStoppingController` (`D04`) into Elendril's unified-output `log_p_unified` (`H-Ref+`, `H-READ+`, `H-REL+`, `H-INT+`) improves compositional multi-hop generalization over parameter-matched `P-Ref+` and `H-Ref+-Sham` without collapsing the state pathway (`frac(alpha < 0.05) < 0.80`) and with measurable causal ablation damage (`disable_state_transport` degrades accuracy/log-likelihood).
2. **H-ALGO (Why Pure CE Beat Earlier Losses & N07/N08/MuonV2 Cure):** Earlier X7/X7B auxiliary losses failed because they distorted token likelihoods without solving `CE-31` (router gradient starvation) or `CE-32` (terminal-only multi-hop unidentifiability). Combining `N07` decoupled confident-error residual supervision + `N08` trajectory intermediate-state supervision + `HexCoreMuonV2` spectral-clipped optimization (`D03`) outperforms `pure-ce` on multi-hop compositional depth transfer while preserving single-step accuracy.
3. **H-DATA (Curator Identifiability Pipeline):** Replacing uniform `broad_fresh` batches with `curator_identifiable` (`D07` exact SNF/Hankel identifiability checks + minimal distinguishing examples + symmetry-breaking anchors + counterfactual pairs + primitive-to-composition trajectories) improves out-of-support generalization at matched update budget.
4. **H-RETENTION (N09 GSNP-DSR Continual Accumulation):** Equipping `H-MEM+` with `GSNPExpandableDSRLayer` (`N09` / `D14`, CE-30 post-step invariance, zero raw replay) preserves prior Elendril task performance while acquiring novel operations, outperforming naive sequential fine-tuning (`R0-FT`) and EWC (`R1-EWC`).
5. **H-SCALE (Central 4-Way S20 vs. S50 Scaling Comparison):** Comparing Original Elendril `S20` (`P-Ref+`, `C-READ+`, `C-REL+`), Original Elendril `S50` (all 9 mandatory fits preserved), HEXCORE-enhanced `S20` (`H-INT+`), and HEXCORE-enhanced `S50` (`H-INT+` vs `H-Ref+-Sham`) on paired seeds `(7, 19, 41)` establishes whether HEXCORE mechanisms outperform raw parameter scaling and whether `H-INT+ S50` unlocks capabilities unavailable at `S20`.

---

## 2. Exact Models, Objectives, Data, & Split Custody

- **Seeds:** Paired development/training seeds `(7, 19, 41)` across all cohorts; sealed confirmation uses a disjoint canonical-hash-verified `confirm` split protected by Palantiri `ConfirmLock` (`pending_confirm_jobs == []` required before unsealing).
- **Scales:** `tiny` (CPU canary/qualification), `S20` (`~20M` params, `build_x7_backbone_spec("S20")`), `S50` (`~50M` params, `build_x7_backbone_spec("S50")`).
- **Frozen Baseline Wrapping:** All X8 models subclass `X7BCognitiveModel` directly (preserving `Base`, `P-Ref+`, `C-READ+`, `C-REL+`, `C-DEPTH+`, `C-OP+`, `C-MEM+`, `BindingRead`), with `H-Ref+-Sham` matching `H-Ref+` parameter count within `<= 2%` and keeping `log_p_unified` properly normalized (`sum(p_unified) == 1.0`, FP32 softmax reductions, lossy `0xB5`-safe byte decoding).
- **Negative-Discovery Guards Embedded as GAUNTLET Testers:** `CE-14` (internal vs. verifier-residual stopping), `CE-17/CE-24` (symmetry-breaking identifiability), `CE-30` (post-AdamW nullspace drift), `CE-31` (router gradient starvation at low `alpha`), `CE-32` (terminal-only vs. trajectory supervision), `Thm-13` (contractive vs. unconstrained spectral explosion).

---

## 3. Registered Job Ledger (`69` Jobs) & Dual-Session Kaggle 2×T4 Partition (`X8A` + `X8B`)

| Partition | Stage | Configurations | Scale | Seeds | Jobs | Est. 2×T4 Wall-Clock |
|---|---|---|---|---|---:|---:|
| **X8A** | `M1-S20` | Original `P-Ref+`, `C-READ+`, `C-REL+` (`pure-ce`, `broad_fresh`) | `S20` | `7, 19, 41` | `9` | `~1.0 h` |
| **X8A** | `M1-S50` | **Mandatory 9 Original S50 fits:** `P-Ref+`, `C-READ+`, `C-REL+` | `S50` | `7, 19, 41` | `9` | `~2.4 h` |
| **X8A** | `H-FACT` | `H1`, `H1-Sham`, `H2`, `H3`, `H4`, `H5`, `H6` (`H0` reuses `M1-S20 P-Ref+`) | `S20` | `7, 19, 41` | `21` | `~2.6 h` |
| **X8B** | `H-INT` | `H7 (H-INT+)`, `H-READ+`, `H-REL+` (qualified combined triplets) | `S20` | `7, 19, 41` | `9` | `~1.3 h` |
| **X8B** | `R-MEM` | `R0-FT`, `R1-EWC`, `R2-DSR-N09 (H-MEM+)`, `R3-ACTIVE-VOI` | `S20` | `7, 19, 41` | `12` | `~1.6 h` |
| **X8B** | `S50-H` | `H-INT+ S50` + `H-Ref+-Sham S50` (HEXCORE-enhanced S50 scaling) | `S50` | `7, 19, 41` | `6` | `~1.9 h` |
| **X8B** | `G-FEEDBACK` | GAUNTLET-routed corrective arm (gated on `H-FACT` + `H-INT` evidence) | `S20` | `7, 19, 41` | `3` | `~0.5 h` |
| **Total** | | | | | **`69`** | **`~6.0 h` (`X8A`) + `~5.3 h` (`X8B`)** |

- **Disk Math (`/kaggle/working <= 19.5 GiB`):** `FP32 model + AdamW ≈ 240 MB` (`S20`) / `600 MB` (`S50`); stripping leaf optimizers (`strip_leaf_optimizers=True`) reduces final weights to `80 MB` (`S20`) / `200 MB` (`S50`). Total `X8A` leaf storage `≈ 4.3 GiB`, `X8B` `≈ 3.2 GiB` — safely under `19.5 GiB` with `prune_completed_job_artifacts` + `LATEST`-only checkpoint packing.
- **Notebook Defaults:** Both `notebooks/ELENDRIL_V8_X8A_KAGGLE_T4X2.ipynb` and `notebooks/ELENDRIL_V8_X8B_KAGGLE_T4X2.ipynb` use `owner_authorized=True`, `session_minutes=600` (with 30-min reserve), `require_dual_gpu=True`, `backend_modules=("experiments.x8.module",)`, `PREFLIGHT_COMMANDS` running Palantiri L7 `calibrate`, `shield`, `pytest tests/test_x8_*.py`, and GAUNTLET preflight gate before launching GPU waves, plus `try/except BaseException (CRASH_RECEIPT.json)/finally` zero-copy mirroring.

---

## 4. `PALANTIRI_GAPS_AND_OVERRIDES`
- **Reuse from `anra_v5.palantiri`:** `ExperimentModule`, `CampaignOrchestrator`, `SessionJob`, `ConfirmLock`, `export_session_archives`, `verify_session_archive`, `build_pinned_kaggle_notebook`, `verify_pinned_notebook_bytes`, `dump_json_safe`, `sanitize_for_json`, `validate_fp16_autocast_forward_backward`, `validate_byte_decoder_resilience`, `decode_generated_bytes`, `verify_split_disjointness`, `bootstrap_paired_families`, `exact_mcnemar_test`, `holm_bonferroni_adjust`.
- **Pre-Authorized Extensions / Overrides:**
  1. `experiments/x8/gauntlet.py` extends Palantiri's preflight/milestone/post-train hooks with HEXCORE-specific negative-discovery testers (`CE-14/17/24/30/31/32`, `Thm-13`) and deterministic corrective action routing (`GAUNTLET_DECISION.json`).
  2. `experiments/x8/worker.py` wraps `HexCoreMuonV2` + `N09 GSNPExpandableDSRLayer` CE-30 post-step nullspace invariance directly around AMP `GradScaler` steps because `GenericExperimentTrainer` assumes standard `AdamW` without post-step orthogonal subspace projection.
  3. `experiments/x8/launch.py` composes Palantiri `CampaignOrchestrator` inventory/admission with partition-aware (`X8A` / `X8B` / `ALL`) dual-GPU lane execution and `ConfirmLock` enforcement across resumed volumes.
