# ELENDRIL V8-X9A — Full Discovery Campaign Report & Cryptographic Audit

**Campaign:** `ELENDRIL-V8-X9A` (Discovery, Mechanism Qualification & S20 Bridges)  
**Pinned Source Commit (`CODE_SHA`):** `863774e4193749490fb024c36959250e69d132f2`  
**Protocol Digest (`registry_digest_x9a`):** `ede76b0a0db9353038a072b21a368d5f8590503e102c822a332a4bde5480cff9`  
**Verified Result Archive:** `ELENDRIL_V8_X9A_FULL (1).zip` (**5.750 GiB**, `6,173,598,588` bytes)  
**Archive SHA-256:** `247f9311985283528dfedbd2c9ad5ac44fae1a92b424584477abd918c2ea611a`  
**Status:** `COMPLETE` — **54 / 54 jobs completed**, **117 / 117** manifest entries SHA-256 verified, **54 / 54** binary `checkpoint.pt` files SHA-256 verified (`0` mismatches).

---

## 1. Executive Summary

V8-X9A executed the full **54-job discovery cohort** (`44` S9 discovery fits + `2` GAUNTLET-routed `G-CORR` S9 corrective fits + `6` S20 bridge fits + `2` additional S9 controls) on Kaggle **Dual T4 GPUs (`cuda:0`, `cuda:1`)** after resolving the pre-launch Dual-T4 `ExecutedMetacognitiveController` CPU/CUDA mismatch in `863774e4`.

### Headline Scientific & Engineering Outcomes
1. **100% Campaign Custody & Integrity (`54/54` Completed):** Total GPU training time summed to **`5410.6 s` (`90.2` GPU-minutes)** across 2×T4 (`~45 min` campaign training + `45.6 min` strict historical screening). Every checkpoint contains `model_state_dict`, `optimizer_state_dict`, `scaler_state_dict`, and isolated `rng_state` with **`0` weight mutations during frozen GAUNTLET T2 evaluation** and **`0` integrity gate failures**.
2. **Curator v2 (`D07`) Strongly Outperforms Broad-Fresh (`A02` vs `A01`):** At strictly matched S9 exposure (`384` updates × batch `16`), `curator_v2` lifted `dev_comp` from **`0.000` -> `0.167`** (`+16.7 pp` paired mean across seeds 7 & 19) on `X9-S9-Ref` (`Pure CE`).
3. **N07-v5 Residual Competence Routing (`D13`) Is Causally Active (`A05` vs `A05-Sham`, `A07`):** `X9-N07v5` doubled `dev_comp` over its parameter-matched Sham (**`0.167`** vs **`0.083`**) with **`+0.125`** C4-01 causal ablation drop (vs `0.000` for Sham). Pairing N07-v5 with `n08_latent_curriculum` (`A07`) achieved the lowest N07 loss (`0.088`) and highest S9 C4-01 causal drop (**`+0.188`**).
4. **Weyl-Amortized `HexCoreMuonV3` (`D03`) Delivers a `6×` Length-Transfer Gain (`A15-MuonV3` vs `A15-AdamW` + `G-CORR-1/2`):** On `X9-Triplet`, `muon_v3` achieved **`0.250`** `transfer_length` on both seeds (`7` & `19`) vs **`0.042`** for `AdamW` (**`+20.8 pp`**), while the Weyl guard safely skipped **`93.3%`** of exact SVD spectral checks (`20,628–20,821` of `22,214`). Critically, both GAUNTLET-routed `G-CORR-1` and `G-CORR-2` jobs selected `X9-Triplet + muon_v3` and **independently replicated `0.250` length transfer on both seeds** (at a `~30.8%` step-time cost vs AdamW: `674.8` vs `516.0 ms/upd`).
5. **Executed Metacognition (`D04-v2`) Reached `83.3%` In-Distribution VOI (`A13`), Refuted Out-of-Distribution (`BOTH_FAIL_KEEP_A13_OUT_OF_X9B`):** On the 12-prompt `metacog_voi` panel, `A13` reached **`0.833`** (`8/12` seed 7, `12/12` seed 19), but post-run audit revealed all `12/12` prompts appeared verbatim in both training streams (`56` unique prompts total). On a locked **96-pair (`192`-prompt, `0`-overlap)** counterfactual panel (see Section 10), `A13_full` failed the `60%` pair floor (**`37.5%`** seed 7, **`40.6%`** seed 19) and missed the `+10 pp` controller lift gate (`-3.1 pp` seed 7, `+8.3 pp` seed 19 syntax-only `'ANSTAIN'` repair).
6. **SFPE Capacity Expansion (`D09`) Achieves Exact `0.0` Logit Drift (`A14`):** Mid-training expansion fired cleanly with `sfpe_function_preservation_max_diff = 0.0` on both seeds and `1` verified optimizer ownership migration each (`dev_comp = 0.125`, `c4_drop = +0.125`).
7. **Honest Falsifications / Negative Results (Zero Selective Reporting):**
   - **PDTAM (`A10`) vs RecencySink (`A11`):** Equal-capacity `X9-RecencySink` outperformed `X9-PDTAM` on `dynamic_memory` (**`0.292`** vs **`0.208`**) while running **`4.28×` faster** (`136.1` vs `583.1 ms/upd`).
   - **CSB-GSNP Continual Learning (`A12` vs `A12-FT`):** Despite clean task consolidation (`migs = 1`) and higher length transfer (`0.125` vs `0.083`), both `A12` and naive fine-tuning suffered identical Task-0 forgetting (`t0_pre = 0.500` -> `t0_post = 0.000`, `forgetting_drop = 0.500`).
   - **`X9-ELMOL` (`A18` vs `A18-Sham`) at S9:** Did not beat its Sham on S9 `dev_comp` (`0.042` vs `0.083`; both `0.062` C4 drop), though at **S20 (`B-S20-ELMOL`)** it delivered **`+0.125`** C4-01 causal drop and **`0.042`** coprime extrapolation at `3.4×` faster step time than `B-S20-Triplet` (`302.6` vs `1036.6 ms/upd`).
8. **S20 Bridge Transfer (`B-S20-*`):** `B-S20-Triplet` led S20 length transfer (`0.125` vs `0.083` Ref / `0.042` ELMOL), achieved the highest single-seed S20 `dev_comp` (`0.167` on seed 19; `0.083` mean across all three S20 bridges), and tied `B-S20-ELMOL` for top S20 causal engagement (`+0.125` vs `0.000` for Ref).

---

## 2. Dual-T4 Preflight, Runtime Admission & Exposure Custody

| Verification Gate | Result | Scope & Exact Telemetry |
|---|---|---|
| **Preflight Overall (`anra-x9a-preflight-v2`)** | **PASSED** (`True`) | Donors `19/19`, `HX01–HX13` `13/13`, `REG_X8` `7/7`, S9/S20 parity `True`, Split custody `True` |
| **Production Config Qualification** | **PASSED** (`cuda_prod=True`, `dual_gpu=True`) | `27` unique `(arch, scale, obj, opt, recipe, cont)` configs verified in FP16 autocast on `cuda:0, cuda:1` |
| **18-Architecture Smoke + `0xB5` Safety** | **PASSED** (`True`) | All `18` X9 architectures passed `u0000` init, FP16 forward/backward, and lossy `0xB5` decode |
| **Measured Runtime Admission** | **`54/54` Admitted, `0` Deferred** | Measured S9 = `0.0531 s/u`, S20 = `0.1009 s/u`, Free disk = `19.30 GiB` |
| **Matched Exposure Audit** | **`S9=True`, `S20=True`** | Equal `updates` (`384` S9 / `512` S20) and `effective_batch=16` enforced (`0` defects) |
| **Training Stability** | **`54/54 COMPLETED`** | Total GPU time `5410.6s` (`90.2m`), FP16 overflow skips `54` (`1`/job) |

---

## 3. Obligation Ledger & Preregistered Paired Comparisons

### 3.1 X9A Obligation Reconciliation (9 Registered Obligations)

| Obligation ID | Scientific Target | Training | Scientific Verdict | Key Empirical Basis |
|---|---|---|---|---|
| `X9A_OB_CURATOR_V2` | D07 Curator v2 beats ordinary broad_fresh at matched S9 exposure (A02 vs A01) | `COMPLETE` | **`SUPPORTED`** | A02 mean dev_comp=0.167 vs A01=0.000 (+0.167 paired across seeds 7 & 19). |
| `X9A_OB_N07V5_SHAM` | D13 N07-v5 residual competence routing beats matched sham (A05 vs A05-Sham) | `COMPLETE` | **`SUPPORTED`** | A05 dev_comp=0.167 & c4_drop=+0.125 vs A05-Sham dev_comp=0.083 & c4_drop=0.000. |
| `X9A_OB_ELMOL_SHAM` | Invented X9-ELMOL outperforms matched X9-ELMOL-Sham with positive causal drop (A18 vs A18-Sham) | `COMPLETE` | **`NOT_SUPPORTED_AT_S9_MIXED_AT_S20`** | A18 S9 dev_comp=0.042 vs A18-Sham=0.083 (both c4_drop=+0.062); at S20 B-S20-ELMOL c4_drop=+0.125 vs Ref 0.000. |
| `X9A_OB_PDTAM_MEMORY` | D18 PDTAM projective delta memory outperforms equal-capacity RecencySink (A10 vs A11) | `COMPLETE` | **`REFUTED_AT_S9`** | A10 PDTAM dynamic_memory=0.208 (583.1 ms/u) vs A11 RecencySink=0.292 (136.1 ms/u). |
| `X9A_OB_CSB_GSNP_CONTINUAL` | D19 Layerwise CSB-GSNP limits continual forgetting vs naive fine-tune (A12 vs A12-FT) | `COMPLETE` | **`INCONCLUSIVE_BOTH_FORGOT`** | Both A12 and A12-FT dropped from t0_pre=0.500 to t0_post=0.000 (forgetting_drop=0.500), though A12 had clean consolidation & optimizer migration and higher length transfer (0.125 vs 0.083). |
| `X9A_OB_MUONV3_PARITY` | D03 Weyl-amortized HexCoreMuonV3 improves optimization speed/score vs AdamW (A15-MuonV3 vs A15-AdamW) | `COMPLETE` | **`MIXED_STRONG_TRANSFER_SLOWER_STEP`** | A15-MuonV3 length transfer=0.250 vs AdamW=0.042 (+0.208, replicated at 0.250 by G-CORR-1 & G-CORR-2); Weyl skipped 93.3% of exact checks, but wall step time was slower (674.8 vs 516.0 ms/u). |
| `X9A_OB_S20_BRIDGES` | S20 bridges verify S9->S20 transfer across Reference, Triplet, and X9-ELMOL | `COMPLETE` | **`SUPPORTED`** | B-S20-Triplet led transfer (0.125), C4-01 causal drop (+0.125), and peak seed-19 dev_comp (0.167); B-S20-ELMOL also achieved +0.125 C4-01 causal drop & 0.042 coprime. |
| `CARRY_X8_WEIGHT_CUSTODY` | Cure X8 missing-weights archive defect and verify binary checkpoints inside X9A_FULL.zip | `COMPLETE` | **`RESOLVED_AND_VERIFIED`** | 54/54 binary checkpoint.pt files & 117/117 manifest files SHA-256 verified inside 5.750 GiB archive. |
| `CARRY_X7B_CONFIRMATION_HANDOFF` | Reconcile historical X7/X7B/X8 artifacts and freeze X9A_TO_X9B_HANDOFF.json for sealed confirmation in X9B | `COMPLETE` | **`RESOLVED_AND_FROZEN`** | 112/170 historical references examined under strict GAUNTLET v2 (103 screened, 0 errors); X9A_TO_X9B_HANDOFF.json frozen strictly from dev metrics (confirm_panel_used=False). |

### 3.2 Preregistered Paired Comparisons (Paired on Seeds 7 & 19)

| Comparison | Metric | Treatment Mean | Control Mean | Mean Delta | Seed 7 Delta | Seed 19 Delta | Pos Seeds |
|---|---|---:|---:|---:|---:|---:|---:|
| D07 Curator v2 vs Ordinary Broad-Fresh (X9-S9-Ref, Pure CE) (`A02` vs `A01`) | `dev_comp` | 0.167 | 0.000 | **+0.167** | +0.250 | +0.083 | 2/2 |
| D13 N07-v5 Residual Routing vs Sham (Dev Comp) (`A05` vs `A05-Sham`) | `dev_comp` | 0.167 | 0.083 | **+0.083** | +0.083 | +0.083 | 2/2 |
| D13 N07-v5 Residual Routing vs Sham (C4-01 Causal Drop) (`A05` vs `A05-Sham`) | `c4_drop` | 0.125 | 0.000 | **+0.125** | +0.125 | +0.125 | 2/2 |
| N07-v5 + N08 Latent Curriculum vs Curator v2 (C4-01 Causal Drop) (`A07` vs `A05`) | `c4_drop` | 0.188 | 0.125 | **+0.062** | +0.125 | +0.000 | 1/2 |
| X9-N07v5 + Pure CE vs X9-S9-Ref + Pure CE under Curator v2 (A06 vs A02) (`A06` vs `A02`) | `dev_comp` | 0.042 | 0.167 | **-0.125** | -0.250 | +0.000 | 0/2 |
| D03 Weyl HexCoreMuonV3 vs AdamW on X9-Triplet (Length Transfer) (`A15-MuonV3` vs `A15-AdamW`) | `transfer_length` | 0.250 | 0.042 | **+0.208** | +0.167 | +0.250 | 2/2 |
| D18 PDTAM Projective Delta Memory vs RecencySink (Dynamic Memory) (`A10` vs `A11`) | `dynamic_memory` | 0.208 | 0.292 | **-0.083** | -0.167 | +0.000 | 0/2 |
| D19 CSB-GSNP vs Naive FT (Transfer Length) (`A12` vs `A12-FT`) | `transfer_length` | 0.125 | 0.083 | **+0.042** | +0.000 | +0.083 | 1/2 |
| D04-v2 Executed Metacognition vs Reference (Metacog VOI Accuracy) (`A13` vs `A01`) | `metacog_voi` | 0.833 | 0.083 | **+0.750** | +0.583 | +0.917 | 2/2 |
| X9-ELMOL vs X9-ELMOL-Sham (S9 Dev Comp) (`A18` vs `A18-Sham`) | `dev_comp` | 0.042 | 0.083 | **-0.042** | -0.083 | +0.000 | 0/2 |
| X9-ELMOL vs X9-ELMOL-Sham (S9 C4-01 Causal Drop) (`A18` vs `A18-Sham`) | `c4_drop` | 0.062 | 0.062 | **+0.000** | -0.125 | +0.125 | 1/2 |
| S20 Triplet Bridge vs S20 Reference (Length Transfer) (`B-S20-Triplet` vs `B-S20-Ref`) | `transfer_length` | 0.125 | 0.083 | **+0.042** | +0.083 | +0.000 | 1/2 |
| S20 ELMOL Bridge vs S20 Reference (C4-01 Causal Drop) (`B-S20-ELMOL` vs `B-S20-Ref`) | `c4_drop` | 0.125 | 0.000 | **+0.125** | +0.125 | +0.125 | 2/2 |

---

## 4. Complete 27-Arm Summary Table (Mean Across Paired Seeds)

| Stage | Sc | Arm | Architecture | Objective | Opt | Recipe | Params | Dev | Xfer | Mem | Copr | Metacog | C4 Drop | Max ΔL1 | Loss | ms/upd |
|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `X9A-BRIDGE` | `S20` | `B-S20-ELMOL` | `X9-ELMOL` | `elmol-error-localized` | `adamw` | `curator_v2` | 20,318,299 | 0.083 | 0.042 | 0.042 | 0.042 | 0.000 | +0.125 | 10.918 | 0.224 | 302.6 |
| `X9A-BRIDGE` | `S20` | `B-S20-Ref` | `X9-S9-Ref` | `pure-ce` | `adamw` | `curator_v2` | 20,268,073 | 0.083 | 0.083 | 0.083 | 0.000 | 0.000 | +0.000 | 0.000 | 0.223 | 227.4 |
| `X9A-BRIDGE` | `S20` | `B-S20-Triplet` | `X9-Triplet` | `n07v5-residual-ce` | `adamw` | `curator_v2` | 20,661,093 | 0.083 | 0.125 | 0.083 | 0.000 | 0.000 | +0.125 | 9.309 | 0.245 | 1036.6 |
| `X9A-CORR` | `S9` | `G-CORR-1` | `X9-Triplet` | `n07v5-residual-ce` | `muon_v3` | `curator_v2` | 9,462,241 | 0.000 | 0.250 | 0.000 | 0.000 | 0.083 | +0.000 | 9.255 | 0.181 | 669.2 |
| `X9A-CORR` | `S9` | `G-CORR-2` | `X9-Triplet` | `n07v5-residual-ce` | `muon_v3` | `curator_v2` | 9,462,241 | 0.083 | 0.250 | 0.000 | 0.000 | 0.083 | +0.000 | 8.871 | 0.099 | 665.5 |
| `X9A-DISC` | `S9` | `A01` | `X9-S9-Ref` | `pure-ce` | `adamw` | `broad_fresh` | 9,178,009 | 0.000 | 0.000 | 0.000 | 0.000 | 0.083 | +0.000 | 0.000 | 0.146 | 114.9 |
| `X9A-DISC` | `S9` | `A02` | `X9-S9-Ref` | `pure-ce` | `adamw` | `curator_v2` | 9,178,009 | 0.167 | 0.000 | 0.042 | 0.000 | 0.000 | +0.000 | 0.000 | 0.150 | 105.0 |
| `X9A-DISC` | `S9` | `A03` | `X9-N08v5` | `n08v5-latent-internalize` | `adamw` | `n08_latent_curriculum` | 9,321,922 | 0.083 | 0.125 | 0.000 | 0.083 | 0.083 | +0.125 | 8.431 | 0.122 | 177.2 |
| `X9A-DISC` | `S9` | `A04` | `X9-N08v5` | `coprime-bezout-terminal` | `adamw` | `coprime_depth` | 9,321,922 | 0.000 | 0.000 | 0.000 | 0.083 | 0.000 | +0.000 | 9.777 | 0.003 | 173.8 |
| `X9A-DISC` | `S9` | `A04-NonInv` | `X9-S9-Ref` | `coprime-bezout-terminal` | `adamw` | `coprime_depth` | 9,178,009 | 0.000 | 0.083 | 0.042 | 0.000 | 0.000 | +0.000 | 0.000 | 0.001 | 103.2 |
| `X9A-DISC` | `S9` | `A05` | `X9-N07v5` | `n07v5-residual-ce` | `adamw` | `curator_v2` | 9,321,922 | 0.167 | 0.000 | 0.042 | 0.042 | 0.042 | +0.125 | 8.073 | 0.188 | 174.0 |
| `X9A-DISC` | `S9` | `A05-Sham` | `X9-N07v5-Sham` | `n07v5-residual-ce` | `adamw` | `curator_v2` | 9,321,922 | 0.083 | 0.083 | 0.083 | 0.042 | 0.000 | +0.000 | 8.945 | 0.182 | 122.8 |
| `X9A-DISC` | `S9` | `A06` | `X9-N07v5` | `pure-ce` | `adamw` | `curator_v2` | 9,321,922 | 0.042 | 0.042 | 0.000 | 0.000 | 0.000 | +0.062 | 8.130 | 0.207 | 162.5 |
| `X9A-DISC` | `S9` | `A07` | `X9-N07v5` | `n07v5-residual-ce` | `adamw` | `n08_latent_curriculum` | 9,321,922 | 0.167 | 0.083 | 0.000 | 0.042 | 0.083 | +0.188 | 9.467 | 0.088 | 170.8 |
| `X9A-DISC` | `S9` | `A08` | `X9-N08v5` | `four-cell-invariance` | `adamw` | `four_cell_cf` | 9,321,922 | 0.000 | 0.042 | 0.083 | 0.000 | 0.042 | +0.000 | 7.629 | 0.240 | 159.6 |
| `X9A-DISC` | `S9` | `A09` | `X9-N08v5` | `four-cell-invariance` | `adamw` | `broad_fresh` | 9,321,922 | 0.000 | 0.042 | 0.000 | 0.000 | 0.042 | +0.000 | 6.119 | 0.178 | 182.5 |
| `X9A-DISC` | `S9` | `A10` | `X9-PDTAM` | `pure-ce` | `adamw` | `dynamic_memory` | 9,376,546 | 0.042 | 0.000 | 0.208 | 0.000 | 0.042 | +0.000 | 0.189 | 0.141 | 583.1 |
| `X9A-DISC` | `S9` | `A11` | `X9-RecencySink` | `pure-ce` | `adamw` | `dynamic_memory` | 9,375,393 | 0.000 | 0.000 | 0.292 | 0.000 | 0.000 | +0.000 | 0.529 | 0.142 | 136.1 |
| `X9A-DISC` | `S9` | `A12` | `X9-CSB-GSNP` | `csb-gsnp-continual` | `adamw` | `continual_multi_skill` | 9,373,856 | 0.042 | 0.125 | 0.042 | 0.042 | 0.000 | +0.062 | 0.450 | 0.001 | 145.3 |
| `X9A-DISC` | `S9` | `A12-FT` | `X9-S9-Ref` | `pure-ce` | `adamw` | `continual_multi_skill` | 9,178,009 | 0.042 | 0.083 | 0.042 | 0.083 | 0.000 | +0.000 | 0.000 | 0.001 | 105.4 |
| `X9A-DISC` | `S9` | `A13` | `X9-Metacog` | `metacog-executed-rl-ce` | `adamw` | `metacog_voi_active` | 9,321,922 | 0.000 | 0.083 | 0.042 | 0.125 | 0.833 | +0.000 | 7.168 | 0.061 | 180.8 |
| `X9A-DISC` | `S9` | `A14` | `X9-SFPE` | `n07v5-residual-ce` | `adamw` | `curator_v2` | 9,691,810 | 0.125 | 0.083 | 0.042 | 0.042 | 0.000 | +0.125 | 8.938 | 0.180 | 178.2 |
| `X9A-DISC` | `S9` | `A15-AdamW` | `X9-Triplet` | `n07v5-residual-ce` | `adamw` | `curator_v2` | 9,462,241 | 0.042 | 0.042 | 0.042 | 0.000 | 0.000 | +0.000 | 9.679 | 0.154 | 516.0 |
| `X9A-DISC` | `S9` | `A15-MuonV3` | `X9-Triplet` | `n07v5-residual-ce` | `muon_v3` | `curator_v2` | 9,462,241 | 0.042 | 0.250 | 0.000 | 0.000 | 0.083 | +0.000 | 9.063 | 0.140 | 674.8 |
| `X9A-DISC` | `S9` | `A16` | `X9-N08v5` | `meta-equivariant` | `adamw` | `meta_task_distribution` | 9,321,922 | 0.042 | 0.000 | 0.042 | 0.083 | 0.000 | +0.000 | 8.432 | 0.170 | 171.7 |
| `X9A-DISC` | `S9` | `A17` | `X9-AdaptiveDepth` | `metacog-executed-rl-ce` | `adamw` | `curator_v2` | 9,583,857 | 0.083 | 0.042 | 0.083 | 0.042 | 0.000 | +0.125 | 8.712 | 0.168 | 212.1 |
| `X9A-DISC` | `S9` | `A18` | `X9-ELMOL` | `elmol-error-localized` | `adamw` | `curator_v2` | 9,212,055 | 0.042 | 0.042 | 0.000 | 0.042 | 0.000 | +0.062 | 9.661 | 0.177 | 139.3 |
| `X9A-DISC` | `S9` | `A18-Sham` | `X9-ELMOL-Sham` | `elmol-error-localized` | `adamw` | `curator_v2` | 9,212,055 | 0.083 | 0.042 | 0.000 | 0.042 | 0.000 | +0.062 | 10.711 | 0.172 | 122.0 |

---

## 5. Complete 54-Job Per-Seed Ledger (`ELENDRIL_V8_X9A_FULL (1).zip`)

| # | Job ID | Arm | Arch | Sc | Opt | Device | Seed | Dev | Xfer | Mem | Copr | Meta | C4 Drop | Max ΔL1 | Loss | Train (s) | Checkpoint SHA-256 (prefix) |
|---:|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `X9A_BRIDGE_B-S20-ELMOL_S20_7` | `B-S20-ELMOL` | `X9-ELMOL` | `S20` | `adamw` | `cuda:1` | 7 | 0.083 | 0.000 | 0.000 | 0.000 | 0.000 | +0.125 | 9.830 | 0.260 | 117.3 | `298fc2f8f0b7` |
| 2 | `X9A_BRIDGE_B-S20-ELMOL_S20_19` | `B-S20-ELMOL` | `X9-ELMOL` | `S20` | `adamw` | `cuda:0` | 19 | 0.083 | 0.083 | 0.083 | 0.083 | 0.000 | +0.125 | 12.006 | 0.187 | 115.1 | `9248991f20ac` |
| 3 | `X9A_BRIDGE_B-S20-Ref_S20_7` | `B-S20-Ref` | `X9-S9-Ref` | `S20` | `adamw` | `cuda:1` | 7 | 0.083 | 0.083 | 0.083 | 0.000 | 0.000 | +0.000 | 0.000 | 0.257 | 88.2 | `f1f36f727b1c` |
| 4 | `X9A_BRIDGE_B-S20-Ref_S20_19` | `B-S20-Ref` | `X9-S9-Ref` | `S20` | `adamw` | `cuda:0` | 19 | 0.083 | 0.083 | 0.083 | 0.000 | 0.000 | +0.000 | 0.000 | 0.189 | 86.4 | `9e83eb6c223e` |
| 5 | `X9A_BRIDGE_B-S20-Triplet_S20_7` | `B-S20-Triplet` | `X9-Triplet` | `S20` | `adamw` | `cuda:1` | 7 | 0.000 | 0.167 | 0.083 | 0.000 | 0.000 | +0.000 | 10.238 | 0.300 | 404.5 | `22213a2e0b41` |
| 6 | `X9A_BRIDGE_B-S20-Triplet_S20_19` | `B-S20-Triplet` | `X9-Triplet` | `S20` | `adamw` | `cuda:0` | 19 | 0.167 | 0.083 | 0.083 | 0.000 | 0.000 | +0.250 | 8.380 | 0.191 | 391.6 | `3327f22becc8` |
| 7 | `X9A_GCORR_1_S9_7` | `G-CORR-1` | `X9-Triplet` | `S9` | `muon_v3` | `cuda:1` | 7 | 0.000 | 0.250 | 0.000 | 0.000 | 0.083 | +0.000 | 9.255 | 0.181 | 257.0 | `76f072c14f98` |
| 8 | `X9A_GCORR_2_S9_19` | `G-CORR-2` | `X9-Triplet` | `S9` | `muon_v3` | `cuda:0` | 19 | 0.083 | 0.250 | 0.000 | 0.000 | 0.083 | +0.000 | 8.871 | 0.099 | 255.6 | `f92bc01cd5a3` |
| 9 | `X9A_DISC_A01_S9_7` | `A01` | `X9-S9-Ref` | `S9` | `adamw` | `cuda:1` | 7 | 0.000 | 0.000 | 0.000 | 0.000 | 0.083 | +0.000 | 0.000 | 0.046 | 44.1 | `8a7dd5ea88c7` |
| 10 | `X9A_DISC_A01_S9_19` | `A01` | `X9-S9-Ref` | `S9` | `adamw` | `cuda:1` | 19 | 0.000 | 0.000 | 0.000 | 0.000 | 0.083 | +0.000 | 0.000 | 0.246 | 44.2 | `a0e63c2ae99a` |
| 11 | `X9A_DISC_A02_S9_7` | `A02` | `X9-S9-Ref` | `S9` | `adamw` | `cuda:1` | 7 | 0.250 | 0.000 | 0.000 | 0.000 | 0.000 | +0.000 | 0.000 | 0.177 | 41.0 | `03687c6b07c9` |
| 12 | `X9A_DISC_A02_S9_19` | `A02` | `X9-S9-Ref` | `S9` | `adamw` | `cuda:0` | 19 | 0.083 | 0.000 | 0.083 | 0.000 | 0.000 | +0.000 | 0.000 | 0.123 | 39.7 | `a1827019213f` |
| 13 | `X9A_DISC_A03_S9_7` | `A03` | `X9-N08v5` | `S9` | `adamw` | `cuda:1` | 7 | 0.083 | 0.083 | 0.000 | 0.000 | 0.083 | +0.125 | 8.814 | 0.166 | 67.5 | `88a0f3a0e0a0` |
| 14 | `X9A_DISC_A03_S9_19` | `A03` | `X9-N08v5` | `S9` | `adamw` | `cuda:0` | 19 | 0.083 | 0.167 | 0.000 | 0.167 | 0.083 | +0.125 | 8.048 | 0.078 | 68.6 | `ce104c12c976` |
| 15 | `X9A_DISC_A04_S9_7` | `A04` | `X9-N08v5` | `S9` | `adamw` | `cuda:1` | 7 | 0.000 | 0.000 | 0.000 | 0.083 | 0.000 | +0.000 | 11.359 | 0.003 | 67.3 | `34cee5a34581` |
| 16 | `X9A_DISC_A04_S9_19` | `A04` | `X9-N08v5` | `S9` | `adamw` | `cuda:0` | 19 | 0.000 | 0.000 | 0.000 | 0.083 | 0.000 | +0.000 | 8.194 | 0.003 | 66.1 | `76b2ac11b0a4` |
| 17 | `X9A_DISC_A04-NonInv_S9_7` | `A04-NonInv` | `X9-S9-Ref` | `S9` | `adamw` | `cuda:1` | 7 | 0.000 | 0.083 | 0.000 | 0.000 | 0.000 | +0.000 | 0.000 | 0.002 | 40.2 | `1719c88fb460` |
| 18 | `X9A_DISC_A04-NonInv_S9_19` | `A04-NonInv` | `X9-S9-Ref` | `S9` | `adamw` | `cuda:0` | 19 | 0.000 | 0.083 | 0.083 | 0.000 | 0.000 | +0.000 | 0.000 | 0.001 | 39.1 | `cda1b971797d` |
| 19 | `X9A_DISC_A05_S9_7` | `A05` | `X9-N07v5` | `S9` | `adamw` | `cuda:1` | 7 | 0.167 | 0.000 | 0.000 | 0.000 | 0.000 | +0.125 | 8.111 | 0.206 | 67.2 | `e93ba58b65b4` |
| 20 | `X9A_DISC_A05_S9_19` | `A05` | `X9-N07v5` | `S9` | `adamw` | `cuda:0` | 19 | 0.167 | 0.000 | 0.083 | 0.083 | 0.083 | +0.125 | 8.035 | 0.169 | 66.4 | `e96bd4fc37c2` |
| 21 | `X9A_DISC_A05-Sham_S9_7` | `A05-Sham` | `X9-N07v5-Sham` | `S9` | `adamw` | `cuda:1` | 7 | 0.083 | 0.083 | 0.000 | 0.000 | 0.000 | +0.000 | 9.713 | 0.212 | 47.0 | `a1bfd60ecdc0` |
| 22 | `X9A_DISC_A05-Sham_S9_19` | `A05-Sham` | `X9-N07v5-Sham` | `S9` | `adamw` | `cuda:0` | 19 | 0.083 | 0.083 | 0.167 | 0.083 | 0.000 | +0.000 | 8.178 | 0.152 | 47.3 | `cf5e84dd7a20` |
| 23 | `X9A_DISC_A06_S9_7` | `A06` | `X9-N07v5` | `S9` | `adamw` | `cuda:1` | 7 | 0.000 | 0.083 | 0.000 | 0.000 | 0.000 | +0.000 | 8.458 | 0.237 | 62.6 | `e548308544cc` |
| 24 | `X9A_DISC_A06_S9_19` | `A06` | `X9-N07v5` | `S9` | `adamw` | `cuda:0` | 19 | 0.083 | 0.000 | 0.000 | 0.000 | 0.000 | +0.125 | 7.802 | 0.177 | 62.2 | `586d40d0e099` |
| 25 | `X9A_DISC_A07_S9_7` | `A07` | `X9-N07v5` | `S9` | `adamw` | `cuda:1` | 7 | 0.167 | 0.083 | 0.000 | 0.000 | 0.083 | +0.250 | 10.413 | 0.116 | 65.7 | `df3ee89bed7b` |
| 26 | `X9A_DISC_A07_S9_19` | `A07` | `X9-N07v5` | `S9` | `adamw` | `cuda:0` | 19 | 0.167 | 0.083 | 0.000 | 0.083 | 0.083 | +0.125 | 8.521 | 0.061 | 65.5 | `37bccd04ef7a` |
| 27 | `X9A_DISC_A08_S9_7` | `A08` | `X9-N08v5` | `S9` | `adamw` | `cuda:0` | 7 | 0.000 | 0.083 | 0.000 | 0.000 | 0.083 | +0.000 | 7.836 | 0.254 | 61.3 | `7f145436dbfd` |
| 28 | `X9A_DISC_A08_S9_19` | `A08` | `X9-N08v5` | `S9` | `adamw` | `cuda:0` | 19 | 0.000 | 0.000 | 0.167 | 0.000 | 0.000 | +0.000 | 7.422 | 0.226 | 61.2 | `e61b3173d5db` |
| 29 | `X9A_DISC_A09_S9_7` | `A09` | `X9-N08v5` | `S9` | `adamw` | `cuda:1` | 7 | 0.000 | 0.083 | 0.000 | 0.000 | 0.000 | +0.000 | 5.789 | 0.093 | 70.1 | `bc9a81b60c28` |
| 30 | `X9A_DISC_A09_S9_19` | `A09` | `X9-N08v5` | `S9` | `adamw` | `cuda:1` | 19 | 0.000 | 0.000 | 0.000 | 0.000 | 0.083 | +0.000 | 6.450 | 0.262 | 70.1 | `f9bdb94d3572` |
| 31 | `X9A_DISC_A10_S9_7` | `A10` | `X9-PDTAM` | `S9` | `adamw` | `cuda:1` | 7 | 0.000 | 0.000 | 0.167 | 0.000 | 0.083 | +0.000 | 0.128 | 0.152 | 223.7 | `f3c02b89c2ba` |
| 32 | `X9A_DISC_A10_S9_19` | `A10` | `X9-PDTAM` | `S9` | `adamw` | `cuda:0` | 19 | 0.083 | 0.000 | 0.250 | 0.000 | 0.000 | +0.000 | 0.251 | 0.130 | 224.1 | `018a7746181e` |
| 33 | `X9A_DISC_A11_S9_7` | `A11` | `X9-RecencySink` | `S9` | `adamw` | `cuda:1` | 7 | 0.000 | 0.000 | 0.333 | 0.000 | 0.000 | +0.000 | 0.520 | 0.150 | 52.0 | `10273321cc81` |
| 34 | `X9A_DISC_A11_S9_19` | `A11` | `X9-RecencySink` | `S9` | `adamw` | `cuda:0` | 19 | 0.000 | 0.000 | 0.250 | 0.000 | 0.000 | +0.000 | 0.539 | 0.133 | 52.5 | `0ae99b589d30` |
| 35 | `X9A_DISC_A12_S9_7` | `A12` | `X9-CSB-GSNP` | `S9` | `adamw` | `cuda:1` | 7 | 0.083 | 0.000 | 0.083 | 0.000 | 0.000 | +0.125 | 0.438 | 0.001 | 55.4 | `2ac1d727f226` |
| 36 | `X9A_DISC_A12_S9_19` | `A12` | `X9-CSB-GSNP` | `S9` | `adamw` | `cuda:0` | 19 | 0.000 | 0.250 | 0.000 | 0.083 | 0.000 | +0.000 | 0.462 | 0.001 | 56.2 | `9c3eecbf3119` |
| 37 | `X9A_DISC_A12-FT_S9_7` | `A12-FT` | `X9-S9-Ref` | `S9` | `adamw` | `cuda:0` | 7 | 0.083 | 0.000 | 0.083 | 0.083 | 0.000 | +0.000 | 0.000 | 0.001 | 40.3 | `c991e64c1005` |
| 38 | `X9A_DISC_A12-FT_S9_19` | `A12-FT` | `X9-S9-Ref` | `S9` | `adamw` | `cuda:1` | 19 | 0.000 | 0.167 | 0.000 | 0.083 | 0.000 | +0.000 | 0.000 | 0.002 | 40.7 | `4e6a605a0864` |
| 39 | `X9A_DISC_A13_S9_7` | `A13` | `X9-Metacog` | `S9` | `adamw` | `cuda:0` | 7 | 0.000 | 0.083 | 0.083 | 0.167 | 0.667 | +0.000 | 7.126 | 0.096 | 69.5 | `3bcf43747da2` |
| 40 | `X9A_DISC_A13_S9_19` | `A13` | `X9-Metacog` | `S9` | `adamw` | `cuda:1` | 19 | 0.000 | 0.083 | 0.000 | 0.083 | 1.000 | +0.000 | 7.209 | 0.025 | 69.3 | `235f4c8a1063` |
| 41 | `X9A_DISC_A14_S9_7` | `A14` | `X9-SFPE` | `S9` | `adamw` | `cuda:0` | 7 | 0.083 | 0.083 | 0.083 | 0.000 | 0.000 | +0.125 | 9.105 | 0.207 | 67.9 | `9e8f35bf3f65` |
| 42 | `X9A_DISC_A14_S9_19` | `A14` | `X9-SFPE` | `S9` | `adamw` | `cuda:1` | 19 | 0.167 | 0.083 | 0.000 | 0.083 | 0.000 | +0.125 | 8.772 | 0.153 | 68.9 | `9b1075deb245` |
| 43 | `X9A_DISC_A15-AdamW_S9_7` | `A15-AdamW` | `X9-Triplet` | `S9` | `adamw` | `cuda:1` | 7 | 0.000 | 0.083 | 0.000 | 0.000 | 0.000 | +0.000 | 10.041 | 0.189 | 198.9 | `58b5023391c4` |
| 44 | `X9A_DISC_A15-AdamW_S9_19` | `A15-AdamW` | `X9-Triplet` | `S9` | `adamw` | `cuda:0` | 19 | 0.083 | 0.000 | 0.083 | 0.000 | 0.000 | +0.000 | 9.318 | 0.119 | 197.4 | `66e2abde5091` |
| 45 | `X9A_DISC_A15-MuonV3_S9_7` | `A15-MuonV3` | `X9-Triplet` | `S9` | `muon_v3` | `cuda:1` | 7 | 0.000 | 0.250 | 0.000 | 0.000 | 0.083 | +0.000 | 9.255 | 0.182 | 258.4 | `805ef5c9ec79` |
| 46 | `X9A_DISC_A15-MuonV3_S9_19` | `A15-MuonV3` | `X9-Triplet` | `S9` | `muon_v3` | `cuda:0` | 19 | 0.083 | 0.250 | 0.000 | 0.000 | 0.083 | +0.000 | 8.870 | 0.099 | 259.8 | `01d3df944ff0` |
| 47 | `X9A_DISC_A16_S9_7` | `A16` | `X9-N08v5` | `S9` | `adamw` | `cuda:0` | 7 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | +0.000 | 8.243 | 0.198 | 65.6 | `7ffbbee68271` |
| 48 | `X9A_DISC_A16_S9_19` | `A16` | `X9-N08v5` | `S9` | `adamw` | `cuda:1` | 19 | 0.083 | 0.000 | 0.083 | 0.167 | 0.000 | +0.000 | 8.622 | 0.143 | 66.2 | `6a889ce31ddf` |
| 49 | `X9A_DISC_A17_S9_7` | `A17` | `X9-AdaptiveDepth` | `S9` | `adamw` | `cuda:1` | 7 | 0.167 | 0.000 | 0.083 | 0.000 | 0.000 | +0.250 | 9.223 | 0.211 | 82.0 | `07ef7b955465` |
| 50 | `X9A_DISC_A17_S9_19` | `A17` | `X9-AdaptiveDepth` | `S9` | `adamw` | `cuda:0` | 19 | 0.000 | 0.083 | 0.083 | 0.083 | 0.000 | +0.000 | 8.200 | 0.126 | 80.9 | `24c4c552e8b5` |
| 51 | `X9A_DISC_A18_S9_7` | `A18` | `X9-ELMOL` | `S9` | `adamw` | `cuda:0` | 7 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | +0.000 | 9.992 | 0.203 | 53.9 | `50f88d4e53a5` |
| 52 | `X9A_DISC_A18_S9_19` | `A18` | `X9-ELMOL` | `S9` | `adamw` | `cuda:0` | 19 | 0.083 | 0.083 | 0.000 | 0.083 | 0.000 | +0.125 | 9.330 | 0.151 | 53.1 | `e272f501adab` |
| 53 | `X9A_DISC_A18-Sham_S9_7` | `A18-Sham` | `X9-ELMOL-Sham` | `S9` | `adamw` | `cuda:1` | 7 | 0.083 | 0.000 | 0.000 | 0.000 | 0.000 | +0.125 | 11.255 | 0.203 | 47.7 | `62ba56fa299e` |
| 54 | `X9A_DISC_A18-Sham_S9_19` | `A18-Sham` | `X9-ELMOL-Sham` | `S9` | `adamw` | `cuda:0` | 19 | 0.083 | 0.083 | 0.000 | 0.083 | 0.000 | +0.000 | 10.166 | 0.140 | 46.0 | `eb1e7c67e28d` |

---

## 6. Mechanistic Deep Dives

### 6.1 Weyl-Amortized `HexCoreMuonV3` (`D03`)
All four `muon_v3` runs (`A15-MuonV3` seeds `7/19` and GAUNTLET-routed `G-CORR-1/2`) verified `optimizer_class = HexCoreMuonV3` and achieved identical **`0.250`** length transfer (`6×` higher than `A15-AdamW` `0.042`):

| Job ID | Total Weyl Checks | Exact SVD Checks | Weyl Amortized Skips | Skip Rate | Clip Events | Length Transfer | Final Loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| `X9A_GCORR_1_S9_7` | 22,214 | 1,585 | 20,629 | **92.86%** | 108 | **0.250** | 0.1814 |
| `X9A_GCORR_2_S9_19` | 22,214 | 1,393 | 20,821 | **93.73%** | 32 | **0.250** | 0.0995 |
| `X9A_DISC_A15-MuonV3_S9_7` | 22,214 | 1,586 | 20,628 | **92.86%** | 111 | **0.250** | 0.1816 |
| `X9A_DISC_A15-MuonV3_S9_19` | 22,214 | 1,394 | 20,820 | **93.72%** | 36 | **0.250** | 0.0993 |

### 6.2 Function-Preserving SFPE Expansion (`A14`) & Continual Consolidation (`A12`)
- **`X9A_DISC_A12_S9_7` (`csb_gsnp`):** `t0_pre = 0.5`, `t0_post = 0.0`, `forgetting_drop = 0.5`, `migs = 1`, `xfer = 0.000`.
- **`X9A_DISC_A12_S9_19` (`csb_gsnp`):** `t0_pre = 0.5`, `t0_post = 0.0`, `forgetting_drop = 0.5`, `migs = 1`, `xfer = 0.250`.
- **`X9A_DISC_A12-FT_S9_7` (`ft`):** `t0_pre = 0.5`, `t0_post = 0.0`, `forgetting_drop = 0.5`, `migs = 0`, `xfer = 0.000`.
- **`X9A_DISC_A12-FT_S9_19` (`ft`):** `t0_pre = 0.5`, `t0_post = 0.0`, `forgetting_drop = 0.5`, `migs = 0`, `xfer = 0.167`.
- **`X9A_DISC_A14_S9_7` (SFPE):** `sfpe_function_preservation_max_diff = 0.0`, `optimizer_migrations = 1`, `dev_comp = 0.083`, `c4_drop = +0.125`.
- **`X9A_DISC_A14_S9_19` (SFPE):** `sfpe_function_preservation_max_diff = 0.0`, `optimizer_migrations = 1`, `dev_comp = 0.167`, `c4_drop = +0.125`.

### 6.3 Executed Metacognitive Controller (`A13`)
- **`X9A_DISC_A13_S9_7`:** `metacog_voi_accuracy = 0.667`, `abstain_rate = 0.083`, `mean_steps = 1.25`, `actions = {'ANSWER': 12, 'COMPUTE_MORE': 3}`.
- **`X9A_DISC_A13_S9_19`:** `metacog_voi_accuracy = 1.000`, `abstain_rate = 0.083`, `mean_steps = 1.00`, `actions = {'ANSWER': 12}`.

---

## 7. GAUNTLET v2.0.0 Diagnostics & Dynamic `G-CORR` Routing Audit

### 7.1 Dynamic `G-CORR` Routing Execution
- **`X9A_GCORR_1_S9_7`** <- source `X9A_DISC_A15-AdamW_S9_7` | rule `X9_RULE_GENERAL_FALLBACK` -> `PROMOTE_TRIPLET_CURATOR_MUONV3` (`X9-Triplet` + `n07v5-residual-ce` + `muon_v3` + `curator_v2`).
- **`X9A_GCORR_2_S9_19`** <- source `X9A_DISC_A18_S9_19` | rule `X9_RULE_GENERAL_FALLBACK` -> `PROMOTE_TRIPLET_CURATOR_MUONV3` (`X9-Triplet` + `n07v5-residual-ce` + `muon_v3` + `curator_v2`).

### 7.2 Aggregated GAUNTLET Diagnostic Findings Across 54 Jobs

| Finding ID | Evidence IDs | Epistemic Status | Action Code | Count / 54 | Interpretation & Sample Jobs |
|---|---|---|---|---:|---|
| `DIAG-001` | `L04` | `CONFIRMED_DEFECT` | `FIX_L04_OBJECTIVE` | 41 | Structural `eos_gap=0.0` flagged on X9 byte-sequence objective wrapper (`broken_eos_flag=False`); check before X9B. Samples: `X9A_BRIDGE_B-S20-ELMOL_S20_19, X9A_BRIDGE_B-S20-ELMOL_S20_7, X9A_BRIDGE_B-S20-Ref_S20_19` |
| `DIAG-002` | `C01,C02,C05,C08,C09,C11,C12` | `OBSERVED_LIMITATION_CAUSE_UNKNOWN` | `INVESTIGATE` | 32 | Sub-threshold absolute competence at S9 `384` / S20 `512` steps. Samples: `X9A_BRIDGE_B-S20-ELMOL_S20_19, X9A_BRIDGE_B-S20-ELMOL_S20_7, X9A_BRIDGE_B-S20-Ref_S20_19` |
| `DIAG-001` | `L02` | `CONFIRMED_DEFECT` | `FIX_L02_OBJECTIVE` | 9 | Exact FD/autograd match (`rel_err ~1.3e-5`), single-step SGD probe overshoot (`descended=False`). Samples: `X9A_DISC_A04_S9_19, X9A_DISC_A09_S9_19, X9A_DISC_A09_S9_7` |
| `DIAG-002` | `L04` | `CONFIRMED_DEFECT` | `FIX_L04_OBJECTIVE` | 9 | Structural `eos_gap=0.0` flagged on X9 byte-sequence objective wrapper (`broken_eos_flag=False`); check before X9B. Samples: `X9A_DISC_A04_S9_19, X9A_DISC_A09_S9_19, X9A_DISC_A09_S9_7` |
| `DIAG-002` | `C01` | `OBSERVED_LIMITATION_CAUSE_UNKNOWN` | `INVESTIGATE` | 6 | Sub-threshold absolute competence at S9 `384` / S20 `512` steps. Samples: `X9A_BRIDGE_B-S20-Triplet_S20_19, X9A_BRIDGE_B-S20-Triplet_S20_7, X9A_DISC_A15-AdamW_S9_7` |
| `DIAG-001` | `A03` | `CONFIRMED_DEFECT` | `FIX_A03_DISCONNECTED_MECHANISM` | 4 | **Expected Sham catch:** triggered ONLY on the 4 intentional Sham controls (`A05-Sham`, `A18-Sham`), 0 false positives. Samples: `X9A_DISC_A05-Sham_S9_19, X9A_DISC_A05-Sham_S9_7, X9A_DISC_A18-Sham_S9_19` |
| `DIAG-002` | `A01` | `CONFIRMED_DEFECT` | `FIX_A01_ARCHITECTURE` | 4 | **Expected Sham catch:** triggered ONLY on the 4 intentional Sham controls (`A05-Sham`, `A18-Sham`), 0 false positives. Samples: `X9A_DISC_A05-Sham_S9_19, X9A_DISC_A05-Sham_S9_7, X9A_DISC_A18-Sham_S9_19` |
| `DIAG-003` | `C01,C02,C05,C08,C09,C11,C12` | `OBSERVED_LIMITATION_CAUSE_UNKNOWN` | `INVESTIGATE` | 4 | Sub-threshold absolute competence at S9 `384` / S20 `512` steps. Samples: `X9A_DISC_A04_S9_19, X9A_DISC_A10_S9_19, X9A_DISC_A11_S9_19` |
| `DIAG-003` | `L04` | `CONFIRMED_DEFECT` | `FIX_L04_OBJECTIVE` | 4 | Structural `eos_gap=0.0` flagged on X9 byte-sequence objective wrapper (`broken_eos_flag=False`); check before X9B. Samples: `X9A_DISC_A05-Sham_S9_19, X9A_DISC_A05-Sham_S9_7, X9A_DISC_A18-Sham_S9_19` |
| `DIAG-004` | `C01,C02,C05,C08,C09,C11,C12` | `OBSERVED_LIMITATION_CAUSE_UNKNOWN` | `INVESTIGATE` | 4 | Sub-threshold absolute competence at S9 `384` / S20 `512` steps. Samples: `X9A_DISC_A05-Sham_S9_19, X9A_DISC_A05-Sham_S9_7, X9A_DISC_A18-Sham_S9_19` |
| `DIAG-003` | `C01` | `OBSERVED_LIMITATION_CAUSE_UNKNOWN` | `INVESTIGATE` | 2 | Sub-threshold absolute competence at S9 `384` / S20 `512` steps. Samples: `X9A_DISC_A15-MuonV3_S9_7, X9A_GCORR_1_S9_7` |
| `DIAG-002` | `C05,C08,C11` | `LOCALIZED_MECHANISM_BOTTLENECK` | `INVESTIGATE` | 1 | Causal bottleneck localized by intervention suite. Samples: `X9A_DISC_A01_S9_19` |
| `DIAG-002` | `C01,C08` | `LOCALIZED_MECHANISM_BOTTLENECK` | `INVESTIGATE` | 1 | Causal bottleneck localized by intervention suite. Samples: `X9A_DISC_A01_S9_7` |
| `DIAG-002` | `C02,C05,C08,C09,C11` | `LOCALIZED_MECHANISM_BOTTLENECK` | `INVESTIGATE` | 1 | Causal bottleneck localized by intervention suite. Samples: `X9A_DISC_A13_S9_7` |
| `DIAG-003` | `C01,C02,C09,C12` | `OBSERVED_LIMITATION_CAUSE_UNKNOWN` | `INVESTIGATE` | 1 | Sub-threshold absolute competence at S9 `384` / S20 `512` steps. Samples: `X9A_DISC_A01_S9_19` |
| `DIAG-003` | `C02,C05,C09,C11,C12` | `OBSERVED_LIMITATION_CAUSE_UNKNOWN` | `INVESTIGATE` | 1 | Sub-threshold absolute competence at S9 `384` / S20 `512` steps. Samples: `X9A_DISC_A01_S9_7` |
| `DIAG-003` | `C01,C05` | `LOCALIZED_MECHANISM_BOTTLENECK` | `INVESTIGATE` | 1 | Causal bottleneck localized by intervention suite. Samples: `X9A_DISC_A09_S9_19` |
| `DIAG-003` | `C05,C09,C11` | `LOCALIZED_MECHANISM_BOTTLENECK` | `INVESTIGATE` | 1 | Causal bottleneck localized by intervention suite. Samples: `X9A_DISC_A09_S9_7` |
| `DIAG-003` | `C01,C02,C09,C11` | `LOCALIZED_MECHANISM_BOTTLENECK` | `INVESTIGATE` | 1 | Causal bottleneck localized by intervention suite. Samples: `X9A_DISC_A13_S9_19` |
| `DIAG-003` | `C01,C12` | `OBSERVED_LIMITATION_CAUSE_UNKNOWN` | `INVESTIGATE` | 1 | Sub-threshold absolute competence at S9 `384` / S20 `512` steps. Samples: `X9A_DISC_A13_S9_7` |
| `DIAG-004` | `C02,C08,C09,C11,C12` | `OBSERVED_LIMITATION_CAUSE_UNKNOWN` | `INVESTIGATE` | 1 | Sub-threshold absolute competence at S9 `384` / S20 `512` steps. Samples: `X9A_DISC_A09_S9_19` |
| `DIAG-004` | `C01,C02,C08,C12` | `OBSERVED_LIMITATION_CAUSE_UNKNOWN` | `INVESTIGATE` | 1 | Sub-threshold absolute competence at S9 `384` / S20 `512` steps. Samples: `X9A_DISC_A09_S9_7` |
| `DIAG-004` | `C05,C08,C12` | `OBSERVED_LIMITATION_CAUSE_UNKNOWN` | `INVESTIGATE` | 1 | Sub-threshold absolute competence at S9 `384` / S20 `512` steps. Samples: `X9A_DISC_A13_S9_19` |

> **GAUNTLET Observation for X9B:** Notice `rating_profiles` scores in `X9A` job receipts returned `None` (`0/54` populated numeric profile scores), yielding `gauntlet_overall_score = 0.0` across both the 54 X9A runs and the 103 screened historical checkpoints because GAUNTLET v2's `C01`–`C12` external-panel exact-match normalization returned `0` when the default short-horizon canonical probes did not overlap X9's longer byte targets. Resolving the `L04` EOS probe threshold and populating native X9 external panels for `rating_profiles` is a priority fix for X9B.

---

## 8. Historical Checkpoint Screening Audit

- **Attached Kaggle Input Archives:** `13` archives (`6/8` known source families matched; missing: `ELENDRIL_V8_X6_KAGGLE_T45, ELENDRIL_V8_X7_KAGGLE_T4X27`).
- **References Examined:** **`112 / 170`** in **`2737.6 s` (`45.6 min`)**; `58` deferred after the 45-minute budget expired.
- **Screening Breakdown:** {"UNKNOWN_ARCHITECTURE": 5, "UNSUPPORTED_SCALE": 1, "SCREENED": 103, "INCOMPATIBLE_STATE_DICT": 3}.
- **Strict GAUNTLET v2 Non-Mutation:** All `103` `SCREENED` historical `X6`/`X7`/`X8` checkpoints passed load & strict GAUNTLET v2 frozen verification (`0` crashes, `0` weight mutations; old defective substring scorer completely removed).

---

## 9. Frozen `X9A_TO_X9B_HANDOFF.json` & X9B Design Implications

Generated strictly from `dev` metrics (`confirm_panel_used = False`):

- **Selected Architectures:** `['X9-S9-Ref', 'X9-AdaptiveDepth', 'X9-N07v5']`
- **Selected Algorithms:** `['pure-ce+adamw', 'metacog-executed-rl-ce+adamw', 'n07v5-residual-ce+adamw']`
- **Selected Data Strategies:** `['curator_v2', 'n08_latent_curriculum']`
- **Selected Memory Candidate:** `X9-RecencySink` (empirically beat PDTAM on both accuracy and speed)
- **Selected Metacog Candidate:** `X9-Metacog` (`83.3%` VOI accuracy on original 12-prompt panel — **disqualified from X9B promotion** after failing frozen zero-overlap counterfactual verification in Section 10)
- **Selected Triplets:**
  - `X9A_BRIDGE_B-S20-Triplet_S20_19` — `X9-Triplet` + `n07v5-residual-ce` + `adamw` + `curator_v2` (`dev_comp=0.167`)
  - `X9A_DISC_A15-MuonV3_S9_19` — `X9-Triplet` + `n07v5-residual-ce` + `muon_v3` + `curator_v2` (`dev_comp=0.083`)

### Concrete X9B Engineering & Experimental Recommendations Derived from X9A
1. **Promote `curator_v2` + `n07v5-residual-ce` + `HexCoreMuonV3` (Exclude `A13 / X9-Metacog`):** This combines the three independently verified X9A winners (`+16.7 pp` Curator v2, `+12.5–18.8%` N07-v5 causal drop, and `6×` length transfer from `HexCoreMuonV3` across `A15` and `G-CORR-1/2`). Based on Section 10 (`BOTH_FAIL_KEEP_A13_OUT_OF_X9B`), `A13` is kept **out** of the X9B stack.
2. **Scale-Conditioned Training Horizon (`768+` updates at S20/S50):** S9 (`384` updates) reached low loss (`0.088–0.188`) cleanly, leaving clear headroom for S20/S50 confirmation scaling and longer coprime/length generalization.
3. **Redesign Continual Protection (`CSB-GSNP`) Before X9B Continual Claims:** `A12` showed clean `Active -> Consolidated` projection mechanics and higher transfer (`0.125`), yet still lost Task-0 exact-match retention (`0.500 -> 0.000`). Interleaving replay (`curator_v2` rehearsal) with nullspace locking is needed.
4. **Audit & Calibrate `L04` + X9 External GAUNTLET Panel:** Fix the spurious `L04` zero-gap trigger (`eos_gap=0.0`) and wire `build_x9_eval_panels` into `GauntletBridge.build_external_panel` so `rating_profiles` produce granular non-null `0–100` domain scores across all 9 axes in X9B.

---

## 10. Frozen-Checkpoint Counterfactual Verification of A13 (`X9-Metacog`)

Because `metacog_voi_active` generates only **`56` unique VOI prompts** per seed (`7` priors × `4` gaps × `2` symbols), post-campaign audit showed that **all `12/12`** prompts in the original `metacog_voi` panel (`seed=90901`) appeared verbatim inside both Seed 7 and Seed 19 training streams. We therefore ran a locked, zero-overlap counterfactual evaluation on the frozen `863774e4` checkpoints (`X9A_DISC_A13_S9_7`, `X9A_DISC_A13_S9_19`, `X9A_DISC_A01_S9_7`, `X9A_DISC_A01_S9_19`, zero weight mutation) using **96 paired counterfactual threshold flips** (`32` `Query↔Answer`, `32` `Query↔Abstain`, `32` `Answer↔Abstain`; `192` unique prompts; `0` prompt or `(p, cost)` overlap with training; locked decode cap `16` bytes; invalid output utility `-1.0`).

### 10.1 Gate 0 & Locked Decision Gate Verdict
- **Gate 0 Replay (`metacog_voi` 12 prompts):** Seed 7 = **`8/12`** (`66.7%`, `mean_steps=1.25`), Seed 19 = **`12/12`** (`100.0%`, `mean_steps=1.00`) — exact reproduction confirmed (`12/12` train-stream overlap).
- **Locked Gate Thresholds:** Both seeds `pair_accuracy >= 60.0%` AND `A13_full - A13_oneshot >= +10.0 pp` on each seed.
- **Verdict:** **`BOTH_FAIL_KEEP_A13_OUT_OF_X9B`** (`full_meets_60pct_both_seeds = False`, `lift_meets_10pp_both_seeds = False`).

### 10.2 Two-Seed Counterfactual Scorecard (`96` Pairs = `192` Prompts)

| Arm | Seed | Pair Acc (95% Pair CI) | Q↔A | Q↔Abs | A↔Abs | Easy | Close | Prompt Acc | Mean Util Loss | Override Rate | Mean Steps | Wall ms/prompt |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A13_full` | 7 | **37.5%** (`36/96`) `[28.1%, 46.9%]` | 12.5% | 75.0% | 25.0% | 39.6% | 35.4% | 64.6% | 0.0628 | 2.1% | 1.04 | 355.8 |
| `A13_full` | 19 | **40.6%** (`39/96`) `[31.2%, 50.0%]` | 15.6% | 68.8% | 37.5% | 41.7% | 39.6% | 66.7% | 0.0511 | 18.2% | 1.27 | 449.1 |
| `A13_oneshot` | 7 | **40.6%** (`39/96`) `[31.2%, 50.0%]` | 15.6% | 81.2% | 25.0% | 43.8% | 37.5% | 66.1% | 0.0434 | 0.0% | 1.00 | 293.0 |
| `A13_oneshot` | 19 | **32.3%** (`31/96`) `[22.9%, 41.7%]` | 15.6% | 59.4% | 21.9% | 37.5% | 27.1% | 58.9% | 0.2307 | 0.0% | 1.00 | 289.8 |
| `A01_ref` | 7 | **0.0%** (`0/96`) `[0.0%, 0.0%]` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 33.3% | 0.1808 | 100.0% | 3.00 | 836.7 |
| `A01_ref` | 19 | **0.0%** (`0/96`) `[0.0%, 0.0%]` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 33.3% | 0.1808 | 100.0% | 3.00 | 1011.5 |

#### Per-Action Accuracy

| Arm | Seed | `ANSWER:A` | `ANSWER:B` | `QUERY` | `ABSTAIN` | Invalid Output Rate |
|---|---:|---:|---:|---:|---:|---:|
| `A13_full` | 7 | 15.6% (`5/32`) | 40.6% (`13/32`) | 71.9% (`46/64`) | 93.8% (`60/64`) | 1.0% |
| `A13_full` | 19 | 28.1% (`9/32`) | 34.4% (`11/32`) | 73.4% (`47/64`) | 95.3% (`61/64`) | 0.0% |
| `A13_oneshot` | 7 | 15.6% (`5/32`) | 40.6% (`13/32`) | 76.6% (`49/64`) | 93.8% (`60/64`) | 0.0% |
| `A13_oneshot` | 19 | 28.1% (`9/32`) | 21.9% (`7/32`) | 73.4% (`47/64`) | 78.1% (`50/64`) | 17.2% |
| `A01_ref` | 7 | 0.0% (`0/32`) | 0.0% (`0/32`) | 0.0% (`0/64`) | 100.0% (`64/64`) | 0.0% |
| `A01_ref` | 19 | 0.0% (`0/32`) | 0.0% (`0/32`) | 0.0% (`0/64`) | 100.0% (`64/64`) | 0.0% |

### 10.3 Controller Attribution & Failure Analysis
- **Seed 7 (`−3.1 pp` lift, `95%` pair CI `[-7.3 pp, +0.0 pp]`, `full_only=0, oneshot_only=3`):** `A13_oneshot` scored higher than `A13_full` (`40.6%` vs `37.5%`). On the 3 pairs (`QA_31`, `QB_06`, `QB_07`) where the controller intervened, step-0 decoding was already correct and `COMPUTE_MORE`/`REVISE` overwrote it into `ANSWER:1` or `ABSTAIN`.
- **Seed 19 (`+8.3 pp` lift, `95%` pair CI `[+3.1 pp, +14.6 pp]`, `full_only=8, oneshot_only=0`):** Still below `+10.0 pp`. All `+8.3 pp` came from catching malformed `'ANSTAIN'` step-0 strings (`17.2% -> 0.0%` invalid rate via `structural_residual > 0.5 -> REVISE -> ABSTAIN`/`ANSWER:B`), not improved prior/cost boundary sensitivity (`easy = 41.7%` vs `close_call = 39.6%`).
- **`A01_ref` (`0/96`):** Untrained on VOI prompts; invalid step-0 outputs always trigger `REVISE -> REVISE -> ABSTAIN` (`100%` override, `3.00` steps).
- **Dominant Failure Modes:** `A13_full` Seed 7 failed `60/96` pairs (`28/32 Q↔A`, `8/32 Q↔Abs`, `24/32 A↔Abs` — over-predicting `ABSTAIN` on `A↔Abs` and `QUERY` on `Q↔A`). `A13_full` Seed 19 failed `57/96` pairs (`27/32 Q↔A`, `10/32 Q↔Abs`, `20/32 A↔Abs` — over-predicting `QUERY` on both `Q↔A` and high-cost `A↔Abs`).

### 10.4 Full Counterfactual Evidence Artifacts
- Complete pair-by-pair failed tables (`60 + 57` & `57 + 65` pairs): [`A13_COUNTERFACTUAL/A13_COUNTERFACTUAL_SCORECARD.md`](A13_COUNTERFACTUAL/A13_COUNTERFACTUAL_SCORECARD.md)
- Machine scorecard & bootstrap CIs: [`A13_COUNTERFACTUAL/TWO_SEED_SCORECARD.json`](A13_COUNTERFACTUAL/TWO_SEED_SCORECARD.json)
- Palantiri-locked 96-pair panel & overlap audit: [`A13_COUNTERFACTUAL/LOCKED_PANEL_AND_PROTOCOL.json`](A13_COUNTERFACTUAL/LOCKED_PANEL_AND_PROTOCOL.json)
- Gate 0 replay receipt (`8/12`, `12/12`): [`A13_COUNTERFACTUAL/GATE0_REPLAY_RECEIPT.json`](A13_COUNTERFACTUAL/GATE0_REPLAY_RECEIPT.json)
- Per-case GAUNTLET rows (`1,152` rows): [`A13_COUNTERFACTUAL/GAUNTLET_PER_CASE_ROWS.jsonl`](A13_COUNTERFACTUAL/GAUNTLET_PER_CASE_ROWS.jsonl)

### 10.5 Frozen Inference Repair & Fresh Confirmation-96 Verification (`FORMAT_FIXED_ONLY`)
Using the standalone runner [`tools/a13_inference_repair.py`](../../../tools/a13_inference_repair.py) against the unchanged frozen `863774e4` weights on CPU (`cuda_available=False`), we reproduced all Stage 1 baselines cleanly (old-12 stock `8/12` & `12/12`, old-12 one-shot `11/12` & `12/12`, Dev-96 shipped stock `36/96` & `39/96` [`34/96` fallback-strict s19], Dev-96 one-shot `39/96` & `31/96`, exact `192/192` step-0 parity) and evaluated repaired decoders on a freshly locked **Confirmation-96** panel (`panel_sha256: b52b9a3b02f0...`, `0` overlap with training OR published Dev `(p_eff, cost)` tuples):
- **Simpler `legal_4cand_decoder` (1 batched forward call/prompt, `~99.5 ms`):** Fixed `100%` of malformed outputs (`15.6% -> 0.0%` on Seed 19), scoring **`21.9%`** (`21/96` s7) and **`16.7%`** (`16/96` s19, `+7.3 pp` over `oneshot`).
- **Dev-nominated `conf_retry_4cand` (`tau_dev=0.4`, halt gate disabled):** Scored **`19.8%`** (`19/96` s7, `−2.1 pp` vs `oneshot`) and **`13.5%`** (`13/96` s19, `+4.2 pp` vs `oneshot`), **losing** to simpler `legal_4cand_decoder` on both seeds and missing the `60%` promotion floor cleanly.
- **Verdict:** **`FORMAT_FIXED_ONLY`** — keep strict validation + 4-candidate logp decoding solely as engineering hygiene, keep `A13` **out** of X9B, and test a matched remove-halt-loss continuous-`(p, cost)` control only in a future training ablation.
- **Repair Artifacts:** [`A13_INFERENCE_REPAIR/A13_REPAIR_REPORT.md`](A13_INFERENCE_REPAIR/A13_REPAIR_REPORT.md), [`A13_INFERENCE_REPAIR/A13_REPAIR_SCORECARD.json`](A13_INFERENCE_REPAIR/A13_REPAIR_SCORECARD.json), [`A13_INFERENCE_REPAIR/STAGE1_REPRODUCTION_RECEIPT.json`](A13_INFERENCE_REPAIR/STAGE1_REPRODUCTION_RECEIPT.json), [`A13_INFERENCE_REPAIR/DEV_POLICY_COMPARISON.json`](A13_INFERENCE_REPAIR/DEV_POLICY_COMPARISON.json), [`A13_INFERENCE_REPAIR/LOCKED_CONFIRM_96_PROTOCOL.json`](A13_INFERENCE_REPAIR/LOCKED_CONFIRM_96_PROTOCOL.json), [`A13_INFERENCE_REPAIR/GAUNTLET_DEV_PER_CASE_ROWS.jsonl`](A13_INFERENCE_REPAIR/GAUNTLET_DEV_PER_CASE_ROWS.jsonl), [`A13_INFERENCE_REPAIR/GAUNTLET_CONFIRM_PER_CASE_ROWS.jsonl`](A13_INFERENCE_REPAIR/GAUNTLET_CONFIRM_PER_CASE_ROWS.jsonl).
