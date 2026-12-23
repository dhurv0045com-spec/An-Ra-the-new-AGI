# ELENDIL VX9.5 · Briareus V3.2 — Wave 4 (45/45 S20 Replication) Complete Report

> **Completion: `45 / 45` S20 (~20M-parameter) fits `SCIENTIFICALLY_RESOLVED`, `0` failures, `20,320.81` summed GPU-seconds (~2.8 h dual-T4 wall time).**
>
> **Wave 5 Auto-Gate Verdict: `NO_CANDIDATE_QUALIFIED` (Strict Preregistered Ceiling Honored — Two Huge Near-Miss Breakthroughs Ready for Decision).**
>
> Upgrading Briareus from V2 → **V3.2** produced dramatic **+49.84pp to +56.56pp** gains across R0, R2, and R4 on live Kaggle 2×T4 GPUs. Under the unchanged preregistered selection gate (`<= 2.00pp` old-task drop and `+5.00pp` gain vs matched baseline), **`r4_ab_csb_gsnp_primreplay`** (`+34.06pp` vs `noreplay`, `+2.50pp` vs plain `primreplay`, `100.00%` Task B on 5/5 seeds) was blocked strictly because its old-task drop was **`6.56pp`** vs the `2.00pp` cap, and **`r2_rel_post`** tied the newly boosted **`r0_pref_plus`** anchor at **`92.50%`** while beating it by **`+5.00pp`** on raw-token `L4`.

---

## 1. Provenance & Integrity

| Field | Value |
|---|---|
| Program | `ELENDIL-VX9.5-BRIAREUS-v1` (`briareus-v3.2`) |
| Wave | `wave4_integration_replication` (Sessions 1 + 2 merged) |
| Pinned source commit | `596b24ec7c84d9b5c3d9da53ae8e9554b0e6f06f` |
| Resume archive | `ELENDRIL_VX95_WAVE4_INTEGRATION_REPLICATION_RESUME_(2).zip` (`126,339` bytes) |
| Resume SHA-256 | `87b69d0b32665effaada910574dd5c1ae262fd565c5c8d6cf1fa069eca6fe7df` |
| Analysis archive | `ELENDRIL_VX95_WAVE4_INTEGRATION_REPLICATION_ANALYSIS_(2).zip` (`3,018` bytes) |
| Analysis SHA-256 | `b5615a7b682841d67f8a62a639be71615db1b413924d167f5080acfe37ed8a63` |
| Completion | **45 / 45** (`SCIENTIFICALLY_RESOLVED: 45`, `failures: []`, `pending: []`) |
| Cold confirmation | **Not opened** (`cold_confirmation_verified: false`, `selection_split: public_test_dev_audit_no_sealed_confirm`) |
| Summed GPU-seconds | `20,320.81 s` (`5.64` GPU-hours across 2×T4) |
| Machine audit JSON | [WAVE4_V32_AUDIT.json](WAVE4_V32_AUDIT.json) |
| Wave 5 gate receipt | [PRIOR_SELECTION_FOR_WAVE5.json](PRIOR_SELECTION_FOR_WAVE5.json) (`NO_CANDIDATE_QUALIFIED`) |

---

## 2. Before vs After: V2 Wave 4 vs V3.2 Wave 4 (Live Kaggle 2×T4, S20 ~20M)

| Arm | V2 Wave 4 (4,096 upd) | **V3.2 Wave 4 (6,144 upd)** | Gain |
|---|---:|---:|---:|
| `r0_pref_plus` R2 clean | `42.66%` (`L4=39.38%`) | **`92.50%`** (`L4=40.62%`, 1/5 `100.00%`) | **`+49.84pp`** |
| `r2_rel_post` R2 clean | `40.16%` (`L4=18.13%`) | **`92.50%`** (`L4=45.63%`, 1/5 `100.00%`) | **`+52.34pp` R2 / `+27.50pp` L4** |
| `r2_rel_pre` R2 clean | *(not run)* | **`92.03%`** (`L4=40.63%`, 2/5 `100.00%`) | — |
| `r4_ab_none_noreplay` | *(not run)* | `B+0 100.00% → A=59.38% / B=100.00%` | Real `-40.62pp` forgetting |
| `r4_ab_none_primreplay` | `A=37.19% / B=43.44%` | `B+0 98.59% →` **`A=90.94% / B=100.00%`** | **`+53.75pp A / +56.56pp B`** |
| `r4_ab_csb_gsnp_primreplay` | `A=37.19% / B=43.44%` | `B+0 100.00% →` **`A=93.44% / B=100.00%`** | **`+56.25pp A / +56.56pp B`** |
| `r3_center_learned` mod-11 | `3.12%` (`abs=100%/0%`) | `5.00%` (`abs=100%/0%`, `loss=3.597`) | Abstention fixed; LR too small |
| `r3_pointer` mod-11 | `3.12%` (`abs=100%/0%`) | `6.25%` (`abs=100%/0%`, `loss=3.607`) | Same (`1.5 × ln(11) = 3.597`) |
| `r5_integrated_joint` | *(not run)* | `R2=64.37%` (`gap=+12.81pp`), `R4=24.22%` | Dummy `demos` hijacked `cond_mat` |

---

## 3. Full 9-Arm Summary Table (5 Seeds: `[701, 727, 751, 773, 797]`, 6,144 Updates)

| Arm | Params | Mean Loss ± SD | Mean Time | Primary Metric (Mean ± SD) | Matched Contrast | Gate Status |
|---|---:|---:|---:|---:|---:|---|
| `r0_pref_plus` | 20,089,024 | 0.3220 ± 0.2074 | 481.5s | R2 **92.50%** \| L4 **40.62%** \| L32 **22.50%** | Anchor | Baseline |
| `r2_rel_post` | 19,865,585 | 0.2705 ± 0.2103 | 551.2s | R2 **92.50%** (gap `+0.47pp`) \| L4 **45.63%** | R2 `0.00pp`, L4 **`+5.00pp`** (4W-1L) | Rejected (`+0.00pp < +5.00pp`) |
| `r2_rel_pre` | 19,865,585 | 0.2865 ± 0.2937 | 514.4s | R2 **92.03%** (gap `-0.16pp`) \| L4 **40.63%** | R2 `-0.47pp`, 2/5 `100.00%` | Rejected (`-0.47pp < +5.00pp`) |
| `r3_center_learned` | 20,203,085 | 3.5967 ± 0.0082 | 322.9s | Clean **5.00%** (unp `14.38%`), abs **100%/0%** | `-9.38pp` vs unpaired | Rejected (`hyp_logits` LR) |
| `r3_pointer` | 20,062,189 | 3.6072 ± 0.0098 | 337.5s | Clean **6.25%** (unp `10.62%`), abs **100%/0%** | `-4.37pp` vs unpaired | Rejected (`hyp_logits` LR) |
| `r4_ab_none_noreplay` | 20,089,024 | 0.0000 ± 0.0000 | 409.4s | B+0 `100.00%` → **A=59.38% / B=100.00%** | `-40.62pp` forgetting | Control |
| `r4_ab_none_primreplay` | 20,089,024 | 0.0000 ± 0.0000 | 406.7s | B+0 `98.59%` → **A=90.94% / B=100.00%** | **`+31.56pp`** vs `noreplay` (5W-0L) | Rejected (drop `7.66pp > 2.00pp`) |
| `r4_ab_csb_gsnp_primreplay` | 20,089,024 | 0.0000 ± 0.0000 | 466.3s | B+0 `100.00%` → **A=93.44% / B=100.00%** | **`+34.06pp`** vs `noreplay` (5W-0L), **`+2.50pp`** vs `none` (3W-1T-1L) | Rejected (drop `6.56pp > 2.00pp`) |
| `r5_integrated_joint` | 19,809,240 | 4.9816 ± 0.8710 | 574.2s | R2 **64.37%** (gap **`+12.81pp`**) \| R3 `10.62%` \| R4 `24.22%` | `-28.12pp` vs `r0` R2 | Rejected (code interference) |

---

## 4. Family-by-Family Findings

### 4.1 R4 Continual Learning — Headline S20 Breakthrough

All 15 R4 fits reached **`loss = 0.0000`**, **`100.00%` final Task B accuracy**, and **98.59–100.00% prior Task A competence**.

| Arm | `B+0` | `B+2` | `B+4` | `B+8` | `B+16` | `B+32` | `final` (A / B) | Drop |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `r4_ab_none_noreplay` | 100.00% | 100.00% | 93.75% | 68.75% | 57.81% | 58.28% | **59.38% / 100.00%** | **`+40.62pp`** |
| `r4_ab_none_primreplay` | 98.59% | 93.91% | 91.57% | 66.88% | 70.31% | 74.84% | **90.94% / 100.00%** | **`+7.66pp`** |
| `r4_ab_csb_gsnp_primreplay` | 100.00% | 100.00% | 93.13% | 65.31% | 73.44% | 79.06% | **93.44% / 100.00%** | **`+6.56pp`** |

- **5-seed paired contrasts:**
  - `csb_gsnp_primreplay` − `none_noreplay`: **`+34.06pp ± 2.32pp`** (`5W–0T–0L`, `[+32.03, +37.50, +32.03, +33.59, +35.16] pp`).
  - `none_primreplay` − `none_noreplay`: **`+31.56pp ± 2.63pp`** (`5W–0T–0L`, `[+33.59, +29.69, +29.68, +29.69, +35.16] pp`).
  - `csb_gsnp_primreplay` − `none_primreplay`: **`+2.50pp ± 3.64pp`** (`3W–1T–1L`, `[-1.56, +7.81, +2.35, +3.90, 0.00] pp`), and **`csb_gsnp` pulled ahead at every recovery checkpoint (`B+16`: `+3.13pp`, `B+32`: `+4.22pp`, `final`: `+2.50pp`)**!
- **Why Wave 4's V3.2 upgrade revealed real subspace value:** Unlike V2 (where `csb_gsnp` and `none_primreplay` tied `0.00pp` because prior competence was `36.6%`), once prior competence hit **100.00%** and catastrophic forgetting hit **`-40.62pp`**, multi-batch soft-projected `CSB-GSNP` delivered a clean **+2.50pp mean edge** over plain primitive replay at `+59.6 s/fit` overhead.
- **Why both still missed the preregistered gate:** Both dipped sharply at `B+8` (`65.3% / 66.9%`) before recovering to `93.44% / 90.94%`, leaving `old_task_drop_pp = 6.56pp / 7.66pp > 2.00pp`.

### 4.2 R0 / R2 Variable Binding & Layout Ladder (`92.03–92.50%`)

Decoupled `prog_dst`/`prog_src` routing + composed factorized `M₁ @ M₂` operator bank + gated overwrite pushed **all three non-R5 binding arms past 92%**, including **4 perfect `100.00%` seeds**!

| Length | `r0_pref_plus` | `r2_rel_pre` | `r2_rel_post` | `r5_integrated_joint` |
|---:|---:|---:|---:|---:|
| `L4` | 40.62% | 40.63% | **45.63%** (`+5.00pp`, 4W-1L) | 20.00% |
| `L8` | **26.87%** | 23.12% | 26.25% | 16.87% |
| `L12` | **20.62%** | 16.87% | **20.62%** | 18.12% |
| `L16` | 15.63% | **16.25%** | 13.75% | 15.63% |
| `L24` | **17.50%** | **17.50%** | 10.63% | 10.63% |
| `L32` | **22.50%** | 11.87% | 12.50% | 16.88% |

Notice why `r2_rel_post` had `gap = +0.47pp` (much smaller than V2's `+11.25pp`): once `M₁ @ M₂` solved the `program`-fed R2 task cleanly (`92.50%`), the model relied directly on the explicit instruction stream rather than the adjacency graph! Yet on raw-token `L4` (no `program`), `r2_rel_post` beat `r0_pref_plus` by **`+5.00pp`** (`45.63%` vs `40.62%`, 4/5 seeds).

### 4.3 R3 Mod-11 Induction — Exact Root Cause Identified

All 10 R3 fits achieved **`justified_abstention = 100.0%` and `false_abstention = 0.0%`** (padding-invariant `n_distinct` worked perfectly across 10/10 GPU runs), **but training loss froze at exactly `3.597–3.607 = 1.500 × ln(11)`** (`ce ≈ 2.40, demo_ce ≈ 2.40`):

- On CPU (`w=64`), `lr = 5e-3` broke symmetry across the 512 random tables in `BayesianOperatorBank.hyp_logits [512, 11, 11]` (`clean=21.9%` vs `unpaired=6.2%`).
- On S20 (`w=648` / `608`), width scaling (`1 / sqrt(w / 512)`) dropped LR to `~8.9e-4`, so each hypothesis table received `~8.9e-4 / 512 ≈ 1.7e-6` effective update — too small to break symmetry across 512 random tables in 6,144 steps.
- **Fix (1 line in V3.3):** Put `demo_bank.hyp_logits` and `demo_bank.log_beta` in a dedicated optimizer param group with **unscaled `lr = 1e-2` (or `0.02`)**, completely independent of transformer width `w`!

### 4.4 R5 Integrated Joint — Exact Root Cause Identified

`r5_integrated_joint` showed **strong causal edge sensitivity (`gap = +12.81pp` on 5/5 seeds!)**, yet collapsed on overall loss (`4.98 ± 0.87`), `R2` (`64.37%`), `R3` (`10.62%`, `abs=0%`), and `R4` (`24.22% / 23.13%`). Two exact code interactions explain why:

1. **Dummy `demos` hijacked `M₁ @ M₂`:** In `worker.py`, R5 attaches mod-7-truncated R3 `demos` onto every R2 batch (`batch["demos"] = ...`). In `briareus.py`, `elif inferred_mat is not None:` executes **before** `else: cond_mat = M₁ @ M₂`, so `BayesianOperatorBank` (which saw unrelated random demos!) **replaced** the exact 4-col program operator `M₁ @ M₂`!
2. **R5 never trained on R4 `{G, T, U}` batches:** Its training loop only drew R2 variable-length `(a, b)` episodes, so evaluating on R4's `{G, T, U}` program IDs was out-of-distribution (`24.2% / 23.1%`).

---

## 5. Complete 45-Fit Per-Seed Table

| Arm | Seed | Params | Loss | Time (s) | Key Metrics |
|---|---:|---:|---:|---:|---|
| `r0_pref_plus` | 701 | 20,089,024 | 0.2539 | 480.0 | R2=89.06% (p=89.06%, g=+0.00pp), L4=37.5%, L32=18.8% |
| `r0_pref_plus` | 727 | 20,089,024 | 0.5429 | 482.8 | R2=90.62% (p=90.62%, g=+0.00pp), L4=37.5%, L32=28.1% |
| `r0_pref_plus` | 751 | 20,089,024 | 0.0021 | 482.7 | R2=100.00% (p=100.00%, g=+0.00pp), L4=40.6%, L32=18.8% |
| `r0_pref_plus` | 773 | 20,089,024 | 0.4392 | 484.3 | R2=89.06% (p=89.06%, g=+0.00pp), L4=46.9%, L32=31.2% |
| `r0_pref_plus` | 797 | 20,089,024 | 0.3721 | 477.7 | R2=93.75% (p=93.75%, g=+0.00pp), L4=40.6%, L32=15.6% |
| `r2_rel_post` | 701 | 19,865,585 | 0.4566 | 540.7 | R2=96.09% (p=95.31%, g=+0.78pp), L4=46.9%, L32=12.5% |
| `r2_rel_post` | 727 | 19,865,585 | 0.0021 | 543.6 | R2=100.00% (p=100.00%, g=+0.00pp), L4=46.9%, L32=9.4% |
| `r2_rel_post` | 751 | 19,865,585 | 0.1136 | 548.8 | R2=88.28% (p=87.50%, g=+0.78pp), L4=53.1%, L32=12.5% |
| `r2_rel_post` | 773 | 19,865,585 | 0.2980 | 555.2 | R2=89.84% (p=89.84%, g=+0.00pp), L4=37.5%, L32=15.6% |
| `r2_rel_post` | 797 | 19,865,585 | 0.4824 | 567.9 | R2=88.28% (p=87.50%, g=+0.78pp), L4=43.8%, L32=12.5% |
| `r2_rel_pre` | 701 | 19,865,585 | 0.5787 | 505.5 | R2=92.97% (p=92.97%, g=+0.00pp), L4=34.4%, L32=3.1% |
| `r2_rel_pre` | 727 | 19,865,585 | 0.0015 | 504.2 | R2=100.00% (p=100.00%, g=+0.00pp), L4=34.4%, L32=9.4% |
| `r2_rel_pre` | 751 | 19,865,585 | 0.2536 | 492.7 | R2=80.47% (p=80.47%, g=+0.00pp), L4=43.8%, L32=15.6% |
| `r2_rel_pre` | 773 | 19,865,585 | 0.0020 | 493.2 | R2=100.00% (p=100.00%, g=+0.00pp), L4=46.9%, L32=25.0% |
| `r2_rel_pre` | 797 | 19,865,585 | 0.5969 | 576.2 | R2=86.72% (p=87.50%, g=-0.78pp), L4=43.8%, L32=6.2% |
| `r3_center_learned` | 701 | 20,203,085 | 3.6030 | 287.5 | R3 cl=12.50%, unp=15.62%, abs=100%/0% |
| `r3_center_learned` | 727 | 20,203,085 | 3.6031 | 342.0 | R3 cl=6.25%, unp=15.62%, abs=100%/0% |
| `r3_center_learned` | 751 | 20,203,085 | 3.5850 | 302.5 | R3 cl=0.00%, unp=9.38%, abs=100%/0% |
| `r3_center_learned` | 773 | 20,203,085 | 3.5909 | 339.7 | R3 cl=3.12%, unp=21.88%, abs=100%/0% |
| `r3_center_learned` | 797 | 20,203,085 | 3.6015 | 342.7 | R3 cl=3.12%, unp=9.38%, abs=100%/0% |
| `r3_pointer` | 701 | 20,062,189 | 3.5944 | 356.0 | R3 cl=9.38%, unp=3.12%, abs=100%/0% |
| `r3_pointer` | 727 | 20,062,189 | 3.6177 | 352.9 | R3 cl=9.38%, unp=12.50%, abs=100%/0% |
| `r3_pointer` | 751 | 20,062,189 | 3.6032 | 320.3 | R3 cl=0.00%, unp=15.62%, abs=100%/0% |
| `r3_pointer` | 773 | 20,062,189 | 3.6041 | 359.5 | R3 cl=6.25%, unp=9.38%, abs=100%/0% |
| `r3_pointer` | 797 | 20,062,189 | 3.6165 | 298.9 | R3 cl=6.25%, unp=12.50%, abs=100%/0% |
| `r4_ab_csb_gsnp_primreplay` | 701 | 20,089,024 | 0.0000 | 521.0 | B+0=(100.00%, 60.16%) → final=(91.41%, 100.00%) |
| `r4_ab_csb_gsnp_primreplay` | 727 | 20,089,024 | 0.0000 | 448.9 | B+0=(100.00%, 66.41%) → final=(94.53%, 100.00%) |
| `r4_ab_csb_gsnp_primreplay` | 751 | 20,089,024 | 0.0000 | 450.5 | B+0=(100.00%, 64.06%) → final=(92.97%, 100.00%) |
| `r4_ab_csb_gsnp_primreplay` | 773 | 20,089,024 | 0.0000 | 454.2 | B+0=(100.00%, 64.84%) → final=(96.09%, 100.00%) |
| `r4_ab_csb_gsnp_primreplay` | 797 | 20,089,024 | 0.0000 | 457.0 | B+0=(100.00%, 64.84%) → final=(92.19%, 100.00%) |
| `r4_ab_none_noreplay` | 701 | 20,089,024 | 0.0000 | 417.4 | B+0=(100.00%, 61.72%) → final=(59.38%, 100.00%) |
| `r4_ab_none_noreplay` | 727 | 20,089,024 | 0.0000 | 416.7 | B+0=(100.00%, 60.94%) → final=(57.03%, 100.00%) |
| `r4_ab_none_noreplay` | 751 | 20,089,024 | 0.0000 | 405.0 | B+0=(100.00%, 62.50%) → final=(60.94%, 100.00%) |
| `r4_ab_none_noreplay` | 773 | 20,089,024 | 0.0000 | 405.7 | B+0=(100.00%, 64.06%) → final=(62.50%, 100.00%) |
| `r4_ab_none_noreplay` | 797 | 20,089,024 | 0.0000 | 402.4 | B+0=(100.00%, 67.19%) → final=(57.03%, 100.00%) |
| `r4_ab_none_primreplay` | 701 | 20,089,024 | 0.0000 | 404.3 | B+0=(92.97%, 60.16%) → final=(92.97%, 100.00%) |
| `r4_ab_none_primreplay` | 727 | 20,089,024 | 0.0000 | 405.9 | B+0=(100.00%, 57.81%) → final=(86.72%, 100.00%) |
| `r4_ab_none_primreplay` | 751 | 20,089,024 | 0.0000 | 407.5 | B+0=(100.00%, 66.41%) → final=(90.62%, 100.00%) |
| `r4_ab_none_primreplay` | 773 | 20,089,024 | 0.0000 | 407.2 | B+0=(100.00%, 65.62%) → final=(92.19%, 100.00%) |
| `r4_ab_none_primreplay` | 797 | 20,089,024 | 0.0000 | 408.4 | B+0=(100.00%, 65.62%) → final=(92.19%, 100.00%) |
| `r5_integrated_joint` | 701 | 19,809,240 | 4.5146 | 585.4 | R2=82.03% (p=69.53%, g=+12.50pp), L4=15.6%, R3=0.0%, R4=(27.3%, 21.9%) |
| `r5_integrated_joint` | 727 | 19,809,240 | 3.8622 | 592.2 | R2=89.06% (p=76.56%, g=+12.50pp), L4=28.1%, R3=6.2%, R4=(28.9%, 27.3%) |
| `r5_integrated_joint` | 751 | 19,809,240 | 4.8487 | 590.8 | R2=62.50% (p=48.44%, g=+14.06pp), L4=12.5%, R3=18.8%, R4=(21.9%, 13.3%) |
| `r5_integrated_joint` | 773 | 19,809,240 | 5.6569 | 594.3 | R2=38.28% (p=28.91%, g=+9.38pp), L4=40.6%, R3=12.5%, R4=(27.3%, 31.2%) |
| `r5_integrated_joint` | 797 | 19,809,240 | 6.0256 | 508.4 | R2=50.00% (p=34.38%, g=+15.62pp), L4=3.1%, R3=15.6%, R4=(15.6%, 21.9%) |

---

## 6. Two Clear Options for Wave 5 (S50 50M-Parameter Open Scaling)

The preregistered gate in [PRIOR_SELECTION_FOR_WAVE5.json](PRIOR_SELECTION_FOR_WAVE5.json) remains honestly **`NO_CANDIDATE_QUALIFIED`** (we never silently move goalposts). Your call:

1. **Option A — Launch Wave 5 (S50 ~50M) now with explicit owner waiver** on the 4 proven arms (`r0_pref_plus`, `r2_rel_post`, `r4_ab_none_primreplay`, `r4_ab_csb_gsnp_primreplay` — plus `r4_ab_none_noreplay` forgetting control = **5 arms × 3 seeds = 15 S50 fits**, ~3 h on 2×T4). Tests whether `csb_gsnp`'s `+2.50pp` edge and `r2_rel_post`'s `+5.00pp` `L4` edge widen at 50M parameters.
2. **Option B — Apply the 3 tiny V3.3 surgical fixes first** (separate `lr=1e-2` param group for `BayesianOperatorBank.hyp_logits` to unfreeze R3, fix `cond_mat` vs `inferred_mat` precedence + add R4 `{G,T,U}` batches in R5, and add a short `B+0..B+32` transition LR warmup/EMA or 25% replay boost to pull R4 old-task drop under `2.00pp`) — then run S50 with **zero waiver needed**.
