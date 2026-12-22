# ELENDIL VX9.5 · Briareus — Waves 1–3 Owner Run Report (Updated: 195 / 198 Fits)

- **Source commits:** Wave 1–2 `bf2d16f8`, Wave 3 Session 2 `3fd2d73c` (ENOSPC fix: `_RESUME.zip` shrank from ~7.7 GB to **`239,994 B`**, SHA-256 `4df73c719e2427c6ecba87fc5870dce8ea70b44a8422e6e481a21eef7953b725`)
- **Machine-readable audit:** [`WAVES123_AUDIT.json`](WAVES123_AUDIT.json) · **Wave 4 gate receipt:** [`PRIOR_SELECTION_FOR_WAVE4.json`](PRIOR_SELECTION_FOR_WAVE4.json)
- **Status:** **195 / 198** fits completed (`SCIENTIFICALLY_RESOLVED`), **0 crashes**, **0 failures**.
  - Wave 1 (Audit & Anchors, S9): **57 / 57** (100%)
  - Wave 2 (Briareus Core R1–R3, S9): **74 / 75** (98.7%; 1 pending: `r3_raw_pair_supplied-751`)
  - Wave 3 (Memory R4 & Briareus-DG, S20): **64 / 66** (97.0%; 2 pending: `r4_ba_none_primreplay-{617,643}`)

---

## Executive Verdicts (Updated After Full Wave 3)

1. **Waiting for Wave 3 Session 2 CHANGED the Wave 4 selection!** Plain **`r4_ab_none_primreplay`** (**zero** CSB-GSNP, **zero** SVD overhead) hit **`loss=1.252`, `A=42.4%`, `B=44.3%` (`drop=+0.52pp`)**, **matching** both `r4_ab_csb_gsnp_primreplay` (`loss=1.264`, `drop=+0.26pp`) and `r4_ab_dsr_n09_primreplay` (`loss=1.266`, `drop=+0.52pp`) and beating `r4_ab_none_wholereplay` (`41.4% / 44.0%`, `loss=1.654`). **Primitive replay did virtually all the work in `A→B`.**
2. **Reverse order `B→A` gave negative forgetting with subspace projectors:** `r4_ba_csb_gsnp_primreplay` (`drop=-0.26pp`, `OLD=44.3% / NEW=42.4%`) and `r4_ba_dsr_n09_primreplay` (`drop=-1.04pp`, `OLD=44.3% / NEW=42.4%`) both ended **above** their boundary accuracy — keeping `r4_ab_none_primreplay` and `r4_ab_csb_gsnp_primreplay` head-to-head in Wave 4 (5 seeds each at S20) tests whether CSB-GSNP adds anything beyond replay alone.
3. **Open Invention `Briareus-DG` (`dg_gated`) is refuted on S20:** `OLD=40.9% / NEW=43.5%` (`drop=+2.08pp`), losing to `dg_dense_ctrl` (`41.7% / 43.5%`, `drop=+1.04pp`) and `dg_fixed_mix` (`41.1% / 43.5%`). Excluded from Wave 4.
4. **Missing `byte_plain_low` cell won Wave 1's Byte 2×2 factorial:** L4=`41.7%`, L32=`19.8%`, R2=`37.8%`; `byte_combo_base` had lowest loss (`1.051`) yet worst R2 (`30.2%`).
5. **`HexCoreMuonV3` tied `AdamW` (`44.8%`) at 2.6×–2.8× higher cost** (`50–52s` vs `18–21s`).
6. **`r2_rel_post` broke the `44.8%` identity-copy floor** (`47.9%` clean, **`+15.6pp` edge-perm gap**, loss `1.410`). On novel mod-11, `r3_center_learned` (`16.7%`, `100%` abstention) and `r3_pointer` (`15.6%`, `100%` abstention) passed `selection.py` 3/3 seeds (with `r3_center_unpaired` `14.6%` flagged as a binding caveat; `r3_n07` `5.2%` lost to sham `6.2%`).

---

## Wave 3 · Memory R4 & Briareus-DG (S20, 64 / 66 complete)

| Recipe | Order | n | Loss | OLD / NEW (avg) | Drop (B+0→end) | Swap op / shr | R3 m11 clean / ab |
|---|---|---:|---:|---|---:|---|---|
| `dg_conf_only` | A->B | 3 | 1.530 | 0.401 / 0.432 (0.417) | +3.13pp | 0.401 / 0.422 | 0.104 / 0.00 |
| `dg_dense_ctrl` | A->B | 3 | 1.542 | 0.417 / 0.435 (0.426) | +1.04pp | 0.419 / 0.422 | 0.021 / 0.28 |
| `dg_fixed_mix` | A->B | 3 | 1.529 | 0.411 / 0.435 (0.423) | +1.83pp | 0.411 / 0.427 | 0.000 / 1.00 |
| `dg_gated` | A->B | 3 | 1.530 | 0.409 / 0.435 (0.422) | +2.08pp | 0.409 / 0.422 | 0.031 / 0.67 |
| `dg_shuffled` | A->B | 3 | 1.533 | 0.401 / 0.432 (0.417) | +2.87pp | 0.401 / 0.419 | 0.052 / 0.66 |
| `r4_ab_csb_gsnp_noreplay` | A->B | 3 | 1.539 | 0.409 / 0.435 (0.422) | +1.83pp | 0.409 / 0.424 | - |
| `r4_ab_csb_gsnp_primreplay` | A->B | 3 | 1.264 | 0.424 / 0.443 (0.434) | +0.26pp | 0.424 / 0.424 | - |
| `r4_ab_csb_gsnp_scope_op_bank` | A->B | 3 | 1.528 | 0.414 / 0.432 (0.423) | +1.30pp | 0.417 / 0.422 | - |
| `r4_ab_csb_gsnp_scope_router` | A->B | 3 | 1.533 | 0.414 / 0.432 (0.423) | +1.57pp | 0.417 / 0.422 | - |
| `r4_ab_csb_gsnp_scope_shared_proj` | A->B | 3 | 1.538 | 0.409 / 0.443 (0.426) | +2.09pp | 0.409 / 0.432 | - |
| `r4_ab_dsr_n09_noreplay` | A->B | 3 | 1.546 | 0.409 / 0.438 (0.423) | +1.57pp | 0.409 / 0.419 | - |
| `r4_ab_dsr_n09_primreplay` | A->B | 3 | 1.266 | 0.424 / 0.443 (0.434) | +0.52pp | 0.424 / 0.424 | - |
| `r4_ab_none_mixedreplay` | A->B | 3 | 1.667 | 0.424 / 0.443 (0.434) | +0.52pp | 0.424 / 0.424 | - |
| `r4_ab_none_noreplay` | A->B | 3 | 1.531 | 0.409 / 0.432 (0.420) | +2.09pp | 0.409 / 0.422 | - |
| `r4_ab_none_primreplay` | A->B | 3 | 1.252 | 0.424 / 0.443 (0.434) | +0.52pp | 0.424 / 0.424 | - |
| `r4_ab_none_wholereplay` | A->B | 3 | 1.654 | 0.414 / 0.440 (0.427) | +1.31pp | 0.414 / 0.422 | - |
| `r4_ba_csb_gsnp_noreplay` | B->A | 3 | 1.717 | 0.424 / 0.427 (0.426) | +1.82pp | 0.427 / 0.411 | - |
| `r4_ba_csb_gsnp_primreplay` | B->A | 3 | 1.332 | 0.443 / 0.424 (0.434) | -0.26pp | 0.424 / 0.422 | - |
| `r4_ba_dsr_n09_noreplay` | B->A | 3 | 1.707 | 0.430 / 0.406 (0.418) | +1.04pp | 0.406 / 0.417 | - |
| `r4_ba_dsr_n09_primreplay` | B->A | 3 | 1.327 | 0.443 / 0.424 (0.434) | -1.04pp | 0.424 / 0.424 | - |
| `r4_ba_none_noreplay` | B->A | 3 | 1.714 | 0.424 / 0.430 (0.427) | +1.56pp | 0.430 / 0.419 | - |
| `r4_ba_none_primreplay` | B->A | 1 | 1.369 | 0.406 / 0.453 (0.430) | +0.79pp | 0.453 / 0.453 | - |

## Wave 1 · Audit & Anchors (S9, 57 / 57 complete)

| Recipe | n | Params | Loss | Time | R2 clean / perm (gap) | Ladder L4 / L16 / L32 | R3 m11 |
|---|---:|---:|---:|---:|---|---|---|
| `byte_balance_low` | 3 | 8,925,644 | 1.705 | 255s | 0.378 / 0.378 (+0.000) | 0.406 / 0.229 / 0.115 | - |
| `byte_combo_base` | 3 | 8,925,644 | 1.051 | 254s | 0.302 / 0.302 (+0.000) | 0.344 / 0.125 / 0.177 | - |
| `byte_combo_low` | 3 | 8,925,644 | 1.312 | 255s | 0.367 / 0.367 (+0.000) | 0.365 / 0.208 / 0.125 | - |
| `byte_digits_low` | 3 | 8,925,644 | 1.225 | 254s | 0.315 / 0.315 (+0.000) | 0.385 / 0.198 / 0.094 | - |
| `byte_plain_low` | 3 | 8,925,644 | 1.444 | 256s | 0.378 / 0.378 (+0.000) | 0.417 / 0.177 / 0.198 | - |
| `donor_pool_curated_adamw` | 3 | 8,925,644 | 1.746 | 22s | 0.440 / 0.440 (+0.000) | 0.354 / 0.177 / 0.135 | - |
| `donor_pool_curated_muon_v3` | 3 | 8,925,644 | 1.754 | 50s | 0.448 / 0.448 (+0.000) | 0.354 / 0.188 / 0.135 | - |
| `donor_pool_fresh_adamw` | 3 | 8,925,644 | 1.683 | 18s | 0.448 / 0.448 (+0.000) | 0.354 / 0.188 / 0.115 | - |
| `donor_pool_permuted_adamw` | 3 | 8,925,644 | 1.700 | 21s | 0.432 / 0.432 (+0.000) | 0.344 / 0.198 / 0.146 | - |
| `donor_pool_permuted_muon_v3` | 3 | 8,925,644 | 1.649 | 52s | 0.448 / 0.448 (+0.000) | 0.354 / 0.188 / 0.135 | - |
| `r0_adapter_dense` | 3 | 9,102,572 | 1.987 | 180s | 0.448 / 0.448 (+0.000) | 0.354 / 0.177 / 0.135 | - |
| `r0_adapter_noop` | 3 | 8,925,644 | 1.960 | 172s | 0.448 / 0.448 (+0.000) | 0.354 / 0.188 / 0.135 | - |
| `r0_byte_value` | 3 | 8,925,644 | 1.817 | 171s | 0.448 / 0.448 (+0.000) | 0.354 / 0.219 / 0.167 | - |
| `r0_h_ref_plus` | 3 | 8,925,644 | 1.823 | 171s | 0.445 / 0.445 (+0.000) | 0.333 / 0.188 / 0.135 | - |
| `r0_plain_core` | 3 | 8,925,644 | 2.001 | 170s | 0.438 / 0.438 (+0.000) | 0.354 / 0.188 / 0.135 | - |
| `r0_pref_plus` | 3 | 8,925,644 | 1.920 | 169s | 0.448 / 0.448 (+0.000) | 0.354 / 0.188 / 0.104 | - |
| `r0_r_ref` | 3 | 9,105,309 | 1.825 | 172s | 0.451 / 0.302 (+0.148) | 0.250 / 0.208 / 0.146 | - |
| `r0_v94_shared` | 3 | 8,925,644 | 1.942 | 167s | 0.448 / 0.448 (+0.000) | 0.354 / 0.188 / 0.146 | - |
| `r0_x9_triplet` | 3 | 8,925,644 | 1.951 | 157s | 0.448 / 0.448 (+0.000) | 0.354 / 0.177 / 0.167 | - |

## Wave 2 · Briareus Core R1–R3 (S9, 74 / 75 complete)

| Recipe | n | Params | Loss | Time | R2 clean / perm (gap) | Ladder L4 / L16 / L32 | R3 clean / ren / scr / ab |
|---|---:|---:|---:|---:|---|---|---|
| `r1_shared` | 3 | 8,925,644 | 1.878 | 148s | 0.448 / 0.448 (+0.000) | 0.354 / 0.188 / 0.167 | - |
| `r1_supplied_anchor` | 3 | 8,925,644 | 1.645 | 102s | 0.448 / 0.448 (+0.000) | 0.354 / 0.188 / 0.135 | - |
| `r1_terminal_ctrl` | 3 | 8,925,644 | 1.855 | 19s | 0.448 / 0.448 (+0.000) | 0.354 / 0.188 / 0.135 | - |
| `r2_rel_dense` | 3 | 9,041,925 | 1.951 | 151s | 0.445 / 0.445 (+0.000) | 0.354 / 0.188 / 0.115 | - |
| `r2_rel_nomsg` | 3 | 9,105,309 | 1.912 | 146s | 0.448 / 0.448 (+0.000) | 0.354 / 0.198 / 0.125 | - |
| `r2_rel_permuted` | 3 | 9,105,309 | 1.877 | 151s | 0.448 / 0.448 (+0.000) | 0.354 / 0.188 / 0.146 | - |
| `r2_rel_post` | 3 | 9,105,309 | 1.410 | 180s | 0.479 / 0.323 (+0.156) | 0.136 / 0.167 / 0.094 | - |
| `r2_rel_pre` | 3 | 9,105,309 | 1.578 | 164s | 0.417 / 0.260 (+0.156) | 0.188 / 0.115 / 0.094 | - |
| `r3_center_learned` | 3 | 9,018,126 | 2.419 | 71s | - | - | 0.167 / 0.073 / 0.083 / ab=1.00 |
| `r3_center_renamed` | 3 | 9,018,126 | 2.414 | 75s | - | - | 0.115 / 0.052 / 0.115 / ab=1.00 |
| `r3_center_reversed` | 3 | 9,018,126 | 2.425 | 73s | - | - | 0.115 / 0.073 / 0.083 / ab=1.00 |
| `r3_center_shuffled` | 3 | 9,018,126 | 2.435 | 72s | - | - | 0.115 / 0.083 / 0.104 / ab=1.00 |
| `r3_center_supplied` | 3 | 9,018,126 | 2.417 | 71s | - | - | 0.167 / 0.031 / 0.115 / ab=1.00 |
| `r3_center_unpaired` | 3 | 9,018,126 | 2.419 | 71s | - | - | 0.146 / 0.062 / 0.115 / ab=1.00 |
| `r3_diff_learned` | 3 | 9,018,126 | 2.891 | 70s | - | - | 0.135 / 0.062 / 0.073 / ab=0.00 |
| `r3_diff_supplied` | 3 | 9,018,126 | 2.901 | 70s | - | - | 0.115 / 0.042 / 0.052 / ab=0.00 |
| `r3_direct_learned` | 3 | 9,085,504 | 2.895 | 70s | - | - | 0.062 / 0.042 / 0.062 / ab=0.00 |
| `r3_direct_supplied` | 3 | 9,085,504 | 2.898 | 71s | - | - | 0.073 / 0.052 / 0.073 / ab=0.00 |
| `r3_hexcore_learned` | 3 | 9,018,127 | 2.412 | 70s | - | - | 0.115 / 0.083 / 0.052 / ab=1.00 |
| `r3_hexcore_supplied` | 3 | 9,018,127 | 2.421 | 70s | - | - | 0.083 / 0.104 / 0.062 / ab=1.00 |
| `r3_n07` | 3 | 9,018,863 | 2.412 | 76s | - | - | 0.052 / 0.062 / 0.062 / ab=1.00 |
| `r3_n07_sham` | 3 | 9,018,863 | 2.410 | 78s | - | - | 0.062 / 0.042 / 0.083 / ab=1.00 |
| `r3_pointer` | 3 | 9,018,126 | 2.415 | 69s | - | - | 0.156 / 0.094 / 0.115 / ab=1.00 |
| `r3_raw_pair_learned` | 3 | 9,018,126 | 2.899 | 66s | - | - | 0.104 / 0.052 / 0.062 / ab=0.00 |
| `r3_raw_pair_supplied` | 2 | 9,018,126 | 2.856 | 61s | - | - | 0.125 / 0.047 / 0.094 / ab=0.00 |

---

## How to Launch Wave 4 Now (6 Arms × 5 Seeds = 30 S20 Fits)

1. Upload the updated [`PRIOR_SELECTION_FOR_WAVE4.json`](PRIOR_SELECTION_FOR_WAVE4.json) as a Kaggle Dataset.
2. Use the fresh Wave 4 notebook pinned to **`3fd2d73c`** (`ELENDRIL_VX95_WAVE4_INTEGRATION_AND_REPLICATION_KAGGLE_T4X2.ipynb`, ENOSPC-safe).
3. Set:
   ```python
   PRIOR_SELECTION_JSON = '/kaggle/input/<your-dataset-name>/PRIOR_SELECTION_FOR_WAVE4.json'
   ```
4. Hit **Run All**. Wave 4 runs 5-seed S20 replication for: `r3_center_learned`, `r3_pointer`, `r2_rel_post`, `r4_ab_csb_gsnp_primreplay`, `r4_ab_none_primreplay` (simpler Wave 3 winner), plus auto-added baseline `r0_pref_plus`.
