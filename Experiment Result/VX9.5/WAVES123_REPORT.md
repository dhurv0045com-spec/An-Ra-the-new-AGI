# ELENDIL VX9.5 · Briareus — Waves 1–3 Owner Run Report

- **Source commit:** `bf2d16f8d993202b2491d47aabcdf7ab5c18a8c0` (Kaggle 2×T4, FP16 AMP)
- **Evidence archive:** `VX95_WAVES123_METRICS.zip` (`903,794` bytes, SHA-256 `caa465c64495b940660771a05842f6a2f385809b71aa13aa69cfa15c73e182ee`)
- **Machine-readable audit:** [`WAVES123_AUDIT.json`](WAVES123_AUDIT.json) · **Wave 4 gate receipt:** [`PRIOR_SELECTION_FOR_WAVE4.json`](PRIOR_SELECTION_FOR_WAVE4.json)
- **Status:** **163 / 198** fits completed (`SCIENTIFICALLY_RESOLVED`), **0 crashes**, **0 failures**.
  - Wave 1 (Audit & Anchors, S9): **57 / 57** (100%)
  - Wave 2 (Briareus Core R1–R3, S9): **74 / 75** (98.7%; 1 pending: `r3_raw_pair_supplied-751`)
  - Wave 3 (Memory R4 & Briareus-DG, S20): **32 / 66** (48.5%; all 15 DG + 17 R4 done; 34 R4 pending Session 2)

---

## Executive Verdicts (Blunt Summary)

1. **Missing `byte_plain_low` cell beat the combo/digit-weighted cells!** Adding the missing cell to the V9.5 Byte 2×2 factorial immediately paid off: `byte_plain_low` hit **L4=41.7% / L32=19.8% / R2=37.8%** (tied best R2, best L4, best L32 among all 5 byte arms), while `byte_combo_base` had the lowest loss (`1.051`) yet **worst** R2 (`30.2%`).
2. **HexCoreMuonV3 bought zero accuracy gain over AdamW at 2.6×–2.8× higher cost.** On matched donor pools, `donor_pool_fresh_adamw` (`44.8%`, `18s`) tied `donor_pool_curated_muon_v3` (`44.8%`, `50s`) and `donor_pool_permuted_muon_v3` (`44.8%`, `52s`).
3. **True relational routing broke through the `44.8%` identity-copy ceiling — and post-update messages beat pre-route!** Every non-relational S9 model (`R0`, `R1`, `r2_rel_nomsg`, `r2_rel_permuted`, `r2_rel_dense`) collapsed onto the exact mathematical identity-copy floor `P = (3/4)^4 + (1-(3/4)^4)/7 = 41.4%–44.8%` with `0.000` edge-permutation gap. Only the 3 real directed-message models (`r0_r_ref`, `r2_rel_pre`, `r2_rel_post`) showed causal edge sensitivity (**`+14.8pp` to `+15.6pp` drop when edges are permuted**), and **`r2_rel_post` won** (`47.9%` clean, lowest R2 loss `1.410`).
4. **R3 novel non-affine mod-11: centered bank & pointer passed `selection.py`, BUT `r3_center_unpaired` exposed a shortcut warning!** `r3_center_learned` (`16.7%`, `+10.4pp`, 3/3 seeds), `r3_center_supplied` (`16.7%`), and `r3_pointer` (`15.6%`, `+9.4pp`, 3/3 seeds, fastest `69s`) all cleared the `+5pp` gate over `r3_direct_learned` (`6.2%`) with **100% justified abstention** on ambiguous mod-11 demos. **Honest warning:** `r3_center_unpaired` still hit `14.6%` and `r3_center_shuffled` hit `11.5%`, meaning part of the gain came from the centered bank's bias/calibration rather than full demo-to-query binding. `r3_n07` (`5.2%`) lost to `r3_n07_sham` (`6.2%`) and is **rejected**.
5. **Open Invention `Briareus-DG` (`dg_gated`) is HONESTLY REFUTED on S20.** At `20.1M` params, `dg_gated` (`Task A = 40.9%`, `B = 43.5%`, `R3m11 = 3.1%`) failed to beat `dg_dense_ctrl` (`41.7%` A), `dg_fixed_mix` (`41.1%` A), or `dg_conf_only` (`10.4%` R3m11). Excluded from Wave 4.
6. **`r4_ab_csb_gsnp_primreplay` won Wave 3 cleanly** (`loss=1.264` vs `1.539` no-replay, `Task A=42.4%`, `Task B=44.3%`, **`-0.3pp` forgetting** from `B+0=42.7%`). Temporary diagnostic `swap_shared` raised Task A by up to **`+2.3pp`** (`40.9% -> 43.2%` on `scope_shared_proj`), directly replicating V9.4's shared-projection drift mechanism at S20!

---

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

## Wave 3 · Memory R4 & Briareus-DG (S20, 32 / 66 complete)

| Recipe | n | Params | Loss | Time | Task A / B (B+0 → B+32 A) | Swaps op / shared | R3 m11 clean / ab |
|---|---:|---:|---:|---:|---|---|---|
| `dg_conf_only` | 3 | 20,143,438 | 1.530 | 200s | 0.401 / 0.432 (0.432 → 0.417) | 0.401 / 0.422 | 0.104 / 0.00 |
| `dg_dense_ctrl` | 3 | 20,023,456 | 1.542 | 196s | 0.417 / 0.435 (0.427 → 0.422) | 0.419 / 0.422 | 0.021 / 0.28 |
| `dg_fixed_mix` | 3 | 20,143,438 | 1.529 | 184s | 0.411 / 0.435 (0.430 → 0.419) | 0.411 / 0.427 | 0.000 / 1.00 |
| `dg_gated` | 3 | 20,143,438 | 1.530 | 196s | 0.409 / 0.435 (0.430 → 0.419) | 0.409 / 0.422 | 0.031 / 0.67 |
| `dg_shuffled` | 3 | 20,143,438 | 1.533 | 195s | 0.401 / 0.432 (0.430 → 0.424) | 0.401 / 0.419 | 0.052 / 0.66 |
| `r4_ab_csb_gsnp_noreplay` | 3 | 20,138,508 | 1.539 | 202s | 0.409 / 0.435 (0.427 → 0.417) | 0.409 / 0.424 | - |
| `r4_ab_csb_gsnp_primreplay` | 3 | 20,138,508 | 1.264 | 204s | 0.424 / 0.443 (0.427 → 0.422) | 0.424 / 0.424 | - |
| `r4_ab_csb_gsnp_scope_op_bank` | 3 | 20,138,508 | 1.528 | 183s | 0.414 / 0.432 (0.427 → 0.417) | 0.417 / 0.422 | - |
| `r4_ab_csb_gsnp_scope_router` | 3 | 20,138,508 | 1.533 | 184s | 0.414 / 0.432 (0.430 → 0.422) | 0.417 / 0.422 | - |
| `r4_ab_csb_gsnp_scope_shared_proj` | 3 | 20,138,508 | 1.538 | 193s | 0.409 / 0.443 (0.430 → 0.422) | 0.409 / 0.432 | - |
| `r4_ab_dsr_n09_noreplay` | 2 | 20,138,508 | 1.528 | 199s | 0.426 / 0.410 (0.430 → 0.434) | 0.426 / 0.426 | - |

---

## How to Launch Wave 4 Now

1. Upload [`PRIOR_SELECTION_FOR_WAVE4.json`](PRIOR_SELECTION_FOR_WAVE4.json) as a Kaggle Dataset (or copy it to `/kaggle/working/PRIOR_SELECTION.json`).
2. In `ELENDRIL_VX95_WAVE4_INTEGRATION_AND_REPLICATION_KAGGLE_T4X2.ipynb`, set:
   ```python
   PRIOR_SELECTION_JSON = '/kaggle/input/<your-dataset>/PRIOR_SELECTION_FOR_WAVE4.json'
   ```
3. Hit **Run All**. Wave 4 dynamically hydrates **5 finalists × 5 seeds = 25 S20 fits**:
   - `r3_center_learned`, `r3_pointer`, `r2_rel_post`, `r4_ab_csb_gsnp_primreplay`, plus auto-added matched baseline `r0_pref_plus`.
4. *(Optional)* Attach Wave 3's previous Kaggle output as input to the same Wave 3 notebook and hit **Run All** to finish the remaining 34 S20 R4 fits (`B→A` order + `whole`/`mixed` replay controls) — auto-resume skips the 32 completed jobs.
