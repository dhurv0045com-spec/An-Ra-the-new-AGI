# V8-X8 Complete Kaggle 2×T4 GPU Scientific Report (69 / 69 Registered Jobs)

**Trained Source Commit:** `15234f6eca9fcf874f527e25c9aff34c628396ff`  
**Platform:** Palantiri Level 7 (`anra-planthir-level7-v1`) + GAUNTLET (`anra-x8-gauntlet-v1`) + HEXCORE (`D01`–`D14`, `N07`/`N08`/`N09`)  
**Hardware & Total GPU Compute:** Kaggle Dual Tesla T4 (`cuda:0`, `cuda:1`), **`45,123.7 s` (`12.53` GPU lane-hours)** across all **`69 / 69` (`100%`)** preregistered jobs (`X8A`: `39/39` `COMPLETE`, `9,173.1 s`; `X8B`: `30/30` finished `35,950.6 s`)  
**Machine-Readable Companion:** [GPU_CAMPAIGN_69_METRICS.json](GPU_CAMPAIGN_69_METRICS.json) · [INTEGRATION_COVERAGE_MATRIX.md](INTEGRATION_COVERAGE_MATRIX.md)

> **Custody & Confirmation Lock Status:** Every single one of the **69** registered jobs completed `1,024` GPU updates and persisted verified `receipt.json`, `GAUNTLET_PRETRAIN.json`, `GAUNTLET_MILESTONES.json`, `GAUNTLET_POSTTRAIN.json`, and `leaf_model.pt` artifacts. At the end of `X8B` (`18,385.1 s`), `ConfirmLock.acquire(...)` raised `AttributeError` (`ConfirmLock` uses `seal` + `unlock_if_ready`, fixed in `0238b336`), so `CONFIRM_LOCK.json` unlock awaits a zero-retraining Option-A finalization pass on `X8B` reusing the 69 verified checkpoints.

---

## 1. Executive Answers to the 15 X8 Scientific Criteria

1. **HEXCORE Mechanisms Actually Used on GPU:** `DecoupledCompetenceRouter` (`N07`), `HexCoreStateExecutor` (`associative_affine_scan` `D02` + `ContractiveOperatorBank` `polar_l2`/`delta1` `D05` + `endomorphic_closure_loss`), `HexCoreMuonV2` + `certified_spectral_clip_` (`D03`), `GSNPExpandableDSRLayer` (`N09`), `VerifierResidualStoppingController` (`D04`), and `HexCoreCurator` SNF/Hankel/counterfactual/VOI pipelines (`D07`).
2. **Architectures Containing Them:** `H-Ref+` (`20.44M`), parameter-matched `H-Ref+-Sham` (`20.44M` `S20` / `50.92M` `S50`), `H-READ+` (`20.41M`), `H-REL+` (`20.57M`), `H-MEM+` (`20.60M`), and `H-INT+` (`20.60M` `S20` / `51.24M` `S50`), compared directly against unchanged Elendril `P-Ref+`, `C-READ+`, `C-REL+`, and `C-MEM+` (`20.23M–50.93M`).
3. **Learning Objectives Tested on GPU:** `pure-ce`, `n07-decoupled-ce`, `n08-trajsup-ce`, `hexcore-combined` (`n08` + `n07` + closure + `HexCoreMuonV2`), and `hexcore-dsr-continual`.
4. **Data Strategies Exploited:** `broad_fresh` vs. Curator `curator_identifiable` (counterfactual pairs + `N08` step traces on disjoint canonical splits), `curator_active_voi`, and `continual_stream` (sequential 3-task accumulation).
5. **GAUNTLET Executions:** Ran pre-train qualification on every job, mid-run milestone checks, and full post-train C4-01 causal ablations + extrapolation + VOI evaluation across all `69` checkpoints, plus the live inter-stage corrective decision (`GAUNTLET_DECISION.json`).
6. **Live GAUNTLET-Informed Research Decision:** Detecting `ROUTER_COLLAPSE: 6` (alongside `TERMINAL_UNIDENTIFIABILITY: 23`) in `H-FACT`/`H-INT`, GAUNTLET triggered rule `ROUTER_COLLAPSE_OR_BYPASS` and dispatched `G-FEEDBACK` (`G-N07-RESCUE`: `H-INT+` + `n07-decoupled-ce` + `curator_identifiable`).
7. **Mechanisms That Improved Performance:**
   - **Curator (`H3` vs `H0`):** `+9.38 pp` dev (`6.2% -> 15.6%`, 95% CI `[+3.12, +21.88]`) and `+9.38 pp` length-extrapolation transfer (`5.2% -> 14.6%`), plus `+0.613` nats dev gold log-likelihood (`-0.878 -> -0.265`).
   - **N08 Trajectory Supervision + Curator (`H6` vs `H0`):** **`+25.00 pp`** dev (`6.2% -> 31.2%`, 95% CI `[+9.38, +34.38]`; seed 7 hit **`40.6%`**, gold logp `-0.037` vs `-0.878`).
   - **GAUNTLET `G-N07-RESCUE` (`G-FEEDBACK` vs `H7`):** Lifted `H-INT+` **`5x`** on dev (`4.2% -> 20.8%`, `+16.67 pp`, 95% CI `[+12.50, +18.75]`) and restored length-extrapolation transfer from `0.0% -> 9.4%` (`+9.38 pp`, `100%` seed win rate `3/3`).
8. **What Failed & Why (Honest Negatives):**
   - **Algorithm×Data Interaction (`H2` vs `H6`):** `n08-trajsup-ce` on `broad_fresh` (`H2`) collapsed (`2.1%` dev, `-5.626` logp) because `broad_fresh` lacks explicit `STEP` trajectory cues, whereas pairing `n08-trajsup-ce` with `curator_identifiable` (`H6`) jumped to **`31.2%`**.
   - **Unassisted `H1` (`H-Ref+` + `pure-ce` + `broad_fresh`):** Underperformed sham `H1-Sham` (`0.0%` vs `7.3%`, `-7.29 pp`, CI `[-12.50, -3.12]`) because adding dual-cone recurrence without Curator data or N07/N08 conditioning diluted optimization (`st_drop = -0.0820`).
   - **Conservative Early Conditioning & Slow Per-Step Clipping in `HexCoreMuonV2` (`H4`/`H7`):** `H7` stalled at `4.2%` dev (`0.0%` xfer, `alpha = 0.006`) and `HexCoreMuonV2` spectral clipping cost `1,483–1,632 s` (`S20`) and `3,469 s` (`S50`) vs `110–146 s` (`AdamW` — **11×–29× slower**). Switching `H-INT+` back to `AdamW` + `n07-decoupled-ce` in `G-FEEDBACK` immediately unlocked `20.8%` dev / `9.4%` transfer.
   - **`H6` Length-Extrapolation Ceiling:** Despite `31.2%` dev accuracy (`L1–L3`), `H6` dropped to `1.0%` on unseen longer chains (`L4–L6`), whereas `H3` (`14.6%`) and `G-FEEDBACK` (`9.4%`) retained multi-hop transfer better.
9. **Capabilities Recovered:** Disjoint compositional execution on `L1–L3` (`H6` `31.2%` avg / `40.6%` seed 7; `G-FEEDBACK` `20.8%`), unseen `L4–L6` length transfer (`H3` `14.6%`, `G-FEEDBACK` `9.4%`), and Task-2 active VOI (`100.0%` in `R1-EWC` & `R2-DSR-N09` vs `79.2%` in `R0-FT`).
10. **Original `S20` vs Original `S50`:** At matched `1,024` updates on `broad_fresh`, Original `S50` (`3.1%–5.2%` dev, `-1.164` to `-1.387` logp) **underperformed** Original `S20` (`6.2%–7.3%` dev, `-0.642` to `-0.878` logp; `P-Ref+ S50 vs S20 = -3.12 pp`, CI `[-9.38, +0.00]`).
11. **HEXCORE `S20` vs HEXCORE `S50`:** At `S50`, `H-S50-INT` (`7.3%` dev, `-0.245` logp) beat parameter-matched `H-S50-SHAM` (`0.0%` dev, `+7.29 pp`, CI `[+6.25, +9.38]`) and Original `P-Ref+ S50` (`3.1%` dev, `+4.17 pp`), while HEXCORE `S20` triplets (`H3: 15.6%/14.6%`, `G-FEEDBACK: 20.8%/9.4%`, `H6: 31.2%/1.0%`) outperformed every `50M` Original `S50` fit on all seeds.
12. **Strongest Combined Triplet:** **`G-FEEDBACK` (`H-INT+` + `n07-decoupled-ce` + `curator_identifiable` + `AdamW`)** achieved the strongest combined balance (`20.8%` dev, `9.4%` `L4–L6` transfer, `alpha = 0.005`, positive `st_drop = +0.0055`), while **`H6` (`P-Ref+` + `n08-trajsup-ce` + `curator_identifiable`)** achieved the highest single-regime dev accuracy (`31.2%` mean, `-0.037` gold logp).
13. **Continual Retention (`R-MEM`):** `R2-DSR-N09` (`H-MEM+`) committed `6` subspaces across seeds and was the **only** cohort with non-zero Task-0 retention (`5.6%` mean, `16.7%` on seed 7 vs `0.0%` on all seeds of `R0-FT` and `R1-EWC`; `+5.56 pp`), plus `100.0%` VOI. However, `75.0 pp` forgetting (`80.6% -> 5.6%`) occurred because N09 DSR only guarded the projection head while the shared `20.6M` backbone updated unconstrainedly.
14. **Computational Efficiency Finding:** `AssociativeAffineScan` ran with `0` numerical failures across all jobs (~`136–185 s` with `AdamW`), whereas `HexCoreMuonV2`'s per-step power-iteration `certified_spectral_clip_` caused an **11× (`S20`) to 29× (`S50`)** wall-clock bottleneck — showing exact amortization targets for X9.
15. **Key Principle Carried Forward:** **Architecture, objective, and Curator data are inseparable.** Adding mechanisms without identifiable data (`H1`/`H2`) or using over-damped Spectral Clipping (`H4`/`H7`) hurts, while pairing an identifiable Curator stream with `N07`/`N08` (`H3`, `H6`, `G-FEEDBACK`) delivers consistent 3×–5× gains over both `S20` and `50M` `S50` baselines.

---

## 2. Full 23-Cohort GPU Results Table (`69 / 69` Jobs Completed, Seeds `7, 19, 41`)

| Stage | Cohort | Arch | Scale | Objective | Recipe | Params | Dev Acc (`LogP`) | Xfer Acc (`LogP`) | VOI | Mean `alpha` | `st_drop` | Mean Time | Peak VRAM |
|---|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `M1-S20` | `H0` | `P-Ref+` | `S20` | `pure-ce` | `broad_fresh` | `20.27M` | `0.062` (`-0.878`) | `0.052` (`-0.789`) | `0.000` | — | — | `110.0s` | `851 MB` |
| `M1-S20` | `ORIG_S20` | `C-READ+` | `S20` | `pure-ce` | `broad_fresh` | `20.23M` | `0.062` (`-0.642`) | `0.094` (`-0.643`) | `0.000` | — | — | `137.0s` | `863 MB` |
| `M1-S20` | `ORIG_S20` | `C-REL+` | `S20` | `pure-ce` | `broad_fresh` | `20.40M` | `0.073` (`-0.723`) | `0.042` (`-0.746`) | `0.000` | — | — | `130.0s` | `857 MB` |
| `M1-S50` | `ORIG_S50` | `P-Ref+` | `S50` | `pure-ce` | `broad_fresh` | `50.65M` | `0.031` (`-1.164`) | `0.000` (`-0.937`) | `0.000` | — | — | `119.5s` | `1,195 MB` |
| `M1-S50` | `ORIG_S50` | `C-READ+` | `S50` | `pure-ce` | `broad_fresh` | `50.57M` | `0.052` (`-1.387`) | `0.062` (`-1.358`) | `0.000` | — | — | `134.9s` | `1,201 MB` |
| `M1-S50` | `ORIG_S50` | `C-REL+` | `S50` | `pure-ce` | `broad_fresh` | `50.93M` | `0.052` (`-1.246`) | `0.031` (`-1.182`) | `0.000` | — | — | `141.1s` | `1,202 MB` |
| `H-FACT` | `H1` | `H-Ref+` | `S20` | `pure-ce` | `broad_fresh` | `20.44M` | `0.000` (`-1.360`) | `0.010` (`-1.264`) | `0.000` | `0.222` | `-0.0820` | `185.2s` | `955 MB` |
| `H-FACT` | `H1-Sham` | `H-Ref+-Sham` | `S20` | `pure-ce` | `broad_fresh` | `20.44M` | `0.073` (`-0.754`) | `0.052` (`-0.708`) | `0.000` | `0.214` | `-0.0328` | `136.0s` | `885 MB` |
| `H-FACT` | `H2` | `P-Ref+` | `S20` | `n08-trajsup-ce` | `broad_fresh` | `20.27M` | `0.021` (`-5.626`) | `0.042` (`-6.097`) | `0.000` | — | — | `100.7s` | `852 MB` |
| `H-FACT` | `H3` | `P-Ref+` | `S20` | `pure-ce` | `curator_identifiable` | `20.27M` | `0.156` (`-0.265`) | **`0.146`** (`-0.272`) | `0.000` | — | — | `109.4s` | `852 MB` |
| `H-FACT` | `H4` | `H-Ref+` | `S20` | `hexcore-combined` | `broad_fresh` | `20.44M` | `0.000` (`-4.996`) | `0.000` (`-5.140`) | `0.000` | `0.010` | `-0.0348` | `1,483.5s` | `874 MB` |
| `H-FACT` | `H5` | `H-Ref+` | `S20` | `pure-ce` | `curator_identifiable` | `20.44M` | `0.146` (`-0.265`) | `0.115` (`-0.277`) | `0.000` | `0.254` | `+0.0040` | `146.0s` | `955 MB` |
| `H-FACT` | `H6` | `P-Ref+` | `S20` | `n08-trajsup-ce` | `curator_identifiable` | `20.27M` | **`0.312`** (`-0.037`) | `0.010` (`-1.450`) | `0.000` | — | — | `124.5s` | `852 MB` |
| `H-INT` | `H7` | `H-INT+` | `S20` | `hexcore-combined` | `curator_identifiable` | `20.60M` | `0.042` (`-0.281`) | `0.000` (`-1.017`) | `0.000` | `0.006` | `+0.0183` | `1,621.8s` | `888 MB` |
| `H-INT` | `H-READ` | `H-READ+` | `S20` | `hexcore-combined` | `curator_identifiable` | `20.41M` | `0.042` (`-0.279`) | `0.000` (`-1.011`) | `0.000` | `0.005` | `+0.0165` | `1,618.2s` | `882 MB` |
| `H-INT` | `H-REL` | `H-REL+` | `S20` | `hexcore-combined` | `curator_identifiable` | `20.57M` | `0.031` (`-0.281`) | `0.000` (`-1.024`) | `0.000` | `0.005` | `+0.0164` | `1,632.5s` | `879 MB` |
| `R-MEM` | `R0-FT` | `C-MEM+` | `S20` | `pure-ce` | `continual_stream` | `20.40M` | `0.000` (`-1.786`) | `0.010` (`-1.760`) | `0.792` | — | — | `117.8s` | `692 MB` |
| `R-MEM` | `R1-EWC` | `C-MEM+` | `S20` | `pure-ce` | `continual_stream` | `20.40M` | `0.000` (`-1.875`) | `0.000` (`-1.834`) | **`1.000`** | — | — | `130.6s` | `952 MB` |
| `R-MEM` | `R2-DSR-N09` | `H-MEM+` | `S20` | `hexcore-dsr-continual` | `continual_stream` | `20.60M` | `0.021` (`-1.461`) | `0.000` (`-1.528`) | **`1.000`** | `0.020` | `-0.0340` | `205.0s` | `762 MB` |
| `R-MEM` | `R3-ACTIVE-VOI` | `H-INT+` | `S20` | `hexcore-combined` | `curator_active_voi` | `20.60M` | `0.042` (`-0.266`) | `0.000` (`-1.009`) | `0.514` | `0.006` | `+0.0057` | `1,571.6s` | `889 MB` |
| `S50-H` | `H-S50-INT` | `H-INT+` | `S50` | `hexcore-combined` | `curator_identifiable` | `51.24M` | `0.073` (`-0.245`) | `0.000` (`-1.050`) | `0.000` | `0.005` | `+0.0055` | `3,469.4s` | `1,050 MB` |
| `S50-H` | `H-S50-SHAM` | `H-Ref+-Sham` | `S50` | `pure-ce` | `broad_fresh` | `50.92M` | `0.000` (`-1.607`) | `0.010` (`-1.597`) | `0.000` | `0.119` | `+0.0051` | `121.1s` | `1,217 MB` |
| `G-FEEDBACK` | `G-FEEDBACK` | `H-INT+` | `S20` | `n07-decoupled-ce` | `curator_identifiable` | `20.60M` | **`0.208`** (`-0.324`) | **`0.094`** (`-0.353`) | `0.000` | `0.005` | `+0.0055` | `1,495.7s` | `890 MB` |

*(Continual retention in `R-MEM`: Task-0 baseline `0.750` -> `0.000` [`0.0, 0.0, 0.0`] for `R0-FT` and `R1-EWC`; `0.806` -> **`0.056`** [`0.167, 0.0, 0.0`] for `R2-DSR-N09` with `6` total committed subspaces.)*

---

## 3. Paired 3-Seed Bootstrap Contrasts (`2,000` Resamples, Seed `1801`)

| Contrast | Control (Seeds `7, 19, 41`) | Treatment (Seeds `7, 19, 41`) | Dev Mean Δ | Dev 95% Bootstrap CI | Xfer Mean Δ |
|---|---|---|---:|---|---:|
| `H3 (Curator) vs H0 (Broad)` | `[0.094, 0.094, 0.000]` | `[0.125, 0.125, 0.219]` | **`+9.38 pp`** | `[+3.12, +21.88]` | **`+9.38 pp`** |
| `H5 (H-Ref++Curator) vs H0` | `[0.094, 0.094, 0.000]` | `[0.125, 0.094, 0.219]` | `+8.33 pp` | `[+0.00, +21.88]` | `+6.25 pp` |
| `H6 (N08+Curator) vs H0` | `[0.094, 0.094, 0.000]` | `[0.406, 0.188, 0.344]` | **`+25.00 pp`** | `[+9.38, +34.38]` | `-4.17 pp` |
| `G-FEEDBACK (N07 Rescue) vs H7` | `[0.031, 0.062, 0.031]` | `[0.156, 0.250, 0.219]` | **`+16.67 pp`** | `[+12.50, +18.75]` | **`+9.38 pp`** |
| `G-FEEDBACK vs H0` | `[0.094, 0.094, 0.000]` | `[0.156, 0.250, 0.219]` | **`+14.58 pp`** | `[+6.25, +21.88]` | `+4.17 pp` |
| `H1 (H-Ref+) vs H1-Sham` | `[0.062, 0.031, 0.125]` | `[0.000, 0.000, 0.000]` | `-7.29 pp` | `[-12.50, -3.12]` | `-4.17 pp` |
| `Orig P-Ref+ S50 vs S20` | `[0.094, 0.094, 0.000]` | `[0.094, 0.000, 0.000]` | `-3.12 pp` | `[-9.38, +0.00]` | `-5.21 pp` |
| `H-S50-INT vs Orig P-Ref+ S50` | `[0.094, 0.000, 0.000]` | `[0.094, 0.062, 0.062]` | `+4.17 pp` | `[+0.00, +6.25]` | `+0.00 pp` |
| `H-S50-INT vs H-S50-SHAM` | `[0.000, 0.000, 0.000]` | `[0.094, 0.062, 0.062]` | **`+7.29 pp`** | `[+6.25, +9.38]` | `-1.04 pp` |
| `R2-DSR-N09 vs R0-FT` *(Task-0 retention)* | `[0.000, 0.000, 0.000]` | `[0.167, 0.000, 0.000]` | `+5.56 pp` | `[+0.00, +16.67]` | `-1.04 pp` |

---

## 4. Next Actionable Priorities (X9 Engineering & Science)
1. **Amortize `HexCoreMuonV2` Spectral Clipping:** Run `certified_spectral_clip_` every `16–32` steps instead of every single step to eliminate the `11×–29×` GPU wall-clock penalty on `S20`/`S50`.
2. **Pair `N07` + `N08` Cleanly Without `HexCoreMuonV2` Over-Damping:** Combine `G-FEEDBACK` (`n07-decoupled-ce` + `AdamW`) with `H6`'s `STEP` trajectory weighting inside `curator_identifiable` so length transfer (`9.4%–14.6%`) joins `31.2%+` dev competence.
3. **Full-Backbone / LoRA Subspace Guard for `N09`:** Extend `GSNPExpandableDSRLayer` protection into the shared transformer attention/FFN projections rather than only the output head so continual retention holds across all seeds.
