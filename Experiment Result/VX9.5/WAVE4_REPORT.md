# ELENDIL VX9.5 · Briareus — Wave 4 (5-Seed S20 Integration & Replication) Report

> **Verdict: `NO_CANDIDATE_QUALIFIED` — Wave 5 (S50 Open Scaling) is FAIL-CLOSED BLOCKED.**
>
> All **30 / 30** S20 (~20M-parameter) fits completed cleanly (`SCIENTIFICALLY_RESOLVED`, `0` failures, `0` pending) on Kaggle 2×T4 in **6,601.96 summed GPU-seconds** (~55 min dual-T4 wall time). Every one of the 5 non-baseline finalists failed `experiments.vx95.selection.select_next_stage_candidates()` across 5 matched seeds (`[701, 727, 751, 773, 797]`). Stay at **V9.5** — do **not** scale these recipes to S50 or promote to V10.

---

## 1. Provenance & Verification

| Field | Value |
|---|---|
| Program | `ELENDIL-VX9.5-BRIAREUS-v1` |
| Wave | `wave4_integration_replication` |
| Pinned source commit | `1b6769cdbbc326f30b5a0da55b3e26ba214e5c6b` |
| Resume archive | `ELENDRIL_VX95_WAVE4_INTEGRATION_REPLICATION_RESUME.zip` (`82,314` bytes) |
| Resume archive SHA-256 | `3cbd9b5a72bf6e288cef45947ca988329337258de41564b018e93af2771e3823` |
| Analysis archive | `ELENDRIL_VX95_WAVE4_INTEGRATION_REPLICATION_ANALYSIS.zip` (`2,623` bytes) |
| Analysis archive SHA-256 | `8c0f55e9eafd517c7c8bd297b00bafc85d26b0e83c8eaf6547f1d89804acf809` |
| Completed fits | **30 / 30** (`SCIENTIFICALLY_RESOLVED: 30`, `failures: []`, `pending_training_jobs: []`, `pending_evaluation_jobs: []`) |
| Cold confirmation | **Not opened** (`cold_confirmation_verified: false`, `selection_split: public_test_dev_audit_no_sealed_confirm`) |
| Total summed GPU-seconds | `6,601.96 s` (`1.83` GPU-hours across 2×T4) |
| Wave 5 gate artifact | [PRIOR_SELECTION_FOR_WAVE5.json](PRIOR_SELECTION_FOR_WAVE5.json) (`status: NO_CANDIDATE_QUALIFIED`) |
| Machine-computed audit | [WAVE4_AUDIT.json](WAVE4_AUDIT.json) |

Notice the Kaggle ENOSPC fix held perfectly: `_RESUME.zip` was only **82 KB** across 30 completed S20 (~20M) fits, and auto-discovery of `PRIOR_SELECTION_FOR_WAVE4.json` worked on the first try with zero manual dataset upload or Cell-1 edits.

---

## 2. Executive Summary Table (6 Arms × 5 Seeds, S20 ~20M, 4,096 Updates)

| Arm | Family | Params | Mean Loss ± SD | Mean Time (s) | Primary Metric (Mean ± SD) | Matched Contrast | Gate Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| `r0_pref_plus` | Baseline anchor | 20,138,508 | 1.9403 ± 0.0539 | 299.3 | R2 clean: **42.66% ± 4.64%** (gap `0.00pp`) | Anchor | Baseline |
| `r2_rel_post` | R2 relational | 20,156,349 | 1.5568 ± 0.2990 | 364.4 | R2 clean: **40.16% ± 4.44%** (gap **`+11.25pp`**) | **-2.50pp** vs `r0_pref_plus` (1/5 non-regressing) | **REJECTED** |
| `r3_center_learned` | R3 mod-11 induction | 20,027,214 | 2.4194 ± 0.0254 | 138.3 | Clean: **3.12% ± 3.13%** (unpaired `11.25%`) | **-8.13pp** vs unpaired (0/5 seeds) | **REJECTED** |
| `r3_pointer` | R3 mod-11 pointer | 20,027,214 | 2.4089 ± 0.0161 | 139.8 | Clean: **3.12% ± 3.83%** (unpaired `10.00%`) | **-6.88pp** vs unpaired (0/5 seeds) | **REJECTED** |
| `r4_ab_csb_gsnp_primreplay` | R4 continual (SVD) | 20,138,508 | 1.3243 ± 0.0861 | 198.7 | Task A: **37.19% ± 4.01%** \| Task B: **43.44% ± 2.38%** | **0.00pp** vs `none+primreplay` (+18.9s/fit) | **REJECTED** |
| `r4_ab_none_primreplay` | R4 continual (plain) | 20,138,508 | 1.3259 ± 0.0802 | 179.8 | Task A: **37.19% ± 4.01%** \| Task B: **43.44% ± 2.38%** | **-5.47pp** vs `r0_pref_plus` R2 (2/5 non-regressing) | **REJECTED** |

### Exact `select_next_stage_candidates()` Output
- **`status`:** `NO_CANDIDATE_QUALIFIED`
- **`selected`:** `[]`
- **`failed_mechanism`:** `primary_generalization_gain`
- **`next_discriminating_experiment`:** Run R3 encoder-vs-route diagnostic (supplied vs learned route, mod-11 non-affine) to localize bottleneck.

---

## 3. Family-by-Family Analysis

### 3.1 R2 Relational Binding (`r2_rel_post` vs `r0_pref_plus`)

`r2_rel_post` **replicated its causal edge sensitivity on 5/5 S20 seeds**, yet **regressed on clean accuracy and length extrapolation**:

- **Causal edge-permutation sensitivity (replicated 5/5):** Permuting directed edges dropped `r2_rel_post` accuracy on every single seed: `[+17.97, +8.59, +7.03, +11.72, +10.94] pp` (**mean `+11.25pp ± 4.19pp`**, permuted `28.91%`). `r0_pref_plus` showed **exactly `0.00pp`** gap on all 5 seeds (`42.66%` clean = `42.66%` permuted), confirming it stays on the identity-copy shortcut.
- **Clean R2 accuracy regressed:** `r2_rel_post` scored `40.16%` vs `r0_pref_plus` `42.66%` (**`-2.50pp`**, per-seed deltas: `[+0.79, -3.91, -1.56, -6.25, -1.56] pp`, only `1/5` non-regressing).
- **Layout Ladder regressed sharply at short & long horizons:**

| Length | `r0_pref_plus` (Mean ± SD) | `r2_rel_post` (Mean ± SD) | Delta (`r2_rel_post - r0`) |
|---:|---:|---:|---:|
| L4 | 39.38% ± 6.48% | 18.13% ± 10.46% | **-21.25pp** |
| L8 | 25.00% ± 8.84% | 14.38% ± 5.68% | **-10.62pp** |
| L12 | 18.75% ± 9.38% | 13.12% ± 6.78% | **-5.63pp** |
| L16 | 17.50% ± 7.84% | 11.25% ± 3.56% | **-6.25pp** |
| L24 | 15.00% ± 8.67% | 18.13% ± 4.08% | **+3.13pp** |
| L32 | 15.63% ± 7.65% | 8.75% ± 6.41% | **-6.88pp** |

- **Training instability:** `r2_rel_post` final loss variance exploded (`1.5568 ± 0.2990`, ranging `1.2616` to `1.8784`) vs `r0_pref_plus` (`1.9403 ± 0.0539`), and interestingly **lower training loss correlated with worse R2 clean accuracy** (seeds 773/797 had loss `1.26/1.29` but R2 `36.7%/34.4%`, while seeds 701/751 had loss `1.86/1.88` and R2 `41.4%/44.5%`). Adding directed message passing cost **`+65.04 s/fit`** (+21.7%) and **`+17,841` params**.

**Takeaway:** The directed-message mechanism is **causally active** (not a dead wrapper), which rules out pure wiring failure, but at S20 with 4,096 updates it overfits / destabilizes optimization relative to `r0_pref_plus`.

### 3.2 R3 Mod-11 Induction (`r3_center_learned` & `r3_pointer`)

Both Wave 2 S9 winners **completely collapsed at S20**:

- Training loss plateaued at **chance over 11 classes**: `ln(11) = 2.3979`.
  - `r3_center_learned`: **`2.4194 ± 0.0254`**
  - `r3_pointer`: **`2.4089 ± 0.0161`**
- **Clean exact accuracy** dropped from Wave 2 S9 (`16.7%` / `15.6%`) to **`3.12%`** on both arms at S20 (below random `1/11 = 9.09%`, with `0.00%` on seeds 751 and 773!).
- **Every view except `ambiguous` failed to beat unpaired controls:**

| View | `r3_center_learned` | `r3_pointer` |
|---|---:|---:|
| `clean` | **3.12% ± 3.13%** | **3.12% ± 3.83%** |
| `renamed` | 4.37% ± 3.57% | 6.88% ± 1.40% |
| `reversed` | 10.63% ± 5.23% | 7.50% ± 6.48% |
| `scrambled` | 9.37% ± 7.97% | 8.75% ± 4.64% |
| `unpaired` | **11.25% ± 4.74%** | **10.00% ± 4.08%** |
| `ambiguous` (justified abstention) | 100.0% | 100.0% |
| `clean - unpaired` (5 seeds) | **-8.13pp** (0/5) | **-6.88pp** (0/5) |

- **Crucial diagnostic clue:** `justified_abstention_rate = 100.0%` on unanswerable prompts with `0.0%` false abstention on answerable prompts means the abstention branch works trivially, **while the actual mod-11 functional mapping never escaped chance at S20**. The Wave 2 S9 advantage (`16.7%`/`15.6%` over 3 seeds) did **not** replicate when scaled 2.2× in parameters with the same 4,096 updates.

### 3.3 R4 Continual Learning (`r4_ab_csb_gsnp_primreplay` vs `r4_ab_none_primreplay`)

This is the cleanest negative ablation result of the entire VX9.5 campaign:

- **Exact 5/5-seed accuracy tie between SVD projection (`csb_gsnp`) and plain `none+primreplay`:**
  - Task A final: **`37.19% ± 4.01%`** vs **`37.19% ± 4.01%`** — per-seed delta is **`0.00pp` on all 5 seeds**.
  - Task B final: **`43.44% ± 2.38%`** vs **`43.44% ± 2.38%`** — per-seed delta is **`0.00pp` on all 5 seeds**.
  - Final loss: `1.3243 ± 0.0861` vs `1.3259 ± 0.0802` (`Δ = -0.0016`).
  - Wall time: `198.7 s` vs `179.8 s` (`csb_gsnp` adds **`+18.87 s/fit`** overhead for zero accuracy gain).
- **Retention probe trajectory (`B+{0,2,4,8,16,32}`):**

| Probe | `csb_gsnp` Task A | `csb_gsnp` Task B | `none` Task A | `none` Task B |
|---|---:|---:|---:|---:|
| `B+0` | 36.56% | 42.97% | 36.88% | 42.97% |
| `B+2` | 36.56% | 43.28% | 37.03% | 43.59% |
| `B+4` | 37.03% | 43.59% | 36.88% | 43.44% |
| `B+8` | 37.19% | 43.44% | 37.19% | 43.12% |
| `B+16` | 37.19% | 43.28% | 37.19% | 43.44% |
| `B+32` | 37.19% | 43.59% | 37.19% | 43.44% |
| `final` | **37.19%** | **43.44%** | **37.19%** | **43.44%** |

- **Subtle behavioral fingerprint:** Although discrete accuracies tied 100%, continuous logit disagreement vs `B+0` differed slightly (`swap_shared` dropped `task_A_disagreement` from `0.0316 -> 0.0206` on `csb_gsnp` and `0.0314 -> 0.0159` on `none`, while `swap_op_bank`, `swap_router`, and `swap_sham` produced virtually zero accuracy change).
- **Why both failed the selection gate:** Both arms achieved zero forgetting (in fact slight positive backward drift: `-0.63pp` / `-0.31pp`), proving `primreplay` does 100% of the retention work on Task A→B. However, **neither arm cleared the `prior_competence >= 0.60` floor** (`0.366` and `0.369`), because at S20 with 4,096 updates the model never became competent enough on Task A before switching.

---

## 4. Full 30-Fit Per-Seed Table

| Arm | Seed | Params | Loss | Time (s) | Key Metrics |
|---|---:|---:|---:|---:|---|
| `r0_pref_plus` | 701 | 20,138,508 | 1.9997 | 303.7 | R2=40.62%, perm=40.62%, gap=+0.00pp, L4=31.25%, L32=9.38% |
| `r0_pref_plus` | 727 | 20,138,508 | 1.9512 | 302.0 | R2=47.66%, perm=47.66%, gap=+0.00pp, L4=34.38%, L32=6.25% |
| `r0_pref_plus` | 751 | 20,138,508 | 1.8625 | 297.2 | R2=46.09%, perm=46.09%, gap=+0.00pp, L4=40.62%, L32=25.00% |
| `r0_pref_plus` | 773 | 20,138,508 | 1.9131 | 297.7 | R2=42.97%, perm=42.97%, gap=+0.00pp, L4=46.88%, L32=18.75% |
| `r0_pref_plus` | 797 | 20,138,508 | 1.9749 | 296.0 | R2=35.94%, perm=35.94%, gap=+0.00pp, L4=43.75%, L32=18.75% |
| `r2_rel_post` | 701 | 20,156,349 | 1.8603 | 358.5 | R2=41.41%, perm=23.44%, gap=+17.97pp, L4=9.38%, L32=3.12% |
| `r2_rel_post` | 727 | 20,156,349 | 1.4935 | 357.5 | R2=43.75%, perm=35.16%, gap=+8.59pp, L4=25.00%, L32=3.12% |
| `r2_rel_post` | 751 | 20,156,349 | 1.8784 | 362.9 | R2=44.53%, perm=37.50%, gap=+7.03pp, L4=31.25%, L32=9.38% |
| `r2_rel_post` | 773 | 20,156,349 | 1.2616 | 364.5 | R2=36.72%, perm=25.00%, gap=+11.72pp, L4=6.25%, L32=9.38% |
| `r2_rel_post` | 797 | 20,156,349 | 1.2905 | 378.6 | R2=34.38%, perm=23.44%, gap=+10.94pp, L4=18.75%, L32=18.75% |
| `r3_center_learned` | 701 | 20,027,214 | 2.4424 | 129.0 | clean=6.25%, ren=3.12%, rev=9.38%, scr=3.12%, unp=9.38%, abs=100.0% |
| `r3_center_learned` | 727 | 20,027,214 | 2.3881 | 141.0 | clean=6.25%, ren=0.00%, rev=12.50%, scr=12.50%, unp=18.75%, abs=100.0% |
| `r3_center_learned` | 751 | 20,027,214 | 2.4246 | 141.0 | clean=0.00%, ren=3.12%, rev=6.25%, scr=6.25%, unp=6.25%, abs=100.0% |
| `r3_center_learned` | 773 | 20,027,214 | 2.4438 | 140.6 | clean=0.00%, ren=9.38%, rev=18.75%, scr=21.88%, unp=9.38%, abs=100.0% |
| `r3_center_learned` | 797 | 20,027,214 | 2.3983 | 139.8 | clean=3.12%, ren=6.25%, rev=6.25%, scr=3.12%, unp=12.50%, abs=100.0% |
| `r3_pointer` | 701 | 20,027,214 | 2.4353 | 141.8 | clean=3.12%, ren=6.25%, rev=12.50%, scr=3.12%, unp=9.38%, abs=100.0% |
| `r3_pointer` | 727 | 20,027,214 | 2.4004 | 142.7 | clean=3.12%, ren=6.25%, rev=6.25%, scr=9.38%, unp=12.50%, abs=100.0% |
| `r3_pointer` | 751 | 20,027,214 | 2.4116 | 141.6 | clean=0.00%, ren=6.25%, rev=15.62%, scr=9.38%, unp=3.12%, abs=100.0% |
| `r3_pointer` | 773 | 20,027,214 | 2.4039 | 142.2 | clean=0.00%, ren=9.38%, rev=0.00%, scr=15.62%, unp=12.50%, abs=100.0% |
| `r3_pointer` | 797 | 20,027,214 | 2.3935 | 130.8 | clean=9.38%, ren=6.25%, rev=3.12%, scr=6.25%, unp=12.50%, abs=100.0% |
| `r4_ab_csb_gsnp_primreplay` | 701 | 20,138,508 | 1.2779 | 204.8 | B+0(A=39.06%, B=43.75%) → final(A=41.41%, B=43.75%), drop=-2.35pp |
| `r4_ab_csb_gsnp_primreplay` | 727 | 20,138,508 | 1.3302 | 204.1 | B+0(A=32.81%, B=40.62%) → final(A=32.81%, B=40.62%), drop=+0.00pp |
| `r4_ab_csb_gsnp_primreplay` | 751 | 20,138,508 | 1.3028 | 198.4 | B+0(A=35.94%, B=45.31%) → final(A=35.94%, B=45.31%), drop=+0.00pp |
| `r4_ab_csb_gsnp_primreplay` | 773 | 20,138,508 | 1.2433 | 190.7 | B+0(A=34.38%, B=43.75%) → final(A=34.38%, B=46.09%), drop=+0.00pp |
| `r4_ab_csb_gsnp_primreplay` | 797 | 20,138,508 | 1.4673 | 195.6 | B+0(A=40.62%, B=41.41%) → final(A=41.41%, B=41.41%), drop=-0.79pp |
| `r4_ab_none_primreplay` | 701 | 20,138,508 | 1.2519 | 180.6 | B+0(A=41.41%, B=43.75%) → final(A=41.41%, B=43.75%), drop=+0.00pp |
| `r4_ab_none_primreplay` | 727 | 20,138,508 | 1.3352 | 180.8 | B+0(A=32.03%, B=39.84%) → final(A=32.81%, B=40.62%), drop=-0.78pp |
| `r4_ab_none_primreplay` | 751 | 20,138,508 | 1.3397 | 180.3 | B+0(A=35.94%, B=45.31%) → final(A=35.94%, B=45.31%), drop=+0.00pp |
| `r4_ab_none_primreplay` | 773 | 20,138,508 | 1.2547 | 181.5 | B+0(A=33.59%, B=44.53%) → final(A=34.38%, B=46.09%), drop=-0.79pp |
| `r4_ab_none_primreplay` | 797 | 20,138,508 | 1.4479 | 176.0 | B+0(A=41.41%, B=41.41%) → final(A=41.41%, B=41.41%), drop=+0.00pp |

---

## 5. Root-Cause Diagnosis & Recommended Next Steps (Stay at V9.5)

**Do NOT launch Wave 5 (S50).** Scaling under-trained or chance-plateaued S20 models to 50M parameters would burn Kaggle T4 hours without answering a valid question. Three crisp findings guide the next targeted iteration:

1. **All S20 models are heavily under-trained / optimization-starved at 4,096 updates:**
   - Every arm took only `130–378 s` on a T4 GPU, yet `r0_pref_plus` only reached `39.4%` at `L4`, `r4` stayed at `36.6–36.9%` prior competence (far below the `60%` gate), and both `r3` arms sat flat at `ln(11) ≈ 2.40`.
   - **Next action:** Run a fast S9/S20 compute-horizon & LR/batch scaling diagnostic (`4,096 → 16,384 → 32,768` updates) on `r0_pref_plus`, `r2_rel_post`, and `r3_pointer` to separate **optimization/horizon starvation** from **architectural capacity limits**.
2. **Isolate R3's encoder vs routing bottleneck before investing in learned induction:**
   - `r3_center_learned` and `r3_pointer` both hit `3.12%` clean vs `10–11%` unpaired at S20 while keeping `100%` justified abstention.
   - **Next action:** Run the `select_next_stage_candidates()`-recommended R3 diagnostic comparing **supplied vs learned route** on mod-11 non-affine tasks over longer optimization horizons.
3. **Drop `csb_gsnp` SVD overhead for A→B continual learning unless reverse-order `B→A` is the target:**
   - On Task A→B, `r4_ab_none_primreplay` matches `r4_ab_csb_gsnp_primreplay` to **0.00pp across all 5 seeds** while saving `18.9 s/fit`.
   - Keep `r4_ab_none_primreplay` as the lean default baseline; re-test subspace projection **only after** prior Task A competence exceeds `60%`, where catastrophic forgetting actually becomes non-trivial to measure.
4. **Keep `r2_rel_post`'s causal message passing, fix its optimization stability:**
   - `r2_rel_post` is the **only** model across Waves 1–4 that consistently breaks the `0.00pp` identity-copy shortcut (`+11.25pp` edge-perm gap, 5/5 S20 seeds).
   - **Next action:** Test regularization/normalization/LR tuning on `r2_rel_post` (why lower training loss `1.26` yielded worse R2 accuracy `36.7%` than loss `1.88` at `44.5%` — classic overfitting or shortcut-memorization under S20 capacity).
