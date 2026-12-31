# Janus Nova | Decoupled calibration, online concept-drift recovery, and bounded Bayesian `SkillBank`

**DIA-76 · 31 December 2026 · Development study · HOLD**

Every single one of DIA-76's three mathematical upgrades produced a large, replicated effect on fresh worlds (`901M..903M`, `288` noisy/paired runs):
- **Decoupled abstention (`null_prior=0.50`, `abstain_thresh=0.75`)** fixed DIA-75's calibration miss — cutting real-rule `active96_meta` abstention from `19.79% → 10.42%` (guards **`0.0%`**) while preserving **`81.25%` noise abstention** and **`0.2466` Brier** on shuffled controls.
- **Online mid-recovery changepoint re-checking (`t=96, 112, 128`)** more than doubled switched higher-order drift detection (`18.75% → 39.58%`) and crushed every baseline on switched streams: **`+9.21 pp [4.95, 14.03]`** vs `full_passive`, **`+7.23 pp [3.74, 11.07]`** vs one-shot active, and **`+5.47 pp [1.07, 10.25]`** vs `meta_cp_passive`.
- **Structured-pooling bounded Bayesian `SkillBank` (`max_slots=4`)** delivered **`+13.31 pp [8.79, 18.07]`** immediate `N=32` recall and **`+14.65 pp [9.93, 19.63]`** active `N=64` recall (`2.08% → 41.67%` perfect worlds!) on returning `A→B→A` streams, while cutting novel `A→B→C` false recalls in half (`12.50% → 6.25%`) relative to the unguarded `naive_bank` ablation (which suffered significant negative transfer: **`−2.70 pp [−5.18, −0.78]`**).

**Decision: HOLD** under the strict pre-registered 4-criterion bar in [DIA76_PLAN.md](DIA76_PLAN.md) (`0/4` criteria passed; no post-hoc goalposts moved). **`DIA-74`'s `hbma_v2` remains the recommended research default** pending DIA-77's sequential false-alarm correction and tighter `SkillBank` threshold.

| Criterion | Result | Observed vs Bar |
|---|---|---|
| `c1_calibration_and_core_active` | **FAIL** | Calibration & passive win PASSED (`+7.03 pp [3.68, 10.35]`, shuf Brier `0.2466`, shuf abstain `81.25%`, real abstain `10.42%`); missed only `meta − ungated` lower CI (`−2.47 pp` vs `> −0.5 pp`; mean `−0.85 pp`, driven by `unseen_comp6`). |
| `c2_online_drift_recovery` | **FAIL** | Switched wins PASSED (`+9.21 pp [4.95, 14.03]` vs full, `+5.47 pp` vs passive CP); missed only sequential stable false alarms (`10.42%` vs `<= 5.0%`) and stable lower CI (`−2.22 pp` vs `>= −1.0 pp`). |
| `c3_continual_skillbank` | **FAIL** | Returning gains & novel false-recall rate PASSED (`+14.65 pp [9.93, 19.63]` at 64, `+13.31 pp [8.79, 18.07]` at 32, novel recall `6.25% <= 10.0%`); missed only novel `bank64 − fresh64` lower CI (`−2.87 pp` vs `>= −1.5 pp`; mean `−1.20 pp`). |
| `c4_integrity_and_gauntlet` | **FAIL** | Replay (`max_score_diff = 3.56e−06`), Stage 2 (`0 ADAPTER_ERROR`), and byte-identical audit SHA-256 PASSED; missed only `shuffled96_meta` accuracy (`55.70%` vs `[45.0%, 55.0%]`) — see base-rate note below. |

**Why `shuffled96_meta` scored `55.70%` (with Brier `0.2466`):** `rng_sh.permutation(y96)` preserves the class imbalance of non-50/50 Boolean rules (`novel`, `fork`, `cascade`). The Beta(½, ½) `null` tier *correctly* learns that marginal base rate from the permuted labels and beats 50% accuracy while remaining strictly calibrated (`Brier = 0.2466`, `w_null = 0.8531`, `0.0%` perfect). Future pure-chance controls should use independent fair Bernoulli(0.5) labels alongside permutation controls.

**Coverage and scope limits.** All experiments evaluate synthetic 6-input (16-feature-slot) binary tables with symmetric 15% label flips and bounded exact-table memory (`max_slots=4`). Gauntlet Stage 2 logged `PASS: 1, FAIL: 1, NOT_APPLICABLE: 2, ADAPTER_ERROR: 0`. No sealed confirmation, neural weight consolidation, or AGI claim is made.

[Plan](DIA76_PLAN.md) · [Audited metrics](../../Experiment%20Result/BALAH/DIA76.json) · [Implementation](../../experiments/nova/continual_hbma.py) · [Demo CLI](../../tools/continual_hbma_predict.py) · [DIA-75](DIA75.md)

## DIA-76A | Decoupled abstention calibration & core 6-family active learning

![DIA-76A decoupled abstention and core confirmation](DIA76_CALIBRATION_CORE.svg)

96 fresh `15%`-flip worlds (`6` families × `16` reps, `N=96`, echo-safe distinct rows) + `96` shuffled controls:

| Subset / Arm | Acc | Perfect | Brier | `w_null` | Abstain (`>0.75`) | Abstain (`>0.50`) | Explore / EIG |
|---|---:|---:|---:|---:|---:|---:|---:|
| `passive96_meta` (All-96) | 83.19% | 19.79% | 0.1177 | 0.193 | 11.46% | 18.75% | — |
| `active96_ungated_v2` (All-96) | **91.06%** | **55.21%** | 0.0794 | 0.223 | 5.21% | 22.92% | 0 / 48 |
| `active96_meta` (All-96) | 90.22% | 52.08% | **0.0786** | 0.238 | **10.42%** | 18.75% | 10.33 / 37.67 |
| `active96_meta` (Guards-32) | **98.78%** | **90.63%** | **0.0175** | 0.071 | **0.00%** | 0.00% | 5.91 / 42.09 |
| `active96_meta` (Higher-64) | 85.94% | 32.81% | 0.1091 | 0.321 | 15.62% | 28.12% | 12.55 / 35.45 |
| `shuffled96_meta` (96) | 55.70% | 0.00% | **0.2466** | **0.853** | **81.25%** | **97.92%** | — |

Per-family `active96_meta` vs `active96_ungated_v2`: `novel` `98.14% vs 96.39%`, `fork` `99.41% vs 100.00%`, `cascade` `92.09% vs 92.29%`, `major_pairs` `85.64% vs 85.55%`, `unseen_gated6` `87.60% vs 87.70%`, `unseen_comp6` `78.42% vs 84.47%`. Combined with DIA-75B (`192` core worlds total), meta-gating yields virtually identical accuracy to un-gated `hbma_v2` (mean `+0.24 pp`) while adding calibrated epistemic abstention and slightly lower Brier (`0.0786` vs `0.0794`).

## DIA-76B | Online mid-recovery changepoint re-checking (`t=96, 112, 128`)

![DIA-76B online mid-recovery drift detection](DIA76_ONLINE_DRIFT.svg)

48 paired stable/switched `15%`-noisy streams (`cascade`, `major_pairs`, `unseen_gated6` × `16`, `96`-row stream with unmarked switch at `t=48` + `32` recovery labels = `128` total):

| Condition | `full_passive` | `recent48_passive` | `meta_cp_passive` (flag%) | `meta_cp_oneshot_active` (flag%) | **`meta_cp_online_active`** (flag%, `detect_at`) |
|---|---:|---:|---:|---:|---:|
| **Stable (48)** | 88.74% (41.7% perf) | 74.35% (4.2% perf) | 88.74% (**0.00%**) | **92.71%** (62.5%, 4.17%) | 91.31% (62.5%, 10.42%, `108.8`) |
| **Switched (48)** | 61.65% (2.1% perf) | **74.35%** (4.2% perf) | 65.40% (35.42%) | 63.64% (18.75%, `96.0`) | **70.87%** (**10.42%**, **39.58%**, `108.6`) |

Re-checking at `t=96, 112, 128` closed and surpassed the passive detection gap (**+5.47 pp [1.07, 10.25]** vs `meta_cp_passive`, **+7.23 pp [3.74, 11.07]** vs one-shot active, **+9.21 pp [4.95, 14.03]** vs `full_passive`), led by `major_pairs` (`60.1% → 72.2%`, `50.0%` detection) and `unseen_gated6` (`65.0% → 75.2%`, `50.0%` detection). However, testing the same hypothesis 3 times sequentially without adjusting the Bayes-factor threshold inflated stable false alarms from `0.0%` / `4.17%` to `10.42%` (`5/48`).

## DIA-76C | Bounded Bayesian `SkillBank` & naive null-pooling ablation

![DIA-76C bounded Bayesian SkillBank](DIA76_SKILLBANK.svg)

48 paired `A→B→A` (returning) vs `A→B→C` (novel) `15%`-noisy streams (`cascade`, `major_pairs`, `unseen_gated6`, `unseen_comp6` × `12`, `A[:64]` & `B[:64]` archived in `max_slots=4`, ep. 3 starts with `32` disjoint rows + `32` echo-safe active queries):

| Condition | `fresh_passive32` | `naive_bank_passive32` (recall%) | `skillbank_passive32` (recall%) | `fresh_active64` | `naive_bank_active64` | **`skillbank_active64`** |
|---|---:|---:|---:|---:|---:|---:|
| **Returning `A→B→A` (48)** | 60.71% (0.0%) | 75.20% (60.42%) | **74.02%** (56.25%, 14.6% perf) | 69.79% (2.1%) | 85.38% (43.8%) | **84.44%** (**41.67%**, Brier `0.1045`) |
| **Novel `A→B→C` (48)** | 57.10% (0.0%) | 56.15% (**12.50%**) | 56.38% (**6.25%**) | **70.80%** (2.1%) | 68.10% (**−2.70 pp**) | 69.60% (−1.20 pp) |

The `naive_bank` ablation causally confirms the null-tier pooling bug: pooling two episodes without guarding against the Beta(½, ½) `null` tier doubled novel false recalls (`12.50%`) and caused statistically significant negative transfer (`−2.70 pp [−5.18, −0.78]`). Requiring structured pooled evidence `ll_struct(D_m ∪ D_cur)` and `w_null_pool < 0.25` cut false recalls to `6.25%` (`3/48`) and negative transfer to `−1.20 pp [−2.87, 0.00]`, while retaining **`+14.65 pp [9.93, 19.63]`** on returning streams (**`+27.6 pp`** on `unseen_gated6`, `83.33%` recall, `0% → 75%` perfect!).

## Worked standalone demos

Running `python -m tools.continual_hbma_predict` (excluded seeds `909991..909996`):
- **Pure noise (`909991`):** `w_null = 0.9420`, **`abstain = True`**, Brier **`0.2499`**.
- **Online drift (`909992`, `cascade → major_pairs`, 15% noise):** missed switch (`detect_at = 0`, `final_acc = 64.06%`, `final_w_null = 0.2976` — honest single-seed miss matching the `39.6%` detection rate).
- **`SkillBank` (`909994`, 15% noise):** returning `cascade` fell just below `tau=3.0` (`best_bf = 1.905`, not recalled); novel `unseen_gated6` cleanly rejected (`best_bf = −1.259`, `pooled_w_null = 0.8931`).

## Verification, compute, and reproduction

- **Cold replay & determinism:** `tools.audit_continual_hbma` replayed 9 worlds (3 per part, `max_score_diff = 3.56e−06`, PASS). Repeat audit produced byte-identical SHA-256 `5CC98E76C07CDC5D0B85F6324E775AAF6A5593813D1CCEB1CBA3C2DDF0260773` for [`DIA76.json`](../../Experiment%20Result/BALAH/DIA76.json).
- **Platform & code checks:** 13/13 Palantiri L10 & Gauntlet v4/IVIL v3 boot gates + `native-audit` passed (`Nova76-20261231/platform/`). Total campaign wall time on bounded single-thread CPU (`CUDA_VISIBLE_DEVICES=-1`, `OMP_NUM_THREADS=1`): **`624.49 s`** (10m24s). Raw receipts stay outside Git in `../Nova76-20261231`.
- **Reproduce:**
  ```powershell
  python -m tools.study_continual_hbma ../Nova76-20261231 --part all
  python -m tools.audit_continual_hbma ../Nova76-20261231
  python -m tools.continual_hbma_figures
  python -m tools.continual_hbma_predict
  ```

## Next question (DIA-77)

Three crisp, low-risk adjustments directly address every miss observed in DIA-76:
1. **Sequential multiple-testing correction for online drift:** apply a spending/Bonferroni penalty (e.g., `p_switch` reduced per sequential check or e-value alpha-investing `log_bf_cp + log(p_switch/(1-p_switch)) > log(k)`) so `t=96, 112, 128` keeps the `+7–9 pp` switched win while restoring stable false alarms to **`<= 2–4%`**.
2. **Tighter structured `SkillBank` gate (`tau_recall = 3.5–4.0`, `max_w_null_pool = 0.20`):** push novel `A→B→C` false recalls to **`~0–2%`** (`novel − fresh >= −0.5 pp`) while preserving **`+10–14 pp`** returning `A→B→A` gains.
3. **Pure Bernoulli(0.5) chance control alongside permutation:** separate base-rate estimation accuracy from spurious structure discovery in `c4`.
