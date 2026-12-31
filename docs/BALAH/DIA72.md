# Janus Nova | Shared-noise table BMA and noise-aware active experimentation

**DIA-72 · 31 December 2026 · Development study · HOLD**

Replacing marginal weighted-Hamming collapse with **Shared-Noise Complete-Table BMA** (`noisy_bool_bma`) and driving active queries with **exact expected information gain over noisy observations** (`eig_full`) broke the noise-active barrier that defeated DIA-63, DIA-69 (−5.88 pp), and DIA-70 (−4.76 pp). On **108 fresh worlds** across six families and three noise levels (`0%`, `15%`, `30%`), `dense_eig_full` reached **85.45%** overall (52.78% perfect) versus **81.66%** for equal-label `passive72_bma` (**+3.79 pp** [1.66, 6.18]) and **70.83%** for `legacy_active72` (**+14.61 pp** [10.88, 18.42]). At **15% label flips** it led passive by **+2.95 pp** [0.22, 5.69] (**+29.34 pp** over legacy active); at **30% label flips** it led passive by **+7.47 pp** [2.04, 13.41].

**Decision: HOLD** under the pre-registered rule in [DIA72_PLAN.md](DIA72_PLAN.md). Two of three promotion gates passed (`15%` lower bound > 0 and worst family delta ≥ −2.0 pp: `0.00` clean, `−0.52` at 15%). The clean (`0%`) gate returned **`+0.95 pp` [0.00, 2.39]**, narrowly missing strictly positive lower bound because five of six families already hit the **100.00% ceiling** for `passive72_bma`. Existing repository defaults remain unchanged.

**Coverage and scope limits.** All measurements cover synthetic binary tables of width 16 and order ≤ 4 (`64` disjoint clean test queries per world). Gauntlet Stage 2 logged **0 `ADAPTER_ERROR`s** (`PASS: 1, FAIL: 1, NOT_APPLICABLE: 2`), with cognitive benchmarks C01–C07 inapplicable to the numeric adapter. No sealed confirmation, neural scaling, or general intelligence claim is made. Note: the plan label `parity3` maps to `tools.study_prism.KINDS`'s exact key `'parity'` (3-input parity).

[Plan](DIA72_PLAN.md) · [Audited metrics](../../Experiment%20Result/BALAH/DIA72.json) · [Implementation](../../experiments/nova/bma.py) · [Demo CLI](../../tools/bma_predict.py) · [DIA-71](DIA71.md)

## Why the previous active loop broke — and what changed

Two independent bottlenecks kept earlier active systems below passive sampling under label flips:

1. **Readout collapse (`Nova.predict`):** collapsing the posterior over candidate groups into per-column inclusion logits $z_i = \operatorname{logit}(P(i \in S \mid D))$ discards multi-way truth-table structure. `noisy_bool_bma` keeps the full joint posterior $w_{\epsilon, S} \propto P(\epsilon) P(S) \prod_a P(n_{0,a}, n_{1,a} \mid \epsilon)$ over a 9-point shared flip-rate grid $\epsilon \in [10^{-4}, 0.30]$ and predicts directly from the cell posteriors $\sigma\!\left((n_1 - n_0)\log\frac{1-\epsilon}{\epsilon}\right)$, falling back to weighted Hamming only on empty cells.
2. **Noise-blind querying and BALD's empty-cell blind spot:** counterexample search treats a flipped label as a deterministic causal witness. Standard structure-only BALD (`eig_struct`) fixes witness hallucination but assigns zero value to an unobserved cell of an already-winning truth table ($H_2(0.5) - H_2(0.5) = 0$). Exact joint mutual information (`eig_full`),
   $$I(Y(x); S, \epsilon, f_S \mid D) = H_2\!\left(\mathbb{E}_{S,\epsilon}[q_{S,\epsilon}(x)]\right) - \mathbb{E}_{S,\epsilon}[H_2(\epsilon)],$$
   rewards both resolving structural ambiguity and filling unobserved cells at the inferred noise rate $\epsilon$.

## DIA-72A | Fixed-proposal readout comparison

### Panel A1: 160 unfamiliar 4-input rules (paired 0% and 15% flips = 320 worlds)

![DIA-72A readout comparison](DIA72_READOUT.svg)

| Proposal (groups) | Verifier | Clean acc | Clean perf | Clean Brier | Clean sup | Noisy 15% acc | Noisy Brier | All acc | All perf | Median ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exhaustive (2,516) | `beta_hamming` | 94.37% | 46.25% | 0.04131 | 86.25% | 73.35% | 0.18462 | 83.86% | 23.44% | 2.26 |
| Exhaustive (2,516) | `beta_table_bma` | 93.76% | 41.88% | 0.06207 | 86.25% | 73.75% | 0.18029 | 83.75% | 21.56% | 6.79 |
| Exhaustive (2,516) | `noisy_bma_raw` | **96.77%** | **61.25%** | **0.01787** | **95.63%** | **73.97%** | **0.17764** | **85.37%** | **31.56%** | 29.55 |
| Exhaustive (2,516) | `noisy_bma` | 96.76% | **61.25%** | 0.02205 | **95.63%** | 73.95% | 0.17943 | 85.35% | **31.56%** | 37.96 |
| Adaptive Pair (3 DIA-71 seeds) | `beta_hamming` | 93.13% | 43.75% | 0.05041 | 80.42% | 72.19% | 0.19123 | 82.66% | 22.19% | 0.96 |
| Adaptive Pair (3 DIA-71 seeds) | `noisy_bma` | 95.20% | 56.88% | 0.03483 | 90.00% | 72.30% | 0.19200 | 83.75% | 29.06% | 3.86 |
| Adaptive Energy (≤ 382) | `beta_hamming` | 92.89% | 43.13% | 0.05131 | 80.00% | 72.38% | 0.18971 | 82.64% | 21.88% | 1.12 |
| Adaptive Energy (≤ 382) | `noisy_bma` | 95.09% | 56.25% | 0.03716 | 88.13% | 72.44% | 0.19063 | 83.76% | 28.75% | 3.75 |
| Oracle Injected (diagnostic) | `noisy_bma` | 96.83% | 61.88% | 0.02170 | 96.25% | 74.04% | 0.17994 | 85.43% | 31.88% | 3.73 |

- Paired 95% bootstrap (`5,000` resamples): Exhaustive `noisy_bma − beta_hamming` gained **+1.49 pp** [0.86, 2.14] overall, **+2.39 pp** [1.57, 3.30] clean, and **+0.60 pp** [−0.34, 1.50] at 15% noise. Clean Brier fell nearly 2× (`0.04131 → 0.02205`, `0.01787` without Hamming backoff).
- Proposal headroom: `oracle_injected − adaptive_energy` (`noisy_bma`) was **+1.67 pp** [1.02, 2.38] (`+1.74 pp` clean, `+1.60 pp` noisy), matching `energy_hit` = **90.62%** clean and **60.00%** noisy.
- `noisy_bma_raw` (no empty-cell Hamming backoff) matched or slightly beat `noisy_bma` on Brier (`0.09776` vs `0.10074` all) and ran faster (`29.55` vs `37.96` ms).
- Learned `adaptive_pair` (`83.75%`) and zero-weight `adaptive_energy` (`83.76%`) were effectively tied, both running **~10× faster** than exhaustive `noisy_bma` (`3.8` vs `38.0` ms).
- **Compute tradeoff:** unbatched exhaustive `noisy_bma` evaluates all 9 $\epsilon$ points per world (`37.96 ms` vs `2.26 ms` for `beta_hamming`).

### Panel A2: 144 fresh mixed-family worlds (6 DIA-70 families + 2× novel)

| Proposal | Verifier | Clean acc | Noisy 15% acc | All acc | All Brier | All perf |
|---|---|---:|---:|---:|---:|---:|
| Exhaustive | `beta_hamming` | **91.95%** | 74.91% | 83.43% | 0.12047 | 29.17% |
| Exhaustive | `beta_table_bma` | 90.97% | **76.39%** | **83.68%** | 0.12211 | 28.47% |
| Exhaustive | `noisy_bma` | 91.65% | 75.59% | 83.62% | **0.11202** | **31.94%** |
| Adaptive Energy | `beta_hamming` | 92.06% | 73.72% | 82.89% | 0.12498 | 29.17% |
| Adaptive Energy | `noisy_bma` | 91.54% | 74.41% | 82.98% | 0.11827 | 31.94% |

On mixed families containing 6-input `major_pairs` rules outside the order-≤ 4 hypothesis class, `noisy_bma` absorbed the model mismatch by raising clean `eps_hat` to `0.0429`, yielding slightly lower clean accuracy (`91.65%` vs `91.95%`) while still improving overall Brier (`0.11202` vs `0.12047`) and exact-world recovery (`31.94%` vs `29.17%`).

## DIA-72B | Equal 72-label active vs passive across noise

108 fresh worlds (`6` families × `3` noise levels × `6` worlds/cell), `48` initial observations + `24` queried labels (strictly disjoint from the `64` clean test queries). Negative control `shuffled_bma` landed at **53.08%** (inside chance `[45%, 55%]`).

![DIA-72B active vs passive across noise](DIA72_ACTIVE_NOISE.svg)

| Arm | 0% acc (perf) | 15% acc (perf) | 30% acc (perf) | All acc (perf) | All Brier | All sup | Repeat frac | Median ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `init48_bma` (48 labels) | 91.67% (44.4%) | 75.04% (11.1%) | 58.51% (0.0%) | 75.07% (18.5%) | 0.16007 | 40.74% | — | 33.1 |
| `passive72_old` | 96.57% (75.0%) | 85.72% (16.7%) | 59.16% (0.0%) | 80.48% (30.6%) | 0.13089 | 50.00% | — | 2.9 |
| `passive72_bma` | 96.35% (80.6%) | 88.45% (33.3%) | 60.16% (0.0%) | 81.66% (38.0%) | 0.11839 | 51.85% | — | 28.4 |
| `legacy_active72` | 94.97% (69.4%) | 62.07% (0.0%) | 55.47% (0.0%) | 70.83% (23.1%) | 0.18068 | — | — | 33.1 |
| `dense_eig_struct` | 95.18% (58.3%) | 86.63% (30.6%) | 65.71% (8.3%) | 82.51% (32.4%) | 0.11538 | **65.74%** | 0.266 | 1,094.6 |
| `sparse_eig_full` | **97.44%** (83.3%) | 89.32% (47.2%) | 63.80% (11.1%) | 83.52% (47.2%) | 0.11669 | 56.48% | 0.234 | 90.9 |
| **`dense_eig_full`** | 97.31% (83.3%) | 91.41% (58.3%) | 67.62% (16.7%) | 85.45% (52.8%) | 0.09984 | 60.19% | 0.219 | 624.8 |
| `dense_eig_hybrid` | 96.66% (83.3%) | **91.71%** (61.1%) | **69.10%** (16.7%) | **85.82%** (53.7%) | **0.09942** | 62.04% | 0.255 | 1,184.6 |
| `shuffled_bma` (neg. ctrl) | 54.17% (0.0%) | 53.52% (0.0%) | 51.56% (0.0%) | 53.08% (0.0%) | 0.28997 | 0.00% | — | — |

### Paired 95% bootstrap contrasts (percentage points)

| Contrast | 0% noise | 15% noise | 30% noise | All (108 worlds) |
|---|---:|---:|---:|---:|
| `dense_eig_full − passive72_bma` | +0.95 [0.00, 2.39] | **+2.95 [0.22, 5.69]** | **+7.47 [2.04, 13.41]** | **+3.79 [1.66, 6.18]** |
| `dense_eig_full − passive72_old` | +0.74 [0.00, 1.69] | **+5.69 [2.47, 9.07]** | **+8.46 [2.78, 14.80]** | **+4.96 [2.66, 7.55]** |
| `dense_eig_full − legacy_active72` | +2.34 [−0.48, 5.95] | **+29.34 [23.09, 35.50]** | **+12.15 [5.95, 18.88]** | **+14.61 [10.88, 18.42]** |
| `dense_eig_full − dense_eig_struct` | **+2.13 [0.26, 3.99]** | **+4.77 [1.39, 8.68]** | +1.91 [−1.74, 5.43] | **+2.94 [1.16, 4.75]** |
| `dense_eig_full − sparse_eig_full` | −0.13 [−1.26, 0.91] | +2.08 [−1.13, 5.90] | +3.82 [−0.26, 8.59] | **+1.92 [0.07, 3.96]** |
| `sparse_eig_full − passive72_bma` | +1.09 [−0.13, 2.69] | +0.87 [−3.78, 4.86] | +3.65 [−1.13, 8.77] | +1.87 [−0.33, 4.21] |

### Per-family accuracy (15% noise / 30% noise)

| Family | `passive72_bma` | `legacy_active72` | `dense_eig_struct` | `sparse_eig_full` | `dense_eig_full` |
|---|---:|---:|---:|---:|---:|
| `cascade` | 67.19 / 56.51 | 62.76 / 54.43 | 72.40 / 49.22 | **73.44** / 53.12 | 69.27 / 54.17 |
| `fork` | 91.41 / 63.02 | 67.45 / 60.16 | 92.45 / 70.57 | **98.18** / 67.97 | 96.61 / **71.09** |
| `novel` | 83.59 / 63.02 | 75.00 / 57.81 | 86.46 / 69.27 | 88.28 / 67.19 | **89.58** / **69.53** |
| `parity` (3-in) | 99.74 / 53.12 | 50.26 / 52.86 | 98.70 / 67.19 | 90.62 / 57.29 | **100.00** / **68.49** |
| `parity4` | **93.49** / 54.69 | 52.34 / 49.48 | 71.09 / 61.46 | 85.42 / 60.68 | 92.97 / **65.62** |
| `reuse` | 95.31 / 70.57 | 64.58 / 58.07 | 98.70 / 76.56 | **100.00** / 76.56 | **100.00** / **76.82** |

`dense_eig_struct` found slightly more exact supports overall (**65.74%** vs **60.19%**), yet lost **20.4 pp in perfect-world accuracy** (`32.4%` vs `52.8%`) — most dramatically on `parity4` at 15% noise (`71.09%` vs `92.97%`) — confirming the empty-cell blind spot mathematically predicted in the plan. Meanwhile, `sparse_eig_full` cut median runtime **6.9×** relative to `dense_eig_full` at 15% noise (`90.9` vs `624.8` ms overall), trading −1.92 pp overall mostly on noisy parity proposals.

## DIA-72C | Stressors: echo corruption, early stopping, unmarked switches

![DIA-72C stressors](DIA72_STRESSORS.svg)

- **C1 — Echo vs independent noise (60 novel worlds, 15% flips):** Allowing repeated exact 16-bit queries collapsed under echo corruption (`eig_full_repeat` **82.71%**, `5.0%` perfect, `7.25` repeats, `eps_hat = 0.203`, below `passive72_bma` **83.98%**). Forbidding repeated exact rows (`eig_full_distinct`) instead queries *distinct* 16-bit vectors that collide in the same ambiguous truth-table cell, completely neutralizing echo corruption: **91.30%** (`60.0%` perfect, **+8.59 pp [5.47, 11.74]** vs repeat, **+7.32 pp [3.28, 11.20]** vs passive). Under independent flips it also matched or beat repeating (`91.30%` vs `90.83%`, `+0.47 pp` [−1.28, 2.42]). **Distinct-row querying strictly dominates repeat-allowed querying whenever multiple inputs map to the same latent cell.**
- **C2 — EIG early stopping (60×2 novel worlds):** On clean data, `stop_005` ($\tau = 0.05$ bits) kept **100.00%** accuracy and **100.00%** perfect worlds using **3.35 queries** instead of 24 (**86.0% fewer paid labels**); `stop_010` kept **100.00%** (Brier `0.00001`) using **1.22 queries** (**94.9% fewer labels**). Under 15% flips, `stop_005` scored `94.24%` (vs `94.43%` full, saving `1.53` queries) and `stop_010` scored `93.07%` (perfect `46.7%` vs `60.0%`, saving `4.38` queries).
- **C3 — Unmarked 96-row context switches (72 paired worlds, 15% flips):** `bma_changepoint` gained **+9.40 pp [6.49, 12.30]** over `full_history_bma` after switches (`74.57%` vs `65.17%`, `93.06%` flag rate) at a cost of **−2.41 pp [−4.75, −0.59]** on stable histories (`89.78%` vs `92.19%`, `19.44%` false-flag rate). Against `beta_changepoint`, overall accuracy was statistically indistinguishable (**+0.77 pp [−1.12, 2.65]**): BMA triggered fewer false alarms (`19.44%` vs `27.78%`, stable `89.78%` vs `86.18%`), while Beta caught more true switches (`98.61%` vs `93.06%`, switched `76.63%` vs `74.57%`).

## Worked standalone demo

Running `python -m tools.bma_predict` (seed `729999`, excluded from all study panels, true support `[2, 5, 10, 14]`, `15%` label flips):
- Initial 48 labels (`noisy_bool_bma`): **93.75%** accuracy, `eps_hat = 0.1954`, top group `[2, 5, 10, 14]`.
- After 24 `eig_full` queries (`3` repeats, `72` total labels): **100.00%** accuracy, `eps_hat = 0.0991`, top group `[2, 5, 10, 14]`.

## Verification, compute, and reproduction

- **Cold replay & determinism:** `tools.audit_bma` independently replayed 6 worlds with a pure-scalar cell log-likelihood check (`max_score_diff = 4.9e-09`, passed). Repeat audit produced byte-identical SHA-256 `68F1E7A43FF3E80F387AC2C7B73C548FA4ED57335A71AE571AF56CE92E119789` for [`DIA72.json`](../../Experiment%20Result/BALAH/DIA72.json).
- **Platform & code checks:** 12/12 Palantiri L10 & Gauntlet v4/IVIL v3 boot gates passed (`Nova72-20261231/platform/`), `native-audit` passed, `pytest -q tests/test_bma.py tests/test_nova.py tests/test_scout.py` passed (`38 passed in 9.98s`), and `ruff check` passed on all 6 new Python modules. `DIA-72` suite wall time: **661.74 s** (`11m10s`) on bounded single-threaded laptop CPU (`CUDA_VISIBLE_DEVICES=-1`, `OMP_NUM_THREADS=1`). Raw evidence lives outside Git in `../Nova72-20261231`.
- **Reproduce:**
  ```powershell
  python -m tools.study_bma ../Nova72-20261231 --part all
  python -m tools.audit_bma ../Nova72-20261231
  python -m tools.bma_figures
  python -m tools.bma_predict
  ```

## Next question (DIA-73)

Should we (a) make `eig_full_distinct` the default active acquisition mode for echo safety while adding a fast batched/NumPy-fused kernel for `noisy_bool_bma` and `eig_full`, and (b) test **higher-order / unknown-arity proposal distillation** so sparse retrieval closes the remaining −1.92 pp noisy parity gap and handles rules beyond order 4 (such as 6-input `major_pairs`) without misattributing model mismatch to label noise?
