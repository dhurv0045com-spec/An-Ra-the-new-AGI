# Janus Nova | Breaking the $2^{64}$ wall via Neuro-Bayesian self-distillation & `WideSkillBank`

**DIA-78 · 1 January 2027 · Development study · HOLD**

Without using a **single oracle wire label** anywhere during training or recursive self-distillation, a `244,898`-parameter permutation-equivariant Neural Scout (`NovaScoutV2`, trained on the RTX 4050 GPU in **`188.2 s`**, **`45.6 MB`** peak VRAM, `50°C`) shattered the exact-table $D=16$ ceiling — scaling System-2 exact Bayesian inference **zero-shot to `D = 32` ($4.29 \times 10^9$ states)** and **`D = 64` ($1.84 \times 10^{19}$ states)**:

- **`D = 32` (`DIA-78A`, 72 fresh 15%-noisy worlds):** `neuro_g1_active` hit **`83.25%` (`40.28%` perfect, `86.78%` top-16 wire recall)** and `neuro_g0_active` beat `mi16_active` by **`+19.05 pp [14.30, 23.76]`** (**10× more exact solves!**) and `random16_bma` by **`+22.18 pp [17.58, 26.74]`**. **Zero-marginal `parity3` hit `100.00%` (`100%` perfect, `100%` wire recall, Brier `0.00006`)!**
- **`D = 64` ZERO-SHOT (`DIA-78B`, $1.84 \times 10^{19}$ states, 72 fresh 15%-noisy worlds):** `neuro_g0_matched_active` hit **`77.47%` (`30.56%` perfect, `74.79%` wire recall)** and `neuro_g1_active` beat `mi16_active` by **`+16.17 pp [11.15, 20.96]`** (**19× more exact solves!**). **Zero-marginal `parity3` at $2^{64}$ states hit `100.00%` (`100%` perfect, `100%` wire recall, Brier `0.00014`)**, and `xor_pair_and` hit **`90.36%` (`58.3%` perfect, `95.8%` wire recall)**!
- **`D = 64` Continual `WideSkillBank` (`DIA-78C`, 24 paired streams, matched `16+16` schedules):** Achieved **EXACT `0.00%` (`0/24`) novel `A→B→C` false recalls and `0.00 pp [0.00, 0.00]` negative transfer** (vs naive ablation: `8.33%` false recalls, **`−1.63 pp`**), while lifting returning `A→B→A` accuracy **`+11.91 pp [4.82, 19.99]`** at `N=32` and **`+6.58 pp [0.91, 13.22]`** at `N=64` (`100.00%` on returning `parity3`, `0.0%` rollback!).
- **Major scientific catch (`c4` post-selection inference bias):** Pure `Bernoulli(0.5)` noise passed mean accuracy (`49.65%` at `D=32`, `50.89%` at `D=64`), **but `w_null` collapsed from `0.78` (`random16`) to `0.25` (`scout-16`) at `D=64`!** Selecting the top-16 correlated wires out of `comb(64, 3) = 41,664` pure-noise triples creates classical **double-dipping bias** in downstream System-2 `meta_hierarchical_bma`, which assumes it received 16 un-selected wires. Fixing this requires a post-selection width penalty or sample-splitting confirmation (DIA-79).

**Decision: HOLD** under the strict pre-registered 4-criterion bar in [DIA78_PLAN.md](DIA78_PLAN.md) (`0/4` criteria passed; no post-hoc changes). **`DIA-74`'s `hbma_v2` remains the adopted $D=16$ default; `NovaScoutV2 + WideSkillBank` is the leading wide-world research frontier.**

| Criterion | Result | Observed vs Bar |
|---|---|---|
| `c1_d32_breakthrough` | **FAIL** | `g0 − mi16` **`+19.05 pp [14.30, 23.76]`** (PASS `> +10`) and wire recall **`85.62%`** (PASS `>= 85%`); missed `g0 − random16` lower CI by `2.42 pp` (`+17.58` vs `> +20.0`). |
| `c2_d64_zeroshot_scale` | **FAIL** | `g1 − mi16` (`+11.15 pp` vs `> +15.0` CI), `g1 − g1_passive` (`−0.67 pp` vs `> +2.0`), `g1` mean acc (`76.76%` vs `>= 80%`); **self-distillation non-regression FAILED** (`g1 − g0m = −0.72 pp`, lower 95% CI `−2.91 pp < −1.5 pp` bar; erratum 2027-01-01: earlier prose mistakenly checked the mean instead of the registered lower CI bound; `DIA78.json` & `HOLD` verdict were already unaffected). |
| `c3_d64_continual_skillbank` | **FAIL** | **Novel `0.00%` false recall & `0.00 pp [0.00, 0.00]` PASSED!** Returning gains large (`+11.91 pp [4.82, 19.99]` at 32, `+6.58 pp [0.91, 13.22]` at 64); missed lower CIs vs strict `+10` / `+8` bars. |
| `c4_integrity_and_gauntlet` | **FAIL** | Acc (`49.65%`, `50.89%`), 9-world `.pt` replay (`4.34e−06`), Stage 2 (`0 ADAPTER_ERROR`), and byte-identical audit SHA-256 PASSED; missed **`abstain_at_50`** (`51.39%`, `12.50%` vs `>= 80%`) and Brier (`0.281`, `0.291`) due to **double-dipping post-selection bias**! |

[Plan](DIA78_PLAN.md) · [Audited metrics](../../Experiment%20Result/BALAH/DIA78.json) · [Implementation](../../experiments/nova/neuro_bma.py) · [Trainer](../../tools/train_neuro_bma.py) · [Demo CLI](../../tools/neuro_bma_predict.py) · [Grand Synthesis](JANUS_NOVA_SINGULARITY_SYNTHESIS.md)

## Training & RTX 4050 GPU Telemetry

- **Zero oracle wire labels:** `600` `D=16` worlds (`480` structured + `120` fair `Bernoulli(0.5)`) labeled strictly by exact System-2 causal bit-flip sensitivity (`extract_system2_support`, `107.4 s`).
- **`NovaScoutV2-G0`:** `244,898` params, `35` epochs on RTX 4050 CUDA → `val_loss = 0.6315`, **`D=16` held-out top-8 System-2 recall = `93.6%`**.
- **Recursive self-distillation (`D=32`):** Ran `G0` on `300` unlabeled `D=32` worlds → retained **`202 / 300`** (`188` structured, `14` null; **`86.72%`** zero-shot `G0` top-16 true-wire recall, `57.85 s`).
- **Matched fine-tuning:** `scout_g1` (mixed `D=16` + verified `D=32`, `320` updates, `val_loss = 0.6264`) vs `scout_g0_matched` (`D=16` only, `320` updates, `val_loss = 0.6128`).
- **GPU safety:** Peak VRAM **`45.6 MB`** (`0.7%` of `6,141 MB`), temp **`45°C → 50°C`**, total training + self-distillation wall time **`188.2 s`**.

## DIA-78A | `D = 32` ($4.29 \times 10^9$ states, 72 fresh 15%-noisy worlds)

![DIA-78A D=32 breakthrough](DIA78_D32_BREAKTHROUGH.svg)

| Arm | All-72 Acc | Perfect | Brier | Wire Recall | `parity3` | `major_pairs` | `xor_pair_and` | `novel` | `cascade` | `unseen_gated6` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `random16_bma` | 60.74% | 1.39% | 0.2327 | 52.08% | 56.25% | 53.13% | 73.96% | 63.93% | 55.47% | 61.72% |
| `mi16_passive` | 64.87% | 2.78% | 0.2184 | 60.05% | 58.85% | 56.25% | 72.92% | 68.88% | 69.79% | 62.50% |
| `mi16_active` | 63.87% | 4.17% | 0.2228 | 54.61% | 55.34% | 51.95% | 71.09% | 75.13% | 68.62% | 61.07% |
| `neuro_g0_passive` | 79.93% | 25.00% | 0.1420 | 84.31% | 97.40% | 69.01% | 81.25% | 85.81% | 73.05% | **73.05%** |
| `neuro_g0_active` | 82.92% | **40.28%** | 0.1201 | 85.62% | **100.00%** | 79.56% | 85.42% | **89.32%** | **76.82%** | 66.41% |
| **`neuro_g1_active`** | **83.25%** | **40.28%** | **0.1155** | **86.78%** | **100.00%** | **83.46%** | **88.15%** | 88.02% | 72.92% | 66.93% |

On `D=32`, recursive `Gen-1` slightly outperformed `Gen-0` on overall accuracy (`+0.33 pp`), Brier (`0.1155` vs `0.1201`), and wire recall (`86.78%` vs `85.62%`), lifting `major_pairs` (`+3.9 pp`) and `xor_pair_and` (`+2.7 pp`).

## DIA-78B | ZERO-SHOT `D = 64` ($1.84 \times 10^{19}$ states, 72 fresh 15%-noisy worlds)

![DIA-78B D=64 zero-shot scaling](DIA78_D64_ZEROSHOT_RECURSIVE.svg)

| Arm | All-72 Acc | Perfect | Brier | Wire Recall | `parity3` | `major_pairs` | `xor_pair_and` | `novel` | `cascade` | `unseen_gated6` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `random16_bma` | 59.72% | 2.78% | 0.2295 | 23.61% | 54.17% | 49.09% | 75.78% | 64.19% | 50.91% | 64.19% |
| `mi16_passive` | 60.50% | 0.00% | 0.2392 | 35.83% | 50.00% | 50.52% | 71.48% | 68.23% | 61.59% | 61.20% |
| `mi16_active` | 60.59% | 1.39% | 0.2605 | 32.04% | 51.43% | 55.47% | 69.14% | 66.15% | 60.94% | 60.42% |
| `neuro_g1_passive` | 77.43% | 20.83% | 0.1578 | 70.83% | 98.18% | 67.97% | 78.65% | **85.42%** | **70.44%** | 63.93% |
| **`neuro_g0_matched_active`** | **77.47%** | **30.56%** | **0.1565** | **74.79%** | **100.00%** | **74.35%** | **90.36%** | 75.91% | 59.38% | **64.84%** |
| `neuro_g1_active` | 76.76% | 26.39% | 0.1624 | 71.04% | **100.00%** | 68.49% | 88.41% | 76.30% | 64.58% | 62.76% |

Notice why `neuro_g0_matched_active` edged `neuro_g1_active` slightly (`+0.72 pp`, CI spans zero) at `D=64`: self-distilling on `D=32` retained only `14` null worlds vs `188` structured worlds, making `G1` slightly narrower without beating the `D=16` equivariant generalization of `G0-matched` on unseen width `D=64`. Also note that **active lifting** lifted exact solves (`20.8% → 30.6%` perfect) and `xor_pair_and` (`78.6% → 90.4%`), while random non-subspace noise bits slightly hurt `novel`/`cascade` (`85.4% → 76.3%`).

## DIA-78C | Continual `WideSkillBank` in `D = 64` (24 paired streams, matched `16+16` schedules)

![DIA-78C D=64 WideSkillBank](DIA78_D64_WIDE_SKILLBANK.svg)

| Condition | `fresh_neuro_passive32` | `wide_skillbank_passive32` (rec%) | `fresh_neuro_active64` | `naive_wide_active64` (rec%) | **`wide_skillbank_active64`** (rec%, late%, rb%) |
|---|---:|---:|---:|---:|---:|
| **Returning `A→B→A` (24)** | 58.46% (0.0%) | **70.38%** (37.5%, 20.8% perf) | 70.12% (16.7%) | 74.41% (37.5%, 29.2%) | **76.69%** (**50.0%**, **12.5%**, **0.0%**, **33.3%** perf) |
| **Novel `A→B→C` (24)** | 54.23% (0.0%) | **54.23%** (**0.00%**) | **69.27%** (16.7%) | 67.64% (**8.33%**, **−1.63 pp**) | **69.27%** (**0.00%**, **0.00%**, **0.00%**, **0.00 pp**) |

Using the **exact same `16+16` chunk schedule** eliminated DIA-77C's random-seed trajectory artifact completely: on novel `A→B→C` streams inside $1.84 \times 10^{19}$ states, `WideSkillBank` produced **`0.00%` false recalls and EXACT `0.00 pp [0.00, 0.00]` interference** — while delivering **`100.00%` returning accuracy on `parity3`** (`+10.16 pp`) and **`+14.06 pp` on `xor_pair_and`**!

## Standalone $2^{64}$ Demo & Verification

- `python -m tools.neuro_bma_predict ../Nova78-20261231` (excluded seeds `929991..929994`):
  - Zero-shot `D=64` `parity3` (`true_wires = [11, 23, 61]`): **`100.0%` wire recall, `95.31%` accuracy**.
  - Novel `D=64` `xor_pair_and`: cleanly un-pooled (`recalled = False`, `76.56%` accuracy).
  - Returning `D=64` `major_pairs`: missed recall (`recalled = False`, `46.88%` accuracy — honest single-seed miss matching `33.3%` `major_pairs` recall rate).
- **Cold replay & determinism:** 9 worlds replayed reloading `.pt` checkpoints (`max_score_diff = 4.34e−06`, PASS). Repeat audit SHA-256: **`53D513FE629BF1DD3B645A288DD600992B805B5F6EE0D05A9706D6DE071F4964`** (byte-identical).
- **Platform & compute:** 13/13 Palantiri L10 & Gauntlet v4/IVIL v3 boot gates + `native-audit` passed (`Nova78-20261231/platform/`). Study wall time: **`730.25 s`** (12m10s); training: **`188.2 s`**. Stage 2: `PASS: 1, FAIL: 1, NOT_APPLICABLE: 2, ADAPTER_ERROR: 0`. Raw receipts & `.pt` weights stay outside Git in `../Nova78-20261231`.
- **Next frontier (DIA-79):** Fix the **post-selection inference bias** (`bernoulli64` `w_null` collapse from `0.78 → 0.25`) by applying an exact **width-adjusted prior penalty** (`+log(comb(D, k) / comb(16, k))`) or **split-sample System-2 verification** (`N/2` scout, `N/2` unbiased `calibrated_meta_bma`), plus balancing `null` worlds inside the `D=32` recursive self-distillation buffer.
