# Xavier 7 (~21.9M) vs Xavier 5 (~22.1M) — Palantiri Level-8 & GAUNTLET v4.0 Campaign

> **Status:** `OWNER_RUN_01_COMPLETED_WITH_CURATED_REPORT` — See [**`OWNER_RUN_01.md`**](OWNER_RUN_01.md) and [`owner_run_01_summary.json`](owner_run_01_summary.json) for full verified `2× Tesla T4` results (`917.8s`, `25/25` manifest SHA-256 verified, `0` mismatches).
> Two honest observatory defects (`I02` serial/batch parity on `cold_eval_x7` and `OBL_H6` `confirmed_job_ids` bookkeeping keeping `scientifically_complete = false`) are documented in `OWNER_RUN_01.md`.

## 1. Why Xavier 7 (Architectural Upgrades vs Xavier 5 & Xavier 6)

| Component | Xavier 5 | Xavier 6 | **Xavier 7** |
|---|---|---|---|
| **Backbone structure** | Plain `TransformerEncoderLayer` × 7, **duplicated** (`44.17M` total params: core + stream copy) | Shared `22.09M` core + external forward-hook adapters | **Unified single backbone (`21.93M` total params, `-50.34%` parameter memory vs X5!)** |
| **Core trainable params** | `22,086,149` | `22,086,149` + hook adapters | **`21,932,670`** (`0.99305×` match to X5) |
| **In-block state transport** | None | None | **Native `ContractiveStateScan` (`HexBlock-v8`, `M-THM-06`)**: parallel $O(\log T)$ associative prefix scan, strict contraction $0 < a_t < 1$, compact near-zero residual gate |
| **Attention & FFN** | LayerNorm + MHA + GELU | LayerNorm + MHA + GELU | **RMSNorm + QK-Norm Attention + SwiGLU FFN** (Theorem V10-4 multiplicative separability) |
| **Continual protection** | Dual backbone freeze | Pre-step $Q_1$ grad projection | **`SubspaceLinearV7` (`CSB-GSNP v2`, `M-THM-09`)**: **post-preconditioning** full-width nullspace update projection + **automatic asymmetric-init SFPE** (`M-THM-07`, exact `0.0` logit drift!) |
| **Sensor drift recovery** | Offline noise only | Offline adapter only (`7.2%` zero-shot on `gain_crosstalk`) | **`OnlineSensorCalibrator` (per-batch drift-gated ZCA whitening, zero dead params) + vectorized `Viterbi-HMM` temporal decoding** |
| **Unfamiliar world dynamics** | Sparse Boolean effects (`estimate`) | Walsh-Fourier FISTA + GELU MLP | **`HuberWalshResidualDynamics`**: IRLS Huber-robust Walsh-Fourier FISTA + Action-conditioned FiLM residual MLP |
| **Long-term memory** | `LIMIT=16` | `CAPACITY=64` | **`Tracker7` (`CAPACITY=96`) + Projective Delta-Tombstones (`M-THM-13`, `0` ghost leaks)** + **Active EIG exploration** (`Curator v3`) |
| **Metacognition / VoC** | Confidence heuristic (`decide`) | Inherited | **Detached `FactoredVoCHead`** (`{ANSWER, QUERY, ABSTAIN, REPAIR}` with real paid query execution) |
| **Optimizer** | AdamW | AdamW | **`HexCoreMuonV4Torch`** (decoupled quintic Newton-Schulz + exact Weyl spectral cap `state<=1.0, attn<=2.0, ffn<=3.0` + un-starved gate AdamW) vs matched `AdamW` control |

## 2. Six Diverse Scientific Experiences (`research/green/xavier7_experiences.py`)

1. **`exp1_matched_20m_training_arena`**: Exposure-matched `~22M` training (`stream_sha256` verified!) across `Xavier5 (AdamW)`, `Xavier7 (HexCoreMuonV4Torch)`, and `Xavier7 (AdamW control)`. Full mode: 3 paired seeds × 320 steps × batch 48 + 1,024-example evals.
2. **`exp2_online_sensor_drift_adaptation`**: 6 unseen sensor shifts (`mild_crosstalk`, `gain_crosstalk`, `sign_shear`, `channel_dropout`, `gradual_random_walk`, `adversarial_polarity_flip`) × 5 arms (`x5_frozen`, `x7_frozen`, `x7_naive_online`, `x7_replay_only`, `x7_consolidated`) + Viterbi lift + SFPE exact `0.0` drift audit.
3. **`exp3_paid_active_voi_counterfactual`**: Zero-overlap SHA-256 OOD-firewalled counterfactual pairs (`Q<->A`, `Q<->Ab`, `A<->Ab`) with real paid `QUERY` execution comparing `xavier7_voc`, `xavier5_confidence`, `fixed_answer`, `always_query`, and `exact_voi_oracle`.
4. **`exp4_unfamiliar_dynamics_and_eig`**: 8 non-sparse 8-bit rule families (5 dev: `xor_parity`, `majority_3bit`, `coupled_swap_copy`, `modular_add_carry`, `bit_permutation_cipher`; 3 strictly held-out: `nibble_rotate_add`, `cellular_automaton_rule30`, `feistel_round`) + `Active EIG` vs `Random` exploration sample efficiency.
5. **`exp5_long_horizon_tombstone_and_compositional`**: 64-phase continual stream (52 distinct worlds + 12 delayed returns + 4 explicit revocations/tombstones) measuring late-world acquisition, returns, refusals, and `0.0%` ghost leak, plus compositional planning at depths `2..12`.
6. **`exp6_palantiri_causal_ablations`**: SHA-256 weight-custody frozen-model interventions (`disable_state_scan`, `disable_subspace_adapters`, `disable_whitening`) + sealed `ConfirmLock` cold-rescored held-out confirmation.

## 3. Observatory Integration (Palantiri Level 8 + GAUNTLET v4.0)

- **Palantiri Level-8 (`anra_v5.palantiri`):** `run_level8_scientific_shield_suite()` (`10/10` passed), positive/corrupt/abstain scorer canaries (`1.0 / 0.0 / 0.0`), `ScientificObligationLedger` (6 preregistered obligations), `ConfirmLock` sealed cold-rescored confirmation, `exact_mcnemar_test`, `bootstrap_paired_families`, `holm_bonferroni_adjust`, and SHA-256 weight immutability checks.
- **GAUNTLET v4.0 (`GauntletBridge`):** `Stage 0` (`fail_fast=True`, `PASS: 7, FAIL: 0, ADAPTER_ERROR: 0` on both X5 and X7), `Stage 1` hot-VRAM checkpoints (`PASS: 4, FAIL: 0, ADAPTER_ERROR: 0` on all 5 arms), `Stage 2` campaign scorecard (`ADAPTER_ERROR: 0`), and `xavier7_handoff.zip` universal bundle + cold-rescore evaluation (`ADAPTER_ERROR: 0`; `PASS: 3, FAIL: 1` on the undertrained 10-step `tiny` canary checkpoint — to be re-measured on the trained 22M Kaggle checkpoint).

## 4. Local Quick-Qualification Receipts (`Experiment Result/Xavier7/qualification.json`)

Hardware note: executed strictly on `tiny` (`~105K` param) scale (`7.6s` wall time after solid `tar.xz` + `base85` repack) inside a **100% isolated temporary directory** unpacked from `notebooks/XAVIER7_KAGGLE_T4X2.ipynb` (`885,825` bytes / `865 KB`, **202 SHA-256-verified bundled files**), respecting local laptop limits (`15.32 GB` RAM / 40W RTX 4050 6 GB).

- **20M Parameter Audit (exact CPU instantiation):**
  - `Xavier 5` core trainable: `22,086,149` (dual backbone: `44,172,298`)
  - `Xavier 7` single unified backbone trainable: **`21,932,670`** (total: **`21,934,538`**, **`-50.34%`** memory reduction!)
- **Exp 1 (10-step `tiny` canary, identical stream):** `xavier5_adamw` pilot `35.9%` / stress `32.8%` vs `xavier7_adamw` pilot **`75.0%`** / stress **`53.1%`**, `xavier7_muonv4` pilot `39.1%` / moderate `46.9%` (`32` Weyl checks, `4` projections).
- **Exp 2 (`gain_crosstalk`, zero labels, drift-gated ZCA whitening):** `xavier5_frozen` `2.08%`, `xavier7_frozen` `0.0%`, `xavier7_naive_online` `0.0%` (`86.67%` archive retention), `xavier7_replay_only` `0.0%` (`93.33%` archive retention), **`xavier7_consolidated` `37.5% -> 39.58%` (`100.0%` exact archive retention!)**.
- **Exp 2 SFPE drift check:** **`0.0`** exact max logit drift after asymmetric-init expansion (`+16` rank).
- **Exp 3 (24 zero-overlap OOD counterfactual pairs):** `xavier7_voc` **`24/24` (`100.0%`, utility `0.54556`, matching oracle)** vs `xavier5_confidence` `0/24` (`0.0%`, utility `0.39352`).
- **Exp 4 (quick dynamics):** `xor_parity` X5 `50.0%` vs X7 **`100.0%`**; held-out `nibble_rotate_add` X5 `20.8%` vs X7 **`42.4%`**; held-out `feistel_round` X5 `2.5%` vs X7 **`64.6%`**.
- **Exp 5 (quick memory/planning):** X7 `tombstones=2`, **`ghost_leaks=0`**; compositional planning `depth_2=4/4`, `depth_4=4/4`, `depth_8=4/4`.
- **Exp 6 (SHA-256 frozen causal ablations):** baseline `39.58%` -> `disable_state_scan` `18.75%` (**`-20.83 pp`**, `max_logit_delta=1.1196`), `disable_subspace_adapters` `35.42%` (**`-4.17 pp`**); pre/post weight SHA-256 identical.
- **Sealed confirmation (`tiny`, `64` examples):** `xavier5_gain_crosstalk_acc = 0.0%` vs `xavier7_gain_crosstalk_acc = 46.88%` (`cold_rescore_verified=true`, `weights_immutable_verified=true`).
- **Unit tests:** `39/39` passed across `tests.test_xavier` .. `tests.test_xavier7` (`8/8` in `test_xavier7.py` in `3.02s`).

## 5. How to Run the Full 8-Hour Dual-T4 Kaggle Campaign

1. Upload [`notebooks/XAVIER7_KAGGLE_T4X2.ipynb`](../../notebooks/XAVIER7_KAGGLE_T4X2.ipynb) (also copied to `C:\Users\ankit\Downloads\XAVIER7_KAGGLE_T4X2.ipynb`) to Kaggle.
2. Select **Accelerator: GPU T4 × 2** (Internet can be **OFF** — all 202 files are embedded and SHA-256 verified offline!).
3. Click **Save & Run All** (~450 min budget max; produces `/kaggle/working/xavier7_kaggle_t4x2_results.zip` with `MANIFEST_SHA256.json`).
