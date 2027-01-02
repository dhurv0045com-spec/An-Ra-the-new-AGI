# DIA-99 — `JanusNovaThree v2` (`ALG07 < 100`), Silent Curriculum Bug Discovery & Counterfactual Stress Showdown

**Date:** 2027-01-02 | **Device:** RTX 4050 Laptop GPU (`cuda:0`, `OMP_NUM_THREADS=1`) | **Branch:** `BALAH`

## 1. Architectural Upgrades (`JanusNovaThree v2`)

Directly driven by `DIA-98` ablations and gradient diagnostics:
1. **Removed `CausalRelationalMix`** on odd layers (`pilot`: `931,738 → 866,073` params; odd layers are now clean RoPE `CausalSelfAttention` + `SwiGLU`).
2. **Xavier-initialized `null_head` MLP** (`null_head[1]` & `null_head[3]`), eliminating the `std=0.02` double attenuation that caused `ALG07 = 453.3` on fresh `v1`.
3. **Aligned `s20` tier** (`d_model=448, n_heads=7, n_layers=7, ffn_dim=1152`, **`head_dim=64`** Tensor-Core friendly): **`20,948,523` params**.

### Live Structural Diagnostics (`pilot`, fresh init, `cuda:0`)
- `max_future_leak`: **`0.0`**
- `t_minus_1_bug_fixed`: **`True`** (`halt_delta_on_scored_0_to_T_minus_2 = 0.008816`)
- `batch_serial_max_diff`: **`3e-07`**
- **`alg07_magnitude_ratio`**: **`11.266`** (**`PASS < 100.0`**; `5.068` on seed `23` and `14.771` on another unseeded init — down from `20,478×` Nova 2 S100 → `1,151.7` v0 → `453.3` v1 → **`5.1–14.8` v2**!)
- `weights_restored_exact`: **`True`** (`zero_delta_memory=0.10825`, `zero_adaptive_depth=0.01909`, `mute=0.10825`)

## 2. Critical Scientific Catch — Silent `fair_null_abstain` Fallback in `DIA-95`/`DIA-98`

While sanity-checking an initial `0.0%` Test B result, we discovered that `tools/run_dia95.py` (reused by `DIA-98` and the first `DIA-99` pass) AND `tools/build_nova3_notebook.py` passed invalid pillar names:
- `"key_door_plan"` and `"direction_pred"` do **not** exist in `janus_nova_two/curriculum.py` (the real names are `"temporal_pomdp_plan"` and `"chaotic_seq_physics"`).
- `make_example(...)` silently fell through to `else: # fair_null_abstain`, turning **50%** of `DIA-95`, `DIA-98`, and the initial `DIA-99` Test A into trivial `always ABSTAIN = 100.0%` examples!

**Fix applied:** `tools/run_dia99.py` and `tools/build_nova3_notebook.py` now use `REAL_PILLARS = ("long_range_assoc_recall", "causal_do_abstain", "temporal_pomdp_plan", "chaotic_seq_physics")` with hard `assert p in PILLARS_PHASE1` guards (historical `DIA-95`/`DIA-98` files are preserved untouched for auditability). Note: all earlier `DIA-95`/`DIA-98` `mean_acc` numbers should be read as inflated by ~15pp from that 50% `fair_null_abstain` mix.

## 3. Corrected `REAL_PILLARS` Test A (RTX 4050, `bs=16`, 24 eval examples/pillar)

| Steps | Model | Params | Mean | `mem` | `do` | `plan` | `phys` | Time |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `180` | `nova1_pilot_s7` | `796,805` | `62.5%` | `12.5%` | `87.5%` | `75.0%` | `75.0%` | `5.56s` |
| `180` | `nova2_pilot_s7` | `732,809` | `63.5%` | `12.5%` | `95.8%` | `75.0%` | `70.8%` | `13.47s` |
| `180` | `nova3_v2_pilot_s7` | `866,073` | `58.3%` | `12.5%` | `62.5%` | `75.0%` | `83.3%` | `21.08s` |
| `180` | `nova3_v2_pilot_s19` | `866,073` | `56.2%` | `29.2%` | `62.5%` | `75.0%` | `58.3%` | `20.22s` |
| `180` | `nova3_v2_sham_s7` | `866,073` | `54.2%` | `12.5%` | `70.8%` | `75.0%` | `58.3%` | `7.67s` |
| `180` | `nova3_v2_no_mem` | `866,073` | **`64.6%`** | `20.8%` | `87.5%` | `75.0%` | `75.0%` | `6.34s` |
| `180` | `nova3_v2_no_ws` | `866,073` | `57.3%` | `12.5%` | `62.5%` | `75.0%` | `79.2%` | `21.34s` |
| `180` | `nova3_v2_no_wm` | `866,073` | `54.2%` | `12.5%` | `62.5%` | `75.0%` | `66.7%` | `20.97s` |
| `400` | `nova2_pilot_s7` | `732,809` | `71.9%` | `29.2%` | `87.5%` | `75.0%` | `95.8%` | `30.37s` |
| `400` | `nova2_pilot_s19` | `732,809` | `68.8%` | `29.2%` | `87.5%` | `75.0%` | `83.3%` | `30.19s` |
| `400` | `nova3_v2_pilot_s7` | `866,073` | `61.5%` | `12.5%` | `75.0%` | `75.0%` | `83.3%` | `47.56s` |
| `400` | **`nova3_v2_pilot_s19`** | `866,073` | **`72.9%`** | `25.0%` | **`100.0%`** | `75.0%` | `91.7%` | `46.99s` |

2-seed `400`-step mean: `nova2_pilot` **`70.31%`** vs `nova3_v2_pilot` **`67.19%`**. Removing `wm_loss` (`-4.1pp`) or `workspace` (`-1.0pp`) hurt `nova3_v2` at `180` steps, and `nova3_v2_pilot_s19` reached the highest single score (`72.9%`, `do=100.0%`), where `tools/nova3_inspector.py` confirmed live causal dependence (`zero_delta_memory` flipped `"A" → "ABSTAIN"`, `max_delta=6.54278`; `zero_adaptive_depth` `max_delta=1.2702`; diverse hypothesis weights `[0.3518, 0.0421, 0.4959, 0.1101]`).

## 4. Test B — Anti-Shortcut Counterfactual Stress Panel (`400` steps, cold paired)

| Model | Std Mean | `cf_pair` Mean | `cf_plan_reordered` (pair / single) | `cf_distant_overwrite` (pair / single) | `cf_renamed_overwrite` (pair / single) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `nova2_pilot_s7` | `68.8%` | `0.0%` | `0.0%` / `50.0%` | `0.0%` / `20.8%` | `0.0%` / `31.2%` |
| `nova2_pilot_s19` | `63.5%` | `1.4%` | `4.2%` / `52.1%` | `0.0%` / `18.8%` | `0.0%` / `31.2%` |
| `nova3_v2_pilot_s7` | `56.2%` | `0.0%` | `0.0%` / `50.0%` | `0.0%` / `27.1%` | `0.0%` / `29.2%` |
| `nova3_v2_pilot_s19` | `69.8%` | `0.0%` | `0.0%` / `50.0%` | `0.0%` / `18.8%` | `0.0%` / `31.2%` |

**Key takeaway:** Both `Nova 2` (`0.69%`) and `Nova 3 v2` (`0.0%`) collapse to single-label/chance shortcuts on paired counterfactual edits at pilot budget (`50%` single / `0%` paired on reordered planning; `~25%` chance single / `0%` paired on distant & renamed overwrites). Flat byte-LM backbones alone do not solve paired relational generalization at this scale — validating our parallel relational-bottleneck research track (`LevelB2_SharpBinding` seed 7: `93.3%` paired).

## 5. Artifacts & Verdict

- **Verdict:** **`PROMOTE` `v2` structural/gradient fixes (`ALG07 = 11.27 PASS`, `20.95M` `s20` spec, real-pillar notebook guard)**; **`HOLD`** declaring `Nova 3 v2` superior to `Nova 2` on pilot (`67.2%` vs `70.3%` 2-seed mean; both `~0%` on paired counterfactual stress). Next scale test belongs on Kaggle `2×T4` (`S20`).
- Curated evidence: `Experiment Result/Gauntlet/DIA99/summary.json`.
- External checkpoint (outside Git): `C:\Users\ankit\Downloads\An-Ra-the-new-AGI-1\JanusNova3-Work\nova3_v2_pilot_best.pt`.
