# JANUS NOVA ONE — Final Model Lineage, Evaluation & Release Report (`DIA-91 .. DIA-98`)

**Model:** `JANUS NOVA ONE` (`v0.1` → **`v1.0`**) on branch `BALAH`  
**External Weights (outside Git):** `C:\Users\ankit\Downloads\An-Ra-the-new-AGI-1\JANUS_NOVA_ONE\weights\`  
**Standalone Release ZIP (outside Git):** `C:\Users\ankit\Downloads\An-Ra-the-new-AGI-1\JANUS_NOVA_ONE_RELEASE.zip`  
**Spec:** [JANUS_NOVA_ONE_SPEC.md](JANUS_NOVA_ONE_SPEC.md) · **Notebook:** [JANUS_NOVA_ONE_KAGGLE.ipynb](../../notebooks/JANUS_NOVA_ONE_KAGGLE.ipynb) · **Package:** [janus_nova_one/](../../janus_nova_one/)

## 1. Lineage Comparison: `DIA-90` → `v0.1` → `v1.0` (Cold-Checkpoint Independent Eval)

| Metric | `DIA-90` Proto | **`v0.1`** (`16,198p`) | **`v1.0`** (`35,046p`) | `v1.0 − v0.1` |
|---|---|---|---|---|
| Binary wide `D=24/32` (`24w`, `8%` noise) | `58.42%` *(MI16 bug)* | `78.91%` | **`80.90%`** | **`+1.99 pp`** (`+22.48` vs DIA-90!) |
| Binary `D=32` subset (`8w`, `8%` noise) | `n/a` | `72.66%` | **`78.65%`** | **`+5.99 pp`** |
| Null abstention `D=24/32` (`24w`) | `87.50%` | **`100.00%`** | **`100.00%`** | `0.00 pp` |
| Null memory poison rate (`24w`) | `n/a` | **`0.00%`** | **`0.00%`** | `0.00 pp` |
| Continual recall after 6 distractors (`16` noisy rows) | `n/a` | **`100.00%`** | **`100.00%`** | `0.00 pp` |
| Neural router unseen regime acc (`36w`) | `n/a` | **`100.00%`** | **`100.00%`** | `0.00 pp` |
| Non-binary `continuous_poly` (`12w`) | `n/a` | `87.61` | **`87.77`** | `+0.16` |
| Non-binary `physics_1d` (`12w`) | `n/a` | `97.01` | **`97.20`** | `+0.19` |
| Non-binary `mod_arithmetic` (`12w`, permuted) | `100.00%` | **`100.00%`** | **`100.00%`** | `0.00` |
| Non-binary `seq_extrapolation` (`12w`) | `24.01` *(DIA-88)* | `14.93` | **`26.87`** | **`+11.94 pts`** |
| Temporal `key_door` planning (`12w`, online VI) | `91.67%` | **`91.67%`** | **`91.67%`** | `0.00 pp` |
| Switching dynamics post-switch 1-step MSE | `0.06486` | **`0.05758`** | **`0.05758`** | `0.00000` |
| Cold replay max diff | `< 1e-4` | **`0.0`** | **`0.0`** | exact |
| GAUNTLET Stage 2 `ADAPTER_ERROR` | `0` | **`0`** | **`0`** | clean |

## 2. RTX 4050 Training Provenance & Checkpoint Hashes

- **`v0.1` (`janus_nova_one_v0_1.pt`, `73,517` bytes):** `1,200` episodes × `18` epochs = `21,600` steps on `cuda` (`148.27 s`, peak VRAM **`20.74 MB`**, end temp **`52.0°C`**), loss `0.771 → 0.506`, train regime `99.75%`, train null `91.42%`.
  - File SHA-256: `349b51f35ede4a0d429c4339d93d01c6666fd19ca10142bbcb31137c32e909ff`
  - Weights SHA-256: `fbed32d75656357c8fdd004abe07bf9cb212549cb301769949ec0e7022f95c9e`
- **`v1.0` (`janus_nova_one_v1_0.pt`, `148,909` bytes):** `2,000` episodes × `20` epochs = `40,000` steps on `cuda` (`203.94 s`, peak VRAM **`23.19 MB`**, end temp **`51.0°C`**), loss `0.807 → 0.502`, train regime `99.95%`, train null `90.15%`.
  - File SHA-256: `ad4d18be84ad8d9558f5d2d88e31da5d5efc5c09e44459346e95c135399a0423`
  - Weights SHA-256: `e64d13d6ecc3ed36a7d320391601044222357755d146a4e5df77cb5d9ea1a6ac`

## 3. What Changed Between `v0.1` and `v1.0` (`DIA-96`)

1. **Nested 3-fold CV basis selection** (`lin` vs `lin_quad` vs `full` polynomial/bilinear) in `solve_unified_continuous` — nearly doubled `seq_extrapolation` (`14.93 → 26.87`, `+11.94 pts`) without hurting `continuous_poly` or `physics_1d`.
2. **Full-`D` `RANSAC-GF(2)` budget doubled** (`128 → 256` trials) + **`UnifiedNeuralRouter` scaled** (`hidden_dim 64 → 96`, `16K → 35K` params) — lifted `D=32` noisy parity by **`+5.99 pp`** (`72.66% → 78.65%`).

## 4. Honest Limitations & What `JANUS NOVA TWO` Needs Next

1. **Not AGI:** Scores reflect structured tabular, binary/algebraic, continuous dynamics, and finite-state MDP benchmarks — **not** open-domain language, vision, or arbitrary real-world agency.
2. **Separation of priors vs learning:** `RANSAC-GF(2)`, ambient-width BMA, modular periodicity verification, polynomial bases, and Bellman VI are **explicit programmer-supplied mathematical inductive biases**. The PyTorch neural component (`35,046` params) genuinely learns variable-width routing, wire salience, and null-vs-structure confidence from scratch on RTX 4050.
3. **`seq_extrapolation` (`26.87`)** remains limited on chaotic clipped nonlinear recurrences; integrating a multi-step neural/SSM predictor trained on real trajectories is the top target for `JANUS NOVA TWO`.
4. **Pure `D > 60` binary inputs** fall back from full-`D` `RANSAC-GF(2)` to `MI16`/neural-ranked subspace selection.
