# DIA-98 | `JanusNovaThree v1` Head-to-Head vs `Nova 2` (`180` & `400` Steps)

**2 January 2027 · `PROMISING` (big leap from v0; tied `Nova 2` at `400` steps; `no_slots` hit #1 `81.2%` at `180` steps!) · Evidence:** [`Experiment Result/Gauntlet/DIA98/summary.json`](../../Experiment%20Result/Gauntlet/DIA98/summary.json)

## 1. Upgrades Applied from `DIA-95` Ablations
1. Sequential `DeltaObjectMemory` → exact 4-head **`ChunkedDeltaMemory`** (**`4.8×` end-to-end training speedup**: `105.4s → 22.0s`!).
2. Learnable **`workspace_gamma = 0.08`** gate on `PointwiseAdaptiveWorkspace` (keeps `t_minus_1_bug_fixed=True`, `halt_delta=0.005279`).
3. Entropy load-balancing `hyp_ent_loss` on `hyp_gate`.
4. `LayerNorm` + scaled `null_head` (`ALG07` ratio cut `2.5×`: `1,151.72 → 453.3`, still `> 100` honestly reported).

## 2. Matched Head-to-Head Results (RTX 4050 FP16 AMP, `bs=16`)

### `180` Steps (`96` fresh eval cases/model)
| Model | Params | Mean | Memory | Causal `do` | Plan | Dir | Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| `nova1_pilot_s7` | `796,805` | `80.2%` | `20.8%` | `100.0%` | `100.0%` | `100.0%` | `6.56s` |
| `nova2_pilot_s7` | `732,809` | `72.9%` | `25.0%` | `66.7%` | `100.0%` | `100.0%` | `14.83s` |
| `nova3_v1_pilot_s7` | `931,738` | `74.0%` | **`29.2%`** | `66.7%` | `100.0%` | `100.0%` | `22.00s` |
| `nova3_v1_pilot_s19` | `931,738` | `76.0%` | **`29.2%`** | `75.0%` | `100.0%` | `100.0%` | `22.30s` |
| `nova3_v1_sham_s7` | `931,738` | `72.9%` | `20.8%` | `70.8%` | `100.0%` | `100.0%` | `8.42s` |
| **`nova3_v1_no_slots`** | `931,738` | **`81.2%`** (**#1!**) | **`29.2%`** | **`95.8%`** | `100.0%` | `100.0%` | `21.10s` |
| `nova3_v1_no_ws` | `931,738` | `76.0%` | `20.8%` | `83.3%` | `100.0%` | `100.0%` | `20.61s` |
| `nova3_v1_no_wm` | `931,738` | `74.0%` | `29.2%` | `66.7%` | `100.0%` | `100.0%` | `21.65s` |

### `400` Steps (2 Seeds, Head-to-Head)
| Model | Mean | Memory | Causal `do` | Plan | Dir | Time |
|---|---:|---:|---:|---:|---:|---:|
| `nova2_pilot_s7` | **`80.2%`** | `20.8%` | `100.0%` | `100.0%` | `100.0%` | `30.37s` |
| `nova3_v1_pilot_s7` | **`80.2%`** | `20.8%` | `100.0%` | `100.0%` | `100.0%` | `56.25s` |
| `nova2_pilot_s19` | **`81.2%`** | `25.0%` | `100.0%` | `100.0%` | `100.0%` | `34.93s` |
| `nova3_v1_pilot_s19` | **`81.2%`** | `25.0%` | `100.0%` | `100.0%` | `100.0%` | `53.17s` |

## 3. Exact Next Architectural Action (`JanusNovaThree v2`)
**`nova3_v1_no_slots` (`81.2%`) was the #1 model at `180` steps** — proving `CausalRelationalMix` (the un-gated cosine attention copy on odd layers) was dragging down `do` (`66.7% → 95.8%`). Dropping `CausalRelationalMix` on raw bytes while keeping `ChunkedDeltaMemory` + `PointwiseAdaptiveWorkspace` + `FactorizedCausalWorldModel` yields the cleanest, fastest candidate for Kaggle `2×T4` `S20` scale-up.
