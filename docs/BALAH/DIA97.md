# DIA-97 | Chunked Parallel Gated DeltaNet (`7.16×` Faster) & Factorized Causal World Model

**2 January 2027 · `PROMOTE` `ChunkedDeltaMemory` & `FactorizedCausalWorldModel` · Evidence:** [`Experiment Result/Gauntlet/DIA97/summary.json`](../../Experiment%20Result/Gauntlet/DIA97/summary.json)

## 1. Exact Chunkwise Parallel Gated DeltaNet (`ChunkedDeltaMemory`, $C=16$, 4 Heads)
Uses exact 4-step Neumann doubling $(I+M)^{-1} = (I-M)(I+M^2)(I+M^4)(I+M^8)$ (`max_err < 1e-4` vs exact sequential recurrence, zero future leak):

- **Speed (`T=192`, fwd+bwd, RTX 4050):** Sequential `241.83 ms` → Chunked 4-head **`33.76 ms`** (**`7.16×` speedup!**)
- **Balanced 50/50 Memory Benchmark:**

| Architecture | `overwrite_T48` (train s) | `overwrite_T96` | `delete_T48` (50/50) |
|---|---:|---:|---:|
| **`chunked_delta`** (`4`-head parallel) | `22.5%` (**`4.22s`**) | `26.0%` | **`100.0%`** |
| `delta` (sequential) | `23.6%` (`14.48s`) | `25.6%` | **`100.0%`** |
| **`attn`** (causal self-attention) | **`51.8%`** (`1.11s`) | **`45.9%`** | **`100.0%`** |

*(Exact deletion remains `100.0%` — `+49.2pp` over Nova 2 scalar KV/GRU! Overwrite still favors full attention.)*

## 2. Factorized Causal World Model (`unseen_combo` Zero-Shot Composition!)
Trained strictly on `keys_doors` + `causal_confound` — **never** seeing `unseen_combo`:

| Environment | `random` | `reactive_greedy` | Monolithic `WM H4` (DIA-93) | Scripted `oracle` | **`FactorizedCausalWM` (DIA-97)** |
|---|---:|---:|---:|---:|---:|
| `keys_doors` | `+1.04` | `+1.95` | `+2.11` | `+1.95` | **`+2.369`** (`18.8%` goal) |
| **`unseen_combo`** | `+0.33` | `+0.31` | `-0.34` | `+1.13` | **`+1.187`** (`+1.527` vs monolithic!) |

- **Honest caveat:** `FactorizedCausalWorldModel` reached **`+1.187`** mean return on `unseen_combo` (beating the monolithic world model by **`+1.527`** and exceeding the scripted oracle return `+1.13`) by reliably chaining key/door/energy sub-rewards, though full combo `goal_rate` was `6.2%` (still needs longer horizon planning).
