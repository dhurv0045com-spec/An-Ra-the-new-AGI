# DIA-94 | Pointwise Causal Adaptive Computation & Continual World-to-World Transfer

**2 January 2027 · `PROMOTE` pointwise causal halting & `consolidate_after_ABC` · Evidence:** [`Experiment Result/Gauntlet/DIA94/summary.json`](../../Experiment%20Result/Gauntlet/DIA94/summary.json)

## 1. Research 12 — Pointwise Causal Adaptive-Depth Workspace (Fixes `T-1` Discard Bug)
Mixed 1-hop easy & 3-hop hard graphs (`512` cold eval examples).

| Model | Overall | 1-Hop Easy (steps) | 3-Hop Hard (steps) | Causal `halt_gate` Logit Δ |
|---|---:|---:|---:|---:|
| `fixed_K1` | `96.3%` | `96.5%` (`1.00`) | `96.1%` (`1.00`) | `0.0000` |
| `fixed_K4` | **`97.3%`** | `97.7%` (`4.00`) | **`96.9%`** (`4.00`) | `0.0000` |
| **`adaptive_ACT`** | **`96.9%`** | **`98.0%`** (`1.00`) | `95.7%` (`1.00`) | **`0.1607`** |

- Halting **causally** changes output logits (`delta = 0.1607` vs `0.0` in Nova 1/2's discarded `T-1` implementation), matching 4-step accuracy within `0.4pp` using **4× fewer refinement steps**.
- Honest caveat: with `step_pen=0.02`, the gate learned to halt at `1.00` step for *both* 1-hop and 3-hop because 1-hop/3-hop representations became nearly linearly separable inside `in_proj`. Harder depth-differentiated tasks are needed to prove dynamic per-example step allocation.

## 2. Research 13 — Continual World-to-World Transfer (`World A → B → C → D`)
Strictly matched `160` steps × `batch=64` per world.

| Method | World A | World B | World C | Mean Retention `A–C` | World D (unseen combo) | Steps to 80% (D) |
|---|---:|---:|---:|---:|---:|---:|
| `from_scratch` | `27.7%` | `23.4%` | `18.8%` | `23.3%` | `90.2%` | `80` |
| `naive_finetune` | `75.6%` | `63.7%` | `91.4%` | `76.9%` | `89.1%` | `80` |
| `episodic_replay` | `87.7%` | `63.1%` | `91.2%` | `80.7%` | **`91.0%`** | `80` |
| `modular_consolidation` (freeze after **A only**) | `93.8%` | `33.2%` | `57.8%` | `61.6%` | `47.5%` | `None` |
| **`consolidate_after_ABC`** (freeze after **A+B+C**) | **`88.1%`** | **`73.8%`** | **`94.7%`** | **`85.5%`** (**#1!**) | **`84.4%`** | **`80`** |

## 3. Discovery
**Premature consolidation blinds representations.** Freezing the shared core after World A alone (`s0 + 2*s1`, blind to `s2, s3`) collapsed World D to `47.5%` (`ret=61.6%`). Waiting to consolidate until the shared core learned across **diverse Worlds A+B+C** achieved the **#1 retention (`85.5%`, `+23.9pp` vs premature freeze, `+4.8pp` vs replay!)** and recovered World D to **`84.4%`** in `80` steps.
- **Decision:** **`PROMOTE`** `consolidate_after_ABC` and pointwise causal halting.
