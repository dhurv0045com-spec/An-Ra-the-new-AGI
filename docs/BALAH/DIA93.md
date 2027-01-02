# DIA-93 | `JanusWorld`, `DeltaObjectMemory`, Causal Shift & Latent MPC Planning

**2 January 2027 · Mixed strong wins (`PROMOTE` Deletion Delta-Rule + Causal Probing + Latent MPC on ID) · Evidence:** [`Experiment Result/Gauntlet/DIA93/summary.json`](../../Experiment%20Result/Gauntlet/DIA93/summary.json)

## 1. Memory Benchmark (Research 06 — Matched 3-Token Causal Local Binder)
Balanced 50/50 deletion (kills trivial always-`DELETED` shortcut; first run caught and fixed `del48=100%` shortcut across all arms including `sham`).

| Architecture | `overwrite_T48` | `overwrite_T96` | `delete_T48` (50/50 balanced) |
|---|---:|---:|---:|
| **`delta`** (`DeltaObjectMemory`, $\alpha_0 \approx 0.982$) | `24.6%` | `26.0%` | **`100.0%`** |
| `scalar_kv` (Nova 2 half-life `~4.8`) | `24.0%` | `25.6%` | `50.8%` |
| `gru` | `26.8%` | `26.0%` | `50.8%` |
| **`attn`** (causal self-attention) | **`49.2%`** | **`42.2%`** | **`100.0%`** |
| `sham` (no temporal carry) | `24.0%` | `25.2%` | `50.8%` |

- **Key win (`PROMOTE` for erasure):** `DeltaObjectMemory` achieved **`100.0%`** balanced explicit deletion — **`+49.2pp`** over Nova 2's scalar-decay KV (`50.8%`), GRU (`50.8%`), and sham (`50.8%`).
- **Honest gap (`REVISE` for overwrite):** On 4-value long-range overwrite within 220 steps, full causal self-attention (`49.2%` / `42.2%`) beat `delta` (`24.6%` / `26.0%`). At `d_key=32` over 16 keys, non-orthogonal key collisions still degrade overwrite fidelity.

## 2. Causal Confounder Inversion & Balanced Abstention (Research 08 & 09)
Train `confounder_flip_prob = 0.95` → Test `confounder_flip_prob = 0.05`.

| Model | Overall Shift Acc | Probed Shift Acc | Balanced Utility |
|---|---:|---:|---:|
| `obs_only_shortcut` | `4.5%` | — | **`-1.101`** |
| **`probe_aware_model`** | **`51.9%`** | **`100.0%`** | **`-0.059`** |

*(Unprobed cases are genuinely unidentifiable; always-abstain = `0.000`.)*

## 3. Multi-Hypothesis World Model & Imagination Planning (Research 07, 10, 11)
Trained using `DIA-91` scale-invariant cosine dynamics loss `(1 - cos).mean()` + VICReg variance floor (`var_loss = 0.0000`, zero collapse!).

| Environment | `random` | `reactive_greedy` | `latent_mpc_H1` | `latent_mpc_H4` | `active_mpc_H4` | `oracle_ceiling` |
|---|---:|---:|---:|---:|---:|---:|
| `keys_doors` (in-family) | `+1.04` | `+1.95` | **`+2.25`** | **`+2.11`** | `+2.00` | `+1.95` |
| `unseen_combo` (novel rule combo + hidden confounder) | `+0.33` | `+0.31` | `-0.16` | `-0.34` | `-0.33` | **`+1.13`** |

- **Win (`PROMOTE`):** `LatentMPCPlanner` (zero simulator access!) beat both `reactive_greedy` (`+1.95`) and `random` (`+1.04`) on `keys_doors`, reaching `+2.25` (`H=1`) and `+2.11` (`H=4`).
- **Honest gap (`HOLD`):** On `unseen_combo` (a combination of rules never seen together during world-model training), latent rollouts drifted negative (`-0.16` to `-0.34`) vs oracle `+1.13`. Zero-shot compositional dynamics rollout remains open.
