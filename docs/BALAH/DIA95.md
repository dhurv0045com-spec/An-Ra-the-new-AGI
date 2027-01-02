# DIA-95 | Integrated `JanusNovaThree` (v0) Evaluation, Ablations, Inspector & `2×T4` Notebook

**2 January 2027 · Honest Verdict: `HOLD / REVISE` `JanusNovaThree` v0 (keep `Nova 2` as general byte-LM reference while promoting individual verified mechanisms) · Evidence:** [`Experiment Result/Gauntlet/DIA95/summary.json`](../../Experiment%20Result/Gauntlet/DIA95/summary.json)

## 1. Structural & Diagnostic Verification (`JanusNovaThree pilot`, `831,627` params)
| Check | Result |
|---|---|
| `max_future_leak` (causal mask) | **`0.0`** (PASS) |
| `t_minus_1_bug_fixed` (`halt_gate` Δ on scored `0..T-2`) | **`True`** (`0.078768`) |
| `batch_serial_max_diff` | **`4e-07`** (PASS) |
| `weights_restored_exact` (all ablations) | **`True`** (PASS) |
| `ablation_deltas` | `zero_delta_memory=0.257`, `zero_slots=0.663`, `zero_adaptive_depth=0.254`, `mute=0.654` |
| `alg07_magnitude_ratio` (with `0.05*null + cos`) | `1,151.72` (FAIL `< 100` at random init due to `null_head` vs `lm_head` scale) |
| `s20` tier parameter count | `JanusNovaThree(get_nova3_spec("s20"))` (verified in `tests/test_nova3_integrated.py`) |

## 2. Matched-Compute Head-to-Head & Component-Removal Ablations (`180` steps × `bs=16`, RTX 4050)

| Model | Params | Mean | Memory | Causal `do` | Plan | Dir | Wall Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| `nova1_pilot_s7` | `796,805` | `81.2%` | `43.8%` | `81.2%` | `100.0%` | `100.0%` | `5.77s` |
| **`nova2_pilot_s7`** | **`732,809`** | **`84.4%`** (**#1**) | **`43.8%`** | **`93.8%`** | `100.0%` | `100.0%` | `13.77s` |
| `nova3_pilot_s7` | `831,627` | `68.8%` | `12.5%` | `62.5%` | `100.0%` | `100.0%` | `105.36s` |
| `nova3_pilot_s19` | `831,627` | `68.8%` | `12.5%` | `62.5%` | `100.0%` | `100.0%` | `101.82s` |
| `nova3_sham_s7` | `831,627` | `78.1%` | `18.8%` | `93.8%` | `100.0%` | `100.0%` | `8.03s` |
| `nova3_no_delta_mem` | `831,627` | `78.1%` | `31.2%` | `81.2%` | `100.0%` | `100.0%` | `6.79s` |
| `nova3_no_slots` | `831,627` | `68.8%` | `12.5%` | `62.5%` | `100.0%` | `100.0%` | `101.52s` |
| `nova3_no_adapt_depth` | `831,627` | `76.6%` | `43.8%` | `62.5%` | `100.0%` | `100.0%` | `100.08s` |
| `nova3_no_wm_loss` | `831,627` | `73.4%` | `31.2%` | `62.5%` | `100.0%` | `100.0%` | `100.71s` |

## 3. Why `JanusNovaThree` v0 Lost — Exact Ablation Diagnosis
**Ablations saved us from scaling a worse architecture.** Removing `delta_mem` boosted mean accuracy **`+9.3pp`** (`68.8% → 78.1%`) and ran **`15.5×` faster (`105.4s → 6.8s`)**. Removing `adaptive_depth` boosted mean accuracy **`+7.8pp`** (`68.8% → 76.6%`) and restored memory from `12.5%` to **`43.8%`** (matching Nova 2!).
- **Root causes for `JanusNovaThree` v1:**
  1. Replace the sequential Python `for s in range(t):` loop in `DeltaObjectMemory` with a **chunkwise parallel DeltaNet scan** (so it trains at `~7s` instead of `105s` and avoids deep sequential BPTT dampening).
  2. Scale down the `workspace` residual (`0.5` → learnable zero-initialized gate $\gamma_0 = 0$) so early LM gradients flow unimpeded through RoPE attention first.
  3. Keep `Nova 2` (`84.4%`) as the active baseline until `JanusNovaThree` v1 beats it cleanly in matched runs.

## 4. Deliverables Produced
- **Local prototype checkpoint (outside Git):** `C:\Users\ankit\Downloads\An-Ra-the-new-AGI-1\JanusNova3-Work\nova3_pilot_best.pt`
- **Interactive Inspector:** [`tools/nova3_inspector.py`](../../tools/nova3_inspector.py) (reports real choice scores, epistemic null prob, adaptive expected steps, hypothesis weights, and live ablation shifts)
- **Offline Kaggle `2×T4` Scale-Up Notebook:** [`tools/build_nova3_notebook.py`](../../tools/build_nova3_notebook.py) → `notebooks/BALAH_JANUS_NOVA3_KAGGLE_T4X2.ipynb` (trains `nova3`, `nova2`, `nova1`, `nova3_sham` at `S20` with exact atomic resume).
