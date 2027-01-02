# DIA-91 | Foundation Audit: Root Cause of S100 `ALG07` Collapse, `A03` Repair & `T-1` Discard

**2 January 2027 · `PROMOTE` diagnostic repairs · Evidence:** [`Experiment Result/Gauntlet/DIA91/summary.json`](../../Experiment%20Result/Gauntlet/DIA91/summary.json) · **Audit script:** [`tools/dia91_foundation_audit.py`](../../tools/dia91_foundation_audit.py)

## 1. Exact Scientific Questions
1. Why did `nova2_s100_s7` fail `IVIL-ALG07` with a `20,478×` gradient magnitude imbalance even after the boundary-calibration fix?
2. Did our repaired `A03` adapter (`mute` and `sham`) produce genuine, reversible interventions on frozen Nova checkpoints?
3. Do `halt_heads` affect the scored choice positions `0..T-2` used by `score_choices`?

## 2. Mathematical Proof & Discovery — $O(1/D)$ World-Model Gradient Collapse
In `janus_nova_two/nova2_model.py`, `dyn_loss` used:
```python
F.mse_loss(F.normalize(p, dim=-1), F.normalize(t, dim=-1))
```
Because both vectors are L2-normalized ($\|p\| = \|t\| = 1$), their squared distance is:
$$\|p - t\|_2^2 = 2(1 - p^\top t)$$
PyTorch's `F.mse_loss(..., reduction="mean")` then divides by the last dimension $D = d_{\text{model}}$, giving:
$$L_{\text{MSE}} = \frac{2}{D}(1 - \cos(p, t))$$
Replacing `mse_loss` with **scale-invariant cosine distance** $L_{\cos} = \mathbb{E}[1 - \cos(p, t)]$ multiplies the `latent_dyn` gradient by **exactly $D/2$** across every model width.

## 3. Empirical Verification on Real Frozen Checkpoints (`BALAH_JANUS_NOVA12_RESUME.zip`)
Archive SHA-256 verified: `41ab92e1e88aee534044fa5135c757e18b9bca4dbde6aa7b6fcb1ecced492015`. Baseline tests: **14/14 passed**.

| Checkpoint | $d_{\text{model}}$ | Original MSE `ALG07` Ratio | Cosine `(1 - cos)` Ratio | Balanced (`0.05×null + cos`) Ratio | Measured `dyn` Grad Gain | Theory $D/2$ | `A03` Pass (`mute` / `sham` Δ) | `T-1` Discard Bug |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `nova1_s20_s7` | `384` | `78.56` | — | — | — | — | **True** (`11.466` / `11.466`) | **Confirmed** |
| `nova2_s20_s7` | `384` | **`19,962.29`** | `103.97` | **`5.20`** | **`192.07×`** | `192.00×` | **True** (`8.703` / `12.602`) | **Confirmed** |
| `nova2_s100_s7` | `640` | **`19,286.38`** | **`60.28`** | **`3.01`** | **`320.07×`** | `320.00×` | **True** (`12.739` / `14.711`) | **Confirmed** |

- **No thresholds were changed.** Switching to `(1 - cos).mean()` + `0.05 * null_cal` collapsed `ALG07` imbalance from `19,286×` to **`3.01×`** on the exact frozen S100 checkpoint!
- **`A03` repair:** In `janus_nova_two/gauntlet_wiring.py` and `nova2_model.py`, `"mute"` now maps to `"zero_ssm_kv"` (`"zero_attn"` on Nova 1) and `"sham"` reversibly sets `sham_mode=True` across all SSM/KV blocks with exact `weight_digest` and score restoration verified (`tests/test_dia91_foundation.py` **3/3 PASS**).
- **`T-1` discard confirmed:** Perturbing `halt_heads` by `+10.0` leaves scored positions `0..T-2` unchanged by exact `0.00000000` while moving position `T-1`. Fixed structurally in `JanusNovaThree` (`DIA-95`) via **pointwise causal adaptive depth** at *every* token position `0..T-1`.

## 4. Residual Open Items (Recorded Honestly)
- Earlier FP32 IVIL directional finite-difference discrepancy (`0.980823` on `nova1_s20_s7`) remains recorded as a numerical precision issue (isolated FP64 shadow copy passes).
- Saved Nova 1/2 weights are unchanged; this discovery governs `DIA-93` and `JanusNovaThree` (`DIA-95`).
- **Decision:** **`PROMOTE`** (`cosine_dyn_loss` + `A03` repair + pointwise depth fix).
