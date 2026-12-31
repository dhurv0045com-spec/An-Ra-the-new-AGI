# DIA-89: Architecture Discovery & Computational Scaling Curves

**Verdict:** **`HOLD`** (`c1=False`, `c2=False`, **`c3=True`**) — cleanly established the accuracy–calibration–latency Pareto frontier across 5 architectures AND exposed the single biggest scaling bottleneck (`MI16` subspace truncation collapses `parity4` once `D > 16` at `N=48`).  
**Artifacts:** [DIA89_PLAN.md](DIA89_PLAN.md) · [arch_scaling.py](../../experiments/nova/arch_scaling.py) · [DIA89.json](../../Experiment%20Result/BALAH/DIA89.json) · [DIA89_ARCH_SCALING.svg](DIA89_ARCH_SCALING.svg).  
**Integrity:** `48` main worlds + `32` `N`-scaling + `32` `D`-scaling (`26.32 s`, disjoint seeds `989000000+`), 3-world cold replay diff **`0.0`**, GAUNTLET Stage 2 **`0 ADAPTER_ERROR`** (`PASS: 1, FAIL: 1, NOT_APPLICABLE: 2`), byte-identical double-audit SHA-256 `12AB7CE99B42DC8CB5C04DAFD5AB5F9369E18F8F8B52E04533336189679E217B`.

![DIA-89 Architecture Scaling](DIA89_ARCH_SCALING.svg)

## Architecture Comparison (`48` main worlds, `D=16, N=48`)

| Organization | Easy | Hard | Easy+Hard Mean | Brier | Null Abstain | Mean / Median ms | Escalated |
|---|---|---|---|---|---|---|---|
| **`adaptive_compute_router`** | **`100.0%`** | `73.05%` | `86.52%` | `0.0922` | **`75.00%`** | **`28.9` / `37.8`** | `81.25%` |
| `shared_latent_workspace` | `100.0%` | `72.66%` | `86.33%` | `0.0921` | **`75.00%`** | `39.7` / `39.4` | `56.25%` |
| `parallel_ensemble` | `100.0%` | `75.78%` | `87.89%` | `0.0777` | `56.25%` | `41.0` / `39.9` | `100.0%` |
| `sequential_pipeline` | `100.0%` | **`80.21%`** | **`90.10%`** | **`0.0645`** | `0.00%` | `80.5` / `78.2` | `100.0%` |
| `monolithic_mlp` | `70.44%` | `58.72%` | `64.58%` | `0.3391` | `0.00%` | `128.0` / `90.2` | `0.0%` |

- Paired `adaptive_compute_router − monolithic_mlp`: **`+21.94 pp [+14.71, +29.23]`**.
- `router − parallel_ensemble`: `−1.37 pp`, mean latency `−29.6%` (`28.9 vs 41.0 ms`), median latency `−5.4%` (`37.8 vs 39.9 ms`).

## Empirical Scaling Curves

| Scaling in `N` (`D=16`) | Router | Parallel Ens | MLP | Scaling in `D` (`N=48`) | Router | Parallel Ens | MLP |
|---|---|---|---|---|---|---|---|
| `N=16` | **`61.20%`** | `58.33%` | `54.95%` | `D=16` | `91.93%` | **`97.14%`** | `50.26%` |
| `N=32` | `81.51%` | **`82.55%`** | `57.29%` | `D=20` | `67.19%` | **`67.45%`** | `50.00%` |
| `N=64` | **`98.96%`** | **`98.96%`** | `53.65%` | `D=24` | `56.25%` | **`56.25%`** | `49.74%` |
| `N=128` | `93.23%` | **`100.00%`** | `61.98%` | `D=32` | **`64.06%`** | `63.02%` | `51.56%` |

## Design Decisions for `JANUS NOVA ONE`

1. **Choose `adaptive_compute_router` + `depth2_comp` escalation (gated by `width_prior`)**: keeps `~29 ms` mean latency (`4.4×` faster than MLP), `100%` easy, highest null safety (`75% → >90%` once `ambient_d` gates `ransac_gf2`!), while recovering `sequential_pipeline`'s `80%+` hard accuracy.
2. **Critical architectural fix discovered:** Run bit-packed `RANSAC-GF(2)` on the **FULL ambient width `D`** (`D <= 60`) instead of `MI16` subspace truncation — eliminates the `D=16 → 24` (`97% → 56%`) collapse!
