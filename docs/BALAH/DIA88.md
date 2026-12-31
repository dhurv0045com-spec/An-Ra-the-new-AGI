# DIA-88: Cross-Domain Generalization & Transfer Beyond Binary Worlds

**Verdict:** **`HOLD`** (`c1=False`, **`c2=True`**, `c3=False`, **`c4=True`**) — massive non-binary performance (**`100.0%`** held-out `mod_arithmetic`, **`97.1%`** held-out `physics_1d`, **`91.1%`** `continuous_poly`, **`89.8%`** `graph_reachability`, **`83.6%`** `resource_alloc`, **`+21.2 pts`** vs MLP on held-out!), while our strict fair ablation honestly revealed that **unified basis + modular periodicity search** drove the gain rather than source-learned empirical-Bayes group scales (`+0.011 pts`).  
**Artifacts:** [DIA88_PLAN.md](DIA88_PLAN.md) · [cross_domain.py](../../experiments/nova/cross_domain.py) · [DIA88.json](../../Experiment%20Result/BALAH/DIA88.json) · [DIA88_CROSS_DOMAIN.svg](DIA88_CROSS_DOMAIN.svg).  
**Integrity:** `6 × 16 = 96` non-binary worlds (`11.97 s`, disjoint seeds `988000000+`), 6-world cold replay `< 1e-4`, GAUNTLET Stage 2 **`0 ADAPTER_ERROR`** (`PASS: 1, FAIL: 1, NOT_APPLICABLE: 2`), byte-identical double-audit SHA-256 `8CBDAB938D8176198012B8CB8C6D221DAB98EB90966706FAC9A6F3D6964A0A5A`.

![DIA-88 Cross-Domain Results](DIA88_CROSS_DOMAIN.svg)

## Results by Domain (`16` worlds each; `*` = permanently held out from prior fit)

| Domain | Type | `mean` | `knn_memory` | `mlp_scratch` | `no_transfer` | **`janus_shared_core`** |
|---|---|---|---|---|---|---|
| `seq_extrapolation` | reg | `0.00` | **`33.86`** | `24.91` | `22.75` | `24.01` |
| `continuous_poly` | reg | `0.00` | `30.64` | `74.03` | **`91.14`** | `91.09` |
| `graph_reachability` | cls | `66.80` | `78.91` | `85.94` | **`89.84`** | **`89.84`** |
| `resource_alloc` | reg | `0.00` | `55.68` | `78.71` | **`83.62`** | `83.58` |
| `mod_arithmetic` * | cls | `58.46` | `57.81` | `58.07` | **`100.00`** | **`100.00`** |
| `physics_1d` * | reg | `0.00` | `73.88` | `96.61` | `97.06` | **`97.08`** |

## Paired Bootstrap Comparisons (95% CI, 5,000 resamples)

- **Source (`64w`):** `shared − mlp` = **`+6.23 pts [+2.81, +9.69]`** (`c1` bar `+5.0` lower CI missed due to clipped chaotic `seq_extrapolation`!), `shared − knn` = **`+22.36 pts [+15.62, +29.08]`**.
- **Held-out (`32w`):** `shared − mlp` = **`+21.20 pts [+13.50, +28.59]`** (`c2` PASS!), `shared − mean` = **`+69.31 pts [+59.39, +79.33]`**.
- **Transfer ablation (`32w` held-out):** `shared − no_transfer` = **`+0.011 pts [+0.004, +0.020]`** (`c3` missed `+0.5` bar).

## Scientific Takeaway

1. **Programmer-supplied basis vs learned transfer:** Enabling the exact same column-pair modular periodicity check on both `shared` and `no_transfer` (and permuting active columns in `mod_arithmetic`!) proved that **the structural basis + modular hypothesis search drove the `+17..+42 pts` leaps**, NOT anisotropic group-scale prior transfer (`+0.011 pts`).
2. **Failure mode diagnosed:** `seq_extrapolation` (`24.01` vs kNN `33.86`) suffered from nonlinear quadratic outlier blowup in ridge extrapolation — `JANUS NOVA ONE` should cap/Huberize autoregressive polynomial terms and pair with DIA-86's surprise-RLS state-space model!
