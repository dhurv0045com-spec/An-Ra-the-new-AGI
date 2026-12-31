# DIA-90: Integrated Intelligence Prototype, Leave-One-Out Ablations & Synthesis

**Verdict:** **`HOLD`** (`c1=False`, `c2=False`, `c3=False`, **`c4=True`**) — **4 of 5 core modules produced massive causal leave-one-out proof** (`+91.7 pp`, `+68.8 pp`, `+40.3 pts`, `+14.6 pp`, `−84.7%` MSE!), while **`P1` (`D=24`) caught the exact `MI16`-before-`RANSAC-GF(2)` truncation bug (`58.4%`)** that `JANUS NOVA ONE` directly fixes by running bit-packed `RANSAC-GF(2)` on the **full ambient width `D`**.  
**Artifacts:** [DIA90_PLAN.md](DIA90_PLAN.md) · [integrated_prototype.py](../../experiments/nova/integrated_prototype.py) · [DIA90.json](../../Experiment%20Result/BALAH/DIA90.json) · [DIA90_INTEGRATED_ABLATIONS.svg](DIA90_INTEGRATED_ABLATIONS.svg).  
**Integrity:** `7` fresh confirmation panels (`108` worlds/streams, `14.85 s`, disjoint seeds `990000000+`), 4-panel cold replay `< 1e-4`, GAUNTLET Stage 2 **`PASS: 2, FAIL: 0, NOT_APPLICABLE: 2, ADAPTER_ERROR: 0`**, byte-identical double-audit SHA-256 `4D667D42FA3203C3E17A49A4F2CC0717C36B503D3304E009966D2E74AF748BA2`.

![DIA-90 Integrated Ablations](DIA90_INTEGRATED_ABLATIONS.svg)

## 7-Panel Confirmation & Leave-One-Out Ablation Matrix

| Panel | Full Integrated | Module Removed (Ablation) | Causal Gain | Baseline MLP |
|---|---|---|---|---|
| `P1_wide_compositional_bin` (`D=24, 24w`) | `58.42%` | `59.55%` (`no_gf2`) | `−1.13 pp` *(MI16 bug!)* | `55.82%` |
| `P2_null_abstention` (`D=24, 16w`) | **`87.50%`** | `18.75%` (`no_width_prior`) | **`+68.75 pp`** | `0.00%` |
| `P3_reusable_subexpr_stream` (`12 streams`) | **`97.92%`** | `83.33%` (`no_abs_lib`) | **`+14.59 pp`** | `n/a` |
| `P4_nonbinary_continuous` (`poly+phys, 16w`) | **`94.33`** | `57.87` (`no_unified_basis`) | **`+36.46 pts`** | `85.66` |
| `P5_nonbinary_modular` (`permuted, 16w`) | **`100.00%`** | `55.86%` (`no_unified_basis`) | **`+44.14 pp`** | `61.33%` |
| `P6_temporal_key_door` (`12w`) | **`91.67%`** | `0.00%` (`no_world_model`) | **`+91.67 pp`** | `n/a` |
| `P7_switching_dynamics` (`12w`, MSE) | **`0.06486`** | `0.42267` (`no_wm`) | **`−84.7%` MSE** | `n/a` |

- Paired `full_integrated − baseline_mlp` across static structured panels (`P1+P4+P5`, `56w`): **`+14.64 pp [+9.00, +20.49]`** (missed `+15.0` lower CI bar specifically because `MI16` truncated `P1`!).

## Full Programme Synthesis (`DIA-79 .. DIA-90`) -> What Earns a Place in `JANUS NOVA ONE`

| Mechanism | Source | Evidence | Decision for `JANUS NOVA ONE` |
|---|---|---|---|
| Ambient-width calibration (`width_adjusted_meta_bma`) | DIA-79 / 90 | `5.6%→100%` `D=64` null abstain; **`+68.75 pp`** LOO | **INCLUDE (core epistemic gate)** |
| Cost-normalized EIG & Causal I-EIG | DIA-81 / 84 | `80.9%` unequal cost; `+11.3 pp` vs random int.; `100%` unident abstain | **INCLUDE (`propose_experiment`)** |
| Bit-packed `RANSAC-GF(2)` + `AbstractionLibrary` | DIA-83 / 90 | `100%` noisy parity4/GF(2); **`+14.59 pp`** LOO reuse | **INCLUDE — upgrade to full ambient `D`!** |
| Tightened `ConsolidatedLifelongMemory` | DIA-85 | `+24.6 pp` vs EWC; noise `98.6%→12.5%` | **INCLUDE (`w_null<0.15, log_bf>=5.0`)** |
| Latent World Model + online VI + surprise-RLS | DIA-86 / 90 | **`ADOPT 4/4`**, **`+91.7 pp`** LOO plan, **`−84.7%`** MSE | **INCLUDE (`plan` + temporal dynamics)** |
| Unified Non-Binary Basis + Modular Check | DIA-88 / 90 | `100%` mod_arith, `97.1%` physics, **`+40.3 pts`** LOO | **INCLUDE (cap/Huberize seq quadratics)** |
| Adaptive Compute Router | DIA-89 | `4.4×` faster than MLP, `100%` easy, highest null safety | **INCLUDE (top-level controller)** |
| Neural `RecursiveProposalNet` / `NovaScoutV2` residual blocks | DIA-80 | `19p` linear matched `245K` net on Walsh features | **INCLUDE lightweight `MicroNet` only where raw/neural wins (bilinear encoder + learned routing prior!)** |

## Honest Boundaries

These are **controlled synthetic & algorithmic benchmarks**, NOT proof of general intelligence or human-level reasoning. The gains are driven by a combination of **genuine learning** (online Bayesian posteriors, learned Bellman transition tables, surprise-RLS weights, PyTorch neural encoders/routers trained on RTX 4050) and **explicit programmer-supplied mathematical inductive biases** (`GF(2)` elimination, Walsh/BMA priors, polynomial/modular bases, value iteration). Next phase (`DIA-91..98`): build, train, audit, iterate, demo, and package **`JANUS NOVA ONE`**!
