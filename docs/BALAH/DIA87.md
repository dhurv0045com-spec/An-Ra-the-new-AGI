# DIA-87: Genuine Recursive Learning Improvement (`G0 → G1 → G2 → G3`)

**Verdict:** **`HOLD`** (`c1=False`, **`c2=True`**, `c3=False`, **`c4=True`**) — **complete noise-gate victory (`0.00/18` noise accepted, `90.28%` null abstain vs `0.00%` unverified!)**, zero forgetting (`+2.34 pp` on anchor worlds), AND an honest negative result confirming that neural recursive self-distillation of `k=16` wire rankings does **not** beat compute-matched continued training on `D=24` zero-correlation parity (`+0.40 pp [−0.40, +1.41]`).  
**Artifacts:** [DIA87_PLAN.md](DIA87_PLAN.md) · [recursive_learner.py](../../experiments/nova/recursive_learner.py) · [DIA87.json](../../Experiment%20Result/BALAH/DIA87.json) · [DIA87_RECURSIVE_BENCHMARK.svg](DIA87_RECURSIVE_BENCHMARK.svg).  
**Integrity:** `6` independent evolutionary lineages (`226.92 s`, disjoint seeds `987000000+`, `D=24, k=16`), cold replay diff **`0.0`**, GAUNTLET Stage 2 **`PASS: 2, FAIL: 0, NOT_APPLICABLE: 2, ADAPTER_ERROR: 0`**, byte-identical double-audit SHA-256 `021E64980DBD7D7770D3B6A9C1CA65B60D6319094250E6737EDC568CCE2EB7D0`.

![DIA-87 Recursive Benchmark](DIA87_RECURSIVE_BENCHMARK.svg)

## 7-Arm Results (`6` Lineages, Permanently Isolated Confirmation Suite)

| Arm | Hard `D=24` Acc | Brier | ECE | Null Abstain | Anchor Acc | Noise Accepted (`18` injected) | `AbsLib` Size |
|---|---|---|---|---|---|---|---|
| **`verified_recursive_learner`** | `58.63%` | `0.2224` | `0.0923` | **`90.28%`** | `74.83%` | **`0.00`** | `0.17` |
| `verified_no_abs_ablation` | `58.45%` | `0.2212` | `0.0787` | **`90.28%`** | `74.02%` | **`0.00`** | `0.00` |
| `g0_compute_matched` | `58.23%` | `0.2225` | `0.0789` | `90.28%` | `74.02%` | `0.00` | `0.00` |
| `g0_ancestor` | `58.52%` | `0.2212` | `0.0908` | **`91.67%`** | `72.48%` | `0.00` | `0.00` |
| `random_curriculum` | `58.15%` | `0.2227` | `0.0805` | `90.28%` | `74.05%` | `10.33` | `0.00` |
| `hard_only_curriculum` | `58.15%` | `0.2226` | `0.0807` | `90.28%` | `74.05%` | `10.83` | `0.00` |
| `unverified_self_distill` | `61.62%` *(no abstain!)* | `0.2154` | `0.0553` | **`0.00%`** | `75.29%` | **`18.00`** | `0.00` |

## Paired Bootstrap Comparisons (95% CI, 5,000 resamples)

- `vrl − g0_ancestor` (hard): `+0.11 pp [−1.61, +1.86]` (monotonic on `3/6` lineages).
- `vrl − g0_compute_matched` (hard): **`+0.40 pp [−0.40, +1.41]`** (neural-only `no_abs − g0m`: `+0.23 pp [−0.03, +0.72]`).
- `vrl − unverified_self_distill` (hard): `−2.99 pp [−5.53, −0.48]` — **explained by abstention**: `unverified` guessed blindly (`0.00%` null abstain, `100%` noise poisoned!) while `verified` abstained on `90.28%` of null worlds and uncertain structured draws.
- `vrl − g0_ancestor` (anchor retention): **`+2.34 pp [−0.00, +5.50]`** (zero forgetting!).

## Scientific Takeaway

1. **Split-half + width-prior verification completely stops self-poisoning:** **`0.00 / 18`** pure-noise episodes admitted vs **`18.00 / 18`** unverified (`90.28%` vs `0.00%` null abstention!).
2. **Honest negative result on recursive neural self-improvement:** Under `k=16` subspace truncation at `D=24`, zero-correlation `parity3/4` hides the true wires from pairwise correlation features, starving both `RecursiveProposalNet` and `AbstractionLibrary` (`lib_size_mean = 0.17`). That is a **third independent confirmation** (alongside DIA-89 & DIA-90) that **`JANUS NOVA ONE` must run `RANSAC-GF(2)` on the full ambient width `D`**.
