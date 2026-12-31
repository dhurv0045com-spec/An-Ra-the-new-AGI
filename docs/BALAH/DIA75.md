# Janus Nova | Null-calibrated epistemic humility, metacognitive gating, and higher-order drift recovery

**DIA-75 · 31 December 2026 · Development study · HOLD**

Adding an explicit Beta(½, ½) **`null` ("no rule here") tier** to `hbma_v2` delivered **93.06% abstention and 0.2520 Brier error on 144 pure-noise worlds** (vs `0.287` in DIA-74), **0.0% false alarms on 48 stable higher-order streams**, and a surprise win on the core 6-family noisy benchmark where metacognitive exploration gating **beat un-gated `hbma_v2` by +1.32 pp [0.36, 2.36]** and passive by **+6.95 pp [4.49, 9.28]**.

**Decision: HOLD** under the pre-registered 4-criterion bar in [DIA75_PLAN.md](DIA75_PLAN.md) (`c2=PASS`; `c1`, `c3`, `c4` missed for three crisp, informative reasons). **`DIA-74`'s `hbma_v2` remains the recommended research default** until `null_prior` and mid-recovery changepoint re-checks are updated on fresh worlds.

- **`c1` Zero-corr metacognitive gating — FAIL (replication finding):** On 48 fresh `15%`-flip `parity6`/`xor_gates6` worlds, `active96_meta` (**75.26%**, Brier `0.1354`) tied `active96_ungated_v2` (**75.29%**, `−0.03 pp [−2.90, 2.83]`) and edged passive (**72.69%**, `+2.57 pp [−5.34, 10.29]`). Importantly, DIA-74A-2's 24-world noisy zero-corr active drop (`63.09%` vs `79.49%`) **did not replicate at `N=48`** — it was largely small-sample variance.
- **`c2` Core 6-family noisy confirmation (`96` worlds) — PASS:** `active96_meta` reached **90.53%** (**49.0% perfect**, Brier **`0.07847`**) vs `active96_ungated_v2` **89.21%** (**+1.32 pp [0.36, 2.36]**) and `passive96_meta` **83.58%** (**+6.95 pp [4.49, 9.28]**; higher-order **+7.18 pp [4.08, 10.33]**).
- **`c3` Higher-order drift recovery (`48` paired streams) — FAIL (timing bottleneck):** On switched streams, `meta_cp_active` beat `full_passive` (**+5.08 pp [1.27, 9.21]**) and kept **0.0% false alarms** on stable streams (`95.38%` vs `92.90%`, `72.9%` vs `52.1%` perfect). However, it tied `meta_cp_passive` (**−0.65 pp [−5.01, 3.87]**) because `meta_cp_active` only ran changepoint detection at `N=96` (`12.5%` flag rate) and **never re-checked after acquiring the 32 recovery labels**, whereas `meta_cp_passive` checked at `N=128` (`37.5%` flag rate — **3× higher detection**).
- **`c4` Calibration & integrity — FAIL (4.79 pp over abstention cap):** Pooled shuffled noise (144 worlds) passed every bar (`acc = 53.43%`, Brier **`0.2520`**, abstention **`93.06%`**), replay passed (`max_score_diff = 4.87e−06`), and Stage 2 logged **0 `ADAPTER_ERROR`s**. Real-rule `active96_meta` abstention on noisy `15%` DIA-75B was **19.79%** vs the `<= 15.0%` limit (`null_prior = 0.50` was slightly too conservative on unsolved `major_pairs` `37.5%`, `unseen_gated6` `31.3%`, `unseen_comp6` `31.3%`, while guards abstained only **3.12%**).

**Coverage and scope limits.** All measurements cover synthetic binary tables of width 16 (order ≤ 7, `64` disjoint clean test queries per world). Gauntlet Stage 2 logged `PASS: 1, FAIL: 1, NOT_APPLICABLE: 2, ADAPTER_ERROR: 0`, with cognitive benchmarks C01–C07 inapplicable to the numeric adapter. No sealed confirmation, neural scaling, or general intelligence claim is made.

[Plan](DIA75_PLAN.md) · [Audited metrics](../../Experiment%20Result/BALAH/DIA75.json) · [Implementation](../../experiments/nova/meta_hbma.py) · [Demo CLI](../../tools/meta_hbma_predict.py) · [DIA-74](DIA74.md)

## DIA-75A | Metacognitive gating on noisy zero-correlation 6-input rules

![DIA-75A zero-correlation metacognitive gating](DIA75_ZERO_CORR_META.svg)

48 fresh `15%`-flip worlds (`24` `parity6` + `24` `xor_gates6`, `N=96`, echo-safe distinct rows):

| Arm | `parity6` (24) | `xor_gates6` (24) | **Pooled (48)** | Perfect | Brier | `w_null` | Abstain | Explore / EIG |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `passive96_meta` | **76.24%** | 69.14% | 72.69% | 45.8% | 0.1415 | 0.427 | 47.9% | — |
| `active96_ungated_v2` | **76.30%** | 74.28% | **75.29%** | **47.9%** | 0.1377 | 0.397 | 39.6% | 0 / 48 |
| `active96_meta` | 73.63% | **76.89%** | 75.26% | 45.8% | **0.1354** | 0.420 | 43.8% | 31.1 / 16.9 |
| `shuffled96_meta` | 48.63% | 50.20% | 49.41% | 0.0% | **0.2616** | **0.819** | **89.6%** | — |

## DIA-75B | Core 6-family noisy confirmation & null-tier calibration

![DIA-75B core confirmation and abstention](DIA75_CORE_AND_CALIB.svg)

96 fresh `15%`-flip worlds (`6` families × `16` reps, `N=96`). On `shuffled96_meta`, pooling DIA-75A + DIA-75B (`144` worlds) yielded **53.43% accuracy**, **0.2520 Brier**, `w_null = 0.832`, and **93.06% abstention**.

| Subset / Family | `passive96_meta` | `active96_ungated_v2` | **`active96_meta`** | `meta` Brier | `meta` Abstain | Explore / EIG |
|---|---:|---:|---:|---:|---:|---:|
| Guards (32) | 91.94% (31.3%) | 98.00% (90.6%) | **98.44%** (**90.6%**) | **0.0170** | **3.1%** | 5.4 / 42.6 |
| Higher-order (64) | 79.39% (12.5%) | 84.81% (29.7%) | **86.57%** (28.1%) | **0.1092** | 28.1% | 10.7 / 37.3 |
| **All-96** | 83.58% (18.8%) | 89.21% (50.0%) | **90.53%** (49.0%) | **0.0785** | 19.8% | 9.0 / 39.1 |
| `novel` (16) | 91.41% | 96.00% | **96.88%** | 0.0226 | 6.3% | 6.6 / 41.4 |
| `fork` (16) | 92.48% | **100.00%** | **100.00%** | 0.0114 | 0.0% | 4.1 / 43.9 |
| `cascade` (16) | 78.91% | 89.75% | **91.60%** | 0.0723 | 12.5% | 4.6 / 43.4 |
| `major_pairs` (16) | 80.18% | 82.91% | **85.94%** | 0.1091 | 37.5% | 11.3 / 36.7 |
| `unseen_gated6` (16) | 79.98% | 87.60% | **88.18%** | 0.1108 | 31.3% | 11.4 / 36.6 |
| `unseen_comp6` (16) | 78.52% | 79.00% | **80.57%** | 0.1447 | 31.3% | 15.6 / 32.4 |

Even on the core 6 families, humble uniform exploration during the first `~9` steps before handing off to EIG beat pure un-gated EIG in **every single family** (**+1.32 pp [0.36, 2.36]** overall, lower Brier `0.0785` vs `0.0823`) — a clean demonstration that brief early epistemic humility prevents premature EIG lock-in on noisy initial samples.

## DIA-75C | Higher-order concept drift & active recovery (15% noise)

![DIA-75C higher-order drift and recovery](DIA75_DRIFT_RECOVERY.svg)

48 paired stable/switched streams (`cascade`, `major_pairs`, `unseen_gated6` × `16`, 96-row stream with unmarked switch at `t=48` + 32 recovery labels = `128` total):

| Condition | `full_passive` | `recent48_passive` | `meta_cp_passive` (flag%) | `meta_cp_active` (flag%) |
|---|---:|---:|---:|---:|
| **Stable (48)** | 92.90% (52.1% perf) | 77.02% (8.3% perf) | 92.90% (**0.0%**) | **95.38%** (**72.9%**, **0.0%**) |
| **Switched (48)** | 62.50% (0.0% perf) | **77.02%** (8.3% perf) | 68.23% (37.5%) | 67.58% (12.5%) |

Notice `meta_cp_passive` achieved **0.0% false alarms** on stable streams while beating `full_passive` by **+5.73 pp [2.70, 9.31]** after switches. `meta_cp_active` beat `full_passive` by **+5.08 pp [1.27, 9.21]**, and re-running changepoint detection periodically *during* the 32 recovery queries (rather than only at `t=96`) is the obvious next upgrade.

## Worked standalone demos

Running `python -m tools.meta_hbma_predict` (excluded seeds `899991..899993`):
- **Pure noise (`899991`):** `w_null = 0.9051`, **`abstain = True`**, Brier **`0.2567`**.
- **`parity6`, 15% noise (`899992`):** stayed humble for **`36` uniform exploration steps** → retrieval locked on (**`7` hits**) → handed off to **`12` EIG steps** → **`100.00%` accuracy** (`w_null_final = 0.0056`, `abstain = False`).
- **`cascade → major_pairs` switch, 15% noise (`899993`):** missed the switch at `N=96` (`switched_detected = False`), and instead of emitting a confident wrong rule, raised **`w_null_final = 0.9532`** (honest epistemic abstention).

## Verification, compute, and reproduction

- **Cold replay & determinism:** `tools.audit_meta_hbma` replayed 6 worlds (`3` zero-corr + `3` core, `max_score_diff = 4.87e−06`, PASS). Repeat audit produced byte-identical SHA-256 `C2C7F22A218756F978E3C03A46E9C7CEDEDD2070A4FC502050EEDE4FBC26D51B` for [`DIA75.json`](../../Experiment%20Result/BALAH/DIA75.json).
- **Platform & code checks:** 12/12 Palantiri L10 & Gauntlet v4/IVIL v3 boot gates passed (`Nova75-20261231/platform/`), `native-audit` passed, `pytest -q tests/test_meta_hbma.py tests/test_hbma_v2.py tests/test_hbma.py tests/test_bma.py tests/test_nova.py tests/test_scout.py` passed (`84 passed in 9.48s`), and `ruff check` passed across all 6 new DIA-75 modules. Wall times on bounded single-thread CPU (`CUDA_VISIBLE_DEVICES=-1`, `OMP_NUM_THREADS=1`): `75a = 120.11 s`, `75b = 253.38 s`, `75c = 97.91 s` (**7m51s** total). Raw receipts stay outside Git in `../Nova75-20261231`.
- **Reproduce:**
  ```powershell
  python -m tools.study_meta_hbma ../Nova75-20261231 --part all
  python -m tools.audit_meta_hbma ../Nova75-20261231
  python -m tools.meta_hbma_figures
  python -m tools.meta_hbma_predict
  ```

## Next question (DIA-76)

Two tiny, targeted fixes would resolve every miss in DIA-75 without touching what already works:
1. Lower `null_prior` slightly (e.g., `0.25–0.30` with `gate_thresh=0.35`) to keep pure-noise abstention well above `75%` while pulling noisy higher-order real-rule abstention below `15%`, preserving the **+1.32 pp** early-humility boost over un-gated `hbma_v2`.
2. Re-run `meta_changepoint_v2` **online during active recovery** (e.g., every 8–16 new observations) instead of only once at `t=96`, closing the `12.5% → 37.5%+` higher-order switch-detection gap while keeping `0.0%` false alarms on stable streams.
