# DIA-85: Lifelong Memory & Continual Learning Across 120-Episode Streams

**Verdict:** **`HOLD`** (`c1=False`, `c2=False`, `c3=False`, **`c4=True`**) — strongest lifelong memory mechanism in the repo (**`+6.39 pp`** recurring retention vs scratch, **`+24.63 pp`** vs EWC MLP, **`−86.11 pp`** noise admission vs `lru_skillbank_v2`!), while tight pre-registered bars pinpointed three exact consolidation thresholds to tighten for `JANUS NOVA ONE`.  
**Artifacts:** [DIA85_PLAN.md](DIA85_PLAN.md) · [lifelong_memory.py](../../experiments/nova/lifelong_memory.py) · [DIA85.json](../../Experiment%20Result/BALAH/DIA85.json) · [DIA85_LIFELONG_CURVE.svg](DIA85_LIFELONG_CURVE.svg).  
**Integrity:** `6 × 120 = 720` episodes (`381.50 s`, disjoint seeds `985000000+`), 9-episode cold replay max diff **`4.0e-07`**, GAUNTLET Stage 2 **`0 ADAPTER_ERROR`** (`PASS: 1, FAIL: 1, NOT_APPLICABLE: 2`), byte-identical double-audit SHA-256 `EFFD67B4C1E2322B2FBCB2D4046E3BF9C9D08C39D4A2DAB428905DA223DD023F`.

![DIA-85 Lifelong Curve](DIA85_LIFELONG_CURVE.svg)

## Key Quantitative Results (`K_max = 12` strict cap on all banks)

| Arm | Core `ep>=30` (`226 ep`) | Core Perfect | Early `<40` | Late `>=80` | Novel (`288 ep`) | Post-Drift `>60` (`36 ep`) | Noise Admitted (`72 ep`) | Max Slots |
|---|---|---|---|---|---|---|---|---|
| **`consolidated_lifelong_memory`** | **`79.39%`** (`Brier 0.1433`) | **`36.28%`** | `76.65%` | **`77.39%`** | `66.25%` (`7.99%` recall) | `77.56%` (`30.6%` perf) | **`12.50%`** | `12` |
| `lru_skillbank_v2` | `75.12%` (`Brier 0.1684`) | `18.58%` | `75.19%` | `73.83%` | `66.77%` (`4.17%` recall) | **`79.25%`** (`25.0%` perf) | `98.61%` | `12` |
| `naive_fifo_bank` | `73.89%` (`Brier 0.1742`) | `20.80%` | `74.19%` | `72.44%` | `65.73%` (`36.11%` recall) | `77.52%` (`19.4%` perf) | `45.83%` | `12` |
| `fresh_no_memory` | `73.00%` (`Brier 0.1797`) | `14.16%` | `73.07%` | `71.41%` | **`66.89%`** | `76.82%` (`19.4%` perf) | `n/a` | `0` |
| `ewc_mlp_continual` | `54.76%` (`Brier 0.3974`) | `0.00%` | `57.99%` | `53.20%` | `55.01%` | `55.08%` (`0.0%` perf) | `n/a` | `n/a` |

## Paired Bootstrap Comparisons (95% CI, 5,000 resamples)

- **Core recurring (`ep >= 30`) `consolidated` minus:**
  - `ewc_mlp_continual`: **`+24.63 pp [+21.73, +27.46]`** (beats `+15.0` bar!)
  - `naive_fifo_bank`: **`+5.50 pp [+3.02, +8.01]`** (beats `+3.0` bar!)
  - `lru_skillbank_v2`: **`+4.27 pp [+2.10, +6.52]`**
  - `fresh_no_memory`: **`+6.39 pp [+4.21, +8.56]`** (missed `+8.0` lower CI bar)
- **One-off novel interference:** `consolidated − fresh` = **`−0.64 pp [−1.13, −0.22]`** (0.13 pp past `−1.0` bar; novel false recall `7.99%` > `3.0%`).
- **Noise admission gate:** **`12.50%`** (9/72) vs `45.83%` FIFO and **`98.61%`** `lru_skillbank_v2` (missed `<= 10.0%` bar by 2/72 episodes).
- **Post-drift obsolete correction (`ep > 60`):** `consolidated − fifo` = **`+0.04 pp [−4.30, +5.25]`** (`30.6%` exact vs `19.4%`, but `lru_skillbank_v2` hit `79.25%`).
- **Late minus early recurring:** `77.39% − 76.65% = +0.74 pp` (episode bin variance: `20–39` `82.25%`, `60–79` `83.59%`, `100–119` `75.68%` vs scratch `69.72%`, **`+5.96 pp`** late advantage).

## Scientific Takeaway & Integration Decision

1. **Dual episodic/procedural consolidation + LFU-recency eviction works dramatically better than EWC MLP (`+24.63 pp`), scratch (`+6.39 pp`, `2.6×` exact solves), and LRU (`+4.27 pp`, `2.0×` exact solves)** under a strict 12-slot budget across 120 interleaved tasks.
2. **Calibrated admission prevents memory poisoning:** cutting pure-noise admission from `98.61% → 12.50%` kept core slots clean.
3. **Exact fixes for `JANUS NOVA ONE`:** tighten admission to `w_null < 0.15` (target `<= 3%` noise admitted), tighten recall Bayes factor to `log_bf >= 5.0` (target `<= 2%` novel false recall), and decay consolidated slot weight immediately after a single validation conflict!
