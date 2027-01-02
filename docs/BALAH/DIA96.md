# DIA-96 | Sharp Multi-Hop Binding & Self-Supervised Byte-Surprise Segmentation

**2 January 2027 · `PROMOTE` `LevelB2_SharpBinding` · `PROMISING` `LevelC2_SurpriseSeg` · Evidence:** [`Experiment Result/Gauntlet/DIA96/summary.json`](../../Experiment%20Result/Gauntlet/DIA96/summary.json)

## Cold Paired Results (Both Sides of Single Edit Correct, 2 Seeds, Disjoint Entity Names)

| Model | Mean | Renamed | Far | 3-Hop | Fork | Prose | Zero-Shot JSON | Unseen Wording |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `LevelB_baseline` (DIA-92, zero `s==k`) | `60.7%` | `98.4%` | `85.9%` | `23.4%` | `51.6%` | `62.5%` | `60.9%` | `42.2%` |
| **`LevelB2_SharpBinding`** (zero `s==k`!) | **`72.1%`** (`+11.4pp`) | **`100.0%`** | **`93.8%`** | **`53.1%`** (`+29.7pp`) | **`62.5%`** | **`71.9%`** | **`71.9%`** | **`51.6%`** |
| `LevelC_RawSlotReader` (DIA-92, no surprise) | `3.1%` | `4.7%` | `0.0%` | `6.2%` | `1.6%` | `7.8%` | `0.0%` | `1.6%` |
| **`LevelC2_SurpriseSeg`** (ZERO parser, surprise seg) | **`14.3%`** (`4.6×`) | **`23.4%`** | **`15.6%`** | **`12.5%`** | **`17.2%`** | **`17.2%`** | `0.0%` | **`14.1%`** |

- **`LevelB2_SharpBinding` (`PROMOTE`):** Multi-scale 1/2/3-gram span encoding + sharp cosine matching hit **`100.0%` on completely unseen renamed keys** with **zero `s == k` string equality** and lifted `3-hop` by **`+29.7pp`** (`23.4% → 53.1%`).
- **`LevelC2_SurpriseSeg` (`PROMISING`):** Adding a self-supervised byte-level next-token surprise loss lifted parser-free performance **`4.6×`** (`3.1% → 14.3%`), confirming boundary surprise is the right signal — though still below `Ctrl_FlatByte` (`24.1%`) on short training.
- **Honest gap (`REVISE`):** Pairing `LevelB2` directly with `DemoConditionedOpInferer` scored `31.2%` on unseen wording (vs `100.0%` with exact `s == k` in `DIA-92`) because soft demo likelihoods flatten the posterior across operations.
