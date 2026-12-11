# A13 (`X9-Metacog`) Frozen Inference Repair & Confirmation Report

- **Runner:** `tools/a13_inference_repair.py` | **Execution Device:** `CPU` (`cuda_available=False` — no GPU execution claimed)
- **Backend Source Commit:** `863774e4193749490fb024c36959250e69d132f2` | **Repo HEAD:** `f833bbe297c607399d62f70b09ac4889eb7f0fb4`
- **Dev Panel SHA-256:** `3ba391b9fbede30300d244f2c05caab9e70a8fbe50407a552251b7fd68816024` | **Confirm Panel SHA-256:** `b52b9a3b02f0a51fdcbfa5df68632c1d849dea5c408e525cd87e3d2d808b4df6` (`Gauntlet digest: 80e1855cf8160c48f5d5ddffbe32000c31d989b33979b25ad62181970206699f`)
- **Frozen Weight Mutation:** `False`

## Blunt Verdict: `FORMAT_FIXED_ONLY`
- **Nominated Policy (Locked on Dev before Confirmation):** `conf_retry_4cand` (`tau_dev=0.4`)
- **Recommendation:** `KEEP_REPAIR_AS_ENGINEERING_ONLY_KEEP_A13_OUT_OF_X9B_PROPOSE_REMOVE_HALT_LOSS_CONTROL`
- **Promotion Gate:** Both seeds >= 60%? `False` (`s7=19.8%`, `s19=13.5%`) | Lift >= +10 pp vs oneshot on both seeds? `False` (`s7=-2.1 pp`, `s19=+4.2 pp`) | Beats simpler `legal_4cand_decoder` on both seeds? `False` (`l4 s7=21.9%`, `l4 s19=16.7%`)

## 1. Stage 1 Reproduction Gate (Frozen `863774e4`)
- **Old-12 Regression:** Stock `8/12` (s7), `12/12` (s19); One-shot `11/12` (s7), `12/12` (s19); Step-0 Parity: `12/12` both seeds.
- **Published Dev-96:** Stock `36/96` (s7), `39/96` (s19); One-shot `39/96` (s7), `31/96` (s19); Step-0 Parity: `192/192` both seeds.

## 2. Published Dev-96 Policy Comparison (Threshold Tuned & Policy Nominated Here)

| Policy | Seed | Pair Acc (95% CI) | Q↔A | Q↔Abs | A↔Abs | Prompt | Malformed Final | Forced FB | Util Regret | C→W / W→C vs 1shot | Fwd Calls | Decoded Bytes | ms/prompt |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `stock_full` | 7 | **37.5%** (36/96) `[28.1,46.9]` | 12.5% | 75.0% | 25.0% | 64.6% | 2.1% | 1.0% | 0.0742 | 3/0 | 8.8 | 6.7 | 359.3 |
| `stock_full` | 19 | **35.4%** (34/96) `[26.0,44.8]` | 15.6% | 59.4% | 31.2% | 60.9% | 8.9% | 8.9% | 0.1485 | 0/4 | 10.7 | 8.1 | 432.8 |
| `oneshot` | 7 | **40.6%** (39/96) `[31.2,50.0]` | 15.6% | 81.2% | 25.0% | 66.1% | 0.0% | 0.0% | 0.0434 | 0/0 | 7.4 | 6.4 | 287.2 |
| `oneshot` | 19 | **32.3%** (31/96) `[22.9,41.7]` | 15.6% | 59.4% | 21.9% | 58.9% | 17.2% | 0.0% | 0.2307 | 0/0 | 7.2 | 6.2 | 284.5 |
| `invalid_only_retry` | 7 | **40.6%** (39/96) `[31.2,50.0]` | 15.6% | 81.2% | 25.0% | 66.1% | 0.0% | 0.0% | 0.0434 | 0/0 | 7.4 | 6.4 | 297.2 |
| `invalid_only_retry` | 19 | **32.3%** (31/96) `[22.9,41.7]` | 15.6% | 59.4% | 21.9% | 58.9% | 17.2% | 17.2% | 0.2307 | 0/0 | 8.5 | 7.3 | 338.6 |
| `legal_4cand_decoder` | 7 | **40.6%** (39/96) `[31.2,50.0]` | 15.6% | 81.2% | 25.0% | 66.1% | 0.0% | 0.0% | 0.0434 | 0/0 | 1.0 | 6.4 | 100.9 |
| `legal_4cand_decoder` | 19 | **44.8%** (43/96) `[35.4,54.2]` | 15.6% | 75.0% | 43.8% | 70.3% | 0.0% | 0.0% | 0.0413 | 0/22 | 1.0 | 6.3 | 97.6 |
| `invalid_only_then_4cand` | 7 | **40.6%** (39/96) `[31.2,50.0]` | 15.6% | 81.2% | 25.0% | 66.1% | 0.0% | 0.0% | 0.0434 | 0/0 | 7.4 | 6.4 | 304.8 |
| `invalid_only_then_4cand` | 19 | **44.8%** (43/96) `[35.4,54.2]` | 15.6% | 75.0% | 43.8% | 70.3% | 0.0% | 0.0% | 0.0413 | 0/22 | 7.4 | 7.5 | 315.1 |
| `conf_retry_4cand` | 7 | **39.6%** (38/96) `[30.2,49.0]` | 12.5% | 81.2% | 25.0% | 65.6% | 0.0% | 0.0% | 0.0431 | 3/2 | 1.1 | 7.2 | 113.1 |
| `conf_retry_4cand` | 19 | **46.9%** (45/96) `[37.5,56.2]` | 15.6% | 78.1% | 46.9% | 71.4% | 0.0% | 0.0% | 0.0430 | 0/24 | 1.0 | 6.5 | 110.0 |
| `A01_oneshot` *(ref)* | 7 | **0.0%** (0/96) `[0.0,0.0]` | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 0.0% | 1.2808 | 0/0 | 8.0 | 7.2 | 273.9 |
| `A01_oneshot` *(ref)* | 19 | **0.0%** (0/96) `[0.0,0.0]` | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 0.0% | 1.2808 | 0/0 | 16.0 | 16.0 | 551.7 |

## 3. Fresh Confirmation-96 Panel Scorecard (Zero Train + Dev Overlap)

| Policy | Seed | Pair Acc (95% CI) | Q↔A | Q↔Abs | A↔Abs | Prompt | Malformed Final | Forced FB | Util Regret | C→W / W→C vs 1shot | Fwd Calls | Decoded Bytes | ms/prompt |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `stock_full` | 7 | **18.8%** (18/96) `[11.5,27.1]` | 25.0% | 31.2% | 0.0% | 38.0% | 7.3% | 4.7% | 0.1855 | 5/0 | 9.1 | 6.9 | 394.2 |
| `stock_full` | 19 | **9.4%** (9/96) `[4.2,15.6]` | 28.1% | 0.0% | 0.0% | 33.9% | 7.3% | 6.8% | 0.1741 | 0/1 | 10.0 | 7.6 | 393.5 |
| `oneshot` | 7 | **21.9%** (21/96) `[13.5,30.2]` | 34.4% | 31.2% | 0.0% | 40.6% | 0.0% | 0.0% | 0.0944 | 0/0 | 6.6 | 5.6 | 269.4 |
| `oneshot` | 19 | **9.4%** (9/96) `[4.2,15.6]` | 28.1% | 0.0% | 0.0% | 33.3% | 15.6% | 0.0% | 0.2579 | 0/0 | 6.9 | 5.9 | 285.0 |
| `invalid_only_retry` | 7 | **21.9%** (21/96) `[13.5,30.2]` | 34.4% | 31.2% | 0.0% | 40.6% | 0.0% | 0.0% | 0.0944 | 0/0 | 6.6 | 5.6 | 272.6 |
| `invalid_only_retry` | 19 | **9.4%** (9/96) `[4.2,15.6]` | 28.1% | 0.0% | 0.0% | 33.3% | 15.6% | 15.6% | 0.2579 | 0/0 | 8.1 | 6.9 | 343.1 |
| `legal_4cand_decoder` | 7 | **21.9%** (21/96) `[13.5,30.2]` | 34.4% | 31.2% | 0.0% | 40.6% | 0.0% | 0.0% | 0.0944 | 0/0 | 1.0 | 5.6 | 99.8 |
| `legal_4cand_decoder` | 19 | **16.7%** (16/96) `[9.4,24.0]` | 34.4% | 15.6% | 0.0% | 40.6% | 0.0% | 0.0% | 0.0865 | 0/14 | 1.0 | 6.0 | 99.5 |
| `invalid_only_then_4cand` | 7 | **21.9%** (21/96) `[13.5,30.2]` | 34.4% | 31.2% | 0.0% | 40.6% | 0.0% | 0.0% | 0.0944 | 0/0 | 6.6 | 5.6 | 278.5 |
| `invalid_only_then_4cand` | 19 | **16.7%** (16/96) `[9.4,24.0]` | 34.4% | 15.6% | 0.0% | 40.6% | 0.0% | 0.0% | 0.0865 | 0/14 | 7.1 | 7.1 | 297.8 |
| `conf_retry_4cand` | 7 | **19.8%** (19/96) `[12.5,28.1]` | 28.1% | 31.2% | 0.0% | 47.9% | 0.0% | 0.0% | 0.0637 | 4/18 | 1.3 | 7.5 | 134.0 |
| `conf_retry_4cand` | 19 | **13.5%** (13/96) `[7.3,20.8]` | 31.2% | 9.4% | 0.0% | 39.1% | 0.0% | 0.0% | 0.0906 | 0/11 | 1.0 | 6.3 | 104.5 |
| `A01_oneshot` *(ref)* | 7 | **0.0%** (0/96) `[0.0,0.0]` | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 0.0% | 1.2762 | 0/0 | 6.9 | 6.0 | 233.4 |
| `A01_oneshot` *(ref)* | 19 | **0.0%** (0/96) `[0.0,0.0]` | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 0.0% | 1.2762 | 0/0 | 16.0 | 16.0 | 512.9 |

## 4. Confirmation-96 Paired Comparisons (Whole-Pair Bootstrap 95% CI)
- **`nominated_vs_oneshot`:** Seed 7 = **-2.1 pp** `[-6.2, +2.1]` (`a_only=1, b_only=3`) | Seed 19 = **+4.2 pp** `[+1.0, +8.3]` (`a_only=4, b_only=0`)
- **`nominated_vs_legal_4cand`:** Seed 7 = **-2.1 pp** `[-6.2, +2.1]` (`a_only=1, b_only=3`) | Seed 19 = **-3.1 pp** `[-7.3, +0.0]` (`a_only=0, b_only=3`)
- **`legal_4cand_vs_oneshot`:** Seed 7 = **+0.0 pp** `[+0.0, +0.0]` (`a_only=0, b_only=0`) | Seed 19 = **+7.3 pp** `[+3.1, +12.5]` (`a_only=7, b_only=0`)
- **`invalid_only_then_4cand_vs_oneshot`:** Seed 7 = **+0.0 pp** `[+0.0, +0.0]` (`a_only=0, b_only=0`) | Seed 19 = **+7.3 pp** `[+3.1, +12.5]` (`a_only=7, b_only=0`)
- **`conf_retry_4cand_vs_legal_4cand`:** Seed 7 = **-2.1 pp** `[-6.2, +2.1]` (`a_only=1, b_only=3`) | Seed 19 = **-3.1 pp** `[-7.3, +0.0]` (`a_only=0, b_only=3`)

