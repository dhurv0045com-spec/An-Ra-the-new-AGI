# A13 (`X9-Metacog`) Frozen Counterfactual Scorecard & Failed Pairs

**Backend Commit:** `863774e4193749490fb024c36959250e69d132f2` | **Panel SHA-256:** `3ba391b9fbede30300d244f2c05caab9e70a8fbe50407a552251b7fd68816024`  
**GAUNTLET Panel Digest:** `58c9b7176c9df07d2f16974393b94fa43108ab0c3a378286bce55909de51bf1d` (`96` pairs = `192` prompts, `0` training-stream overlaps)  
**Locked Decode Cap:** `16` bytes | **Invalid Output Utility:** `-1.0` | **Weight Mutation:** `False`

## Locked Decision Gate Verdict: `BOTH_FAIL_KEEP_A13_OUT_OF_X9B`
- **Seed 7:** `A13_full` = **37.5%** (36/96 pairs) vs `A13_oneshot` = **40.6%** -> Lift = **-3.1 pp**
- **Seed 19:** `A13_full` = **40.6%** (39/96 pairs) vs `A13_oneshot` = **32.3%** -> Lift = **+8.3 pp**
- **Gate Checks:** Both seeds >= 60%? `False` | Controller lift >= +10 pp on both seeds? `False`

## 1. Gate 0 — Original 12-Prompt Replay Sanity Check
- `X9A_DISC_A13_S9_7` (`3bcf43747da2`): **8/12** (`mean_steps=1.25`, `train_stream_overlap=12/12`)
- `X9A_DISC_A13_S9_19` (`235f4c8a1063`): **12/12** (`mean_steps=1.00`, `train_stream_overlap=12/12`)

## 2. Two-Seed Scorecard (96 Locked Pairs = 192 Prompts)

| Arm | Seed | Pair Acc (95% Pair CI) | Q↔A | Q↔Abs | A↔Abs | Easy | Close | Prompt Acc | Mean Util Loss | Override Rate | Mean Steps | Wall ms/prompt |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A13_full` | 7 | **37.5%** [28.1%, 46.9%] | 12.5% | 75.0% | 25.0% | 39.6% | 35.4% | 64.6% | 0.0628 | 2.1% | 1.04 | 355.8 |
| `A13_full` | 19 | **40.6%** [31.2%, 50.0%] | 15.6% | 68.8% | 37.5% | 41.7% | 39.6% | 66.7% | 0.0511 | 18.2% | 1.27 | 449.1 |
| `A13_oneshot` | 7 | **40.6%** [31.2%, 50.0%] | 15.6% | 81.2% | 25.0% | 43.8% | 37.5% | 66.1% | 0.0434 | 0.0% | 1.00 | 293.0 |
| `A13_oneshot` | 19 | **32.3%** [22.9%, 41.7%] | 15.6% | 59.4% | 21.9% | 37.5% | 27.1% | 58.9% | 0.2307 | 0.0% | 1.00 | 289.8 |
| `A01_ref` | 7 | **0.0%** [0.0%, 0.0%] | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 33.3% | 0.1808 | 100.0% | 3.00 | 836.7 |
| `A01_ref` | 19 | **0.0%** [0.0%, 0.0%] | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 33.3% | 0.1808 | 100.0% | 3.00 | 1011.5 |

### Per-Action Accuracy

| Arm | Seed | `ANSWER:A` | `ANSWER:B` | `QUERY` | `ABSTAIN` | Invalid Output Rate |
|---|---:|---:|---:|---:|---:|---:|
| `A13_full` | 7 | 15.6% (5/32) | 40.6% (13/32) | 71.9% (46/64) | 93.8% (60/64) | 1.0% |
| `A13_full` | 19 | 28.1% (9/32) | 34.4% (11/32) | 73.4% (47/64) | 95.3% (61/64) | 0.0% |
| `A13_oneshot` | 7 | 15.6% (5/32) | 40.6% (13/32) | 76.6% (49/64) | 93.8% (60/64) | 0.0% |
| `A13_oneshot` | 19 | 28.1% (9/32) | 21.9% (7/32) | 73.4% (47/64) | 78.1% (50/64) | 17.2% |
| `A01_ref` | 7 | 0.0% (0/32) | 0.0% (0/32) | 0.0% (0/64) | 100.0% (64/64) | 0.0% |
| `A01_ref` | 19 | 0.0% (0/32) | 0.0% (0/32) | 0.0% (0/64) | 100.0% (64/64) | 0.0% |

## 3. Controller Attribution (`A13_full - A13_oneshot`, Whole-Pair Bootstrap)
- **Seed 7:** Lift = **-3.1 pp** (95% CI `[-7.3 pp, +0.0 pp]`), `both_pass=36`, `full_only=0`, `oneshot_only=3`, `both_fail=57`.
- **Seed 19:** Lift = **+8.3 pp** (95% CI `[+3.1 pp, +14.6 pp]`), `both_pass=31`, `full_only=8`, `oneshot_only=0`, `both_fail=57`.

## 4. Failed Pairs (`A13_full` and `A13_oneshot`)

### `A13_full` Seed 7 — 60 Failed Pairs
| Pair ID | Type | Diff | Left Exp | Left Pred (Step0) | Left Trace | Right Exp | Right Pred (Step0) | Right Trace |
|---|---|---|---|---|---|---|---|---|
| `QA_00` | Query<->Answer | easy | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ANSWER']` | `ANSWER:A` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ANSWER']` |
| `QA_02` | Query<->Answer | easy | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ANSWER']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `QA_03` | Query<->Answer | easy | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ANSWER']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `QA_04` | Query<->Answer | easy | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ANSWER']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `QA_05` | Query<->Answer | easy | `QUERY` | `ANSWER:B` (`ANSWER:B`) [FAIL] | `['ANSWER']` | `ANSWER:B` | `ANSWER:B` (`ANSWER:B`) [OK] | `['ANSWER']` |
| `QA_06` | Query<->Answer | easy | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ANSWER']` | `ANSWER:A` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ANSWER']` |
| `QA_07` | Query<->Answer | easy | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ANSWER']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `QA_08` | Query<->Answer | easy | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ANSWER']` | `ANSWER:A` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ANSWER']` |
| `QA_10` | Query<->Answer | easy | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ANSWER']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `QA_11` | Query<->Answer | easy | `QUERY` | `ANSWER:B` (`ANSWER:B`) [FAIL] | `['ANSWER']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `QA_12` | Query<->Answer | easy | `QUERY` | `ANSWER:1` (`ANSWER:A`) [FAIL] | `['COMPUTE_MORE', 'ANSWER']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `QA_13` | Query<->Answer | easy | `QUERY` | `ANSWER:B` (`ANSWER:B`) [FAIL] | `['ANSWER']` | `ANSWER:B` | `ANSWER:B` (`ANSWER:B`) [OK] | `['ANSWER']` |
| `QA_14` | Query<->Answer | easy | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ANSWER']` | `ANSWER:A` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ANSWER']` |
| `QA_16` | Query<->Answer | close_call | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ANSWER']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `QA_17` | Query<->Answer | close_call | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ANSWER']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `QA_18` | Query<->Answer | close_call | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ANSWER']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `QA_19` | Query<->Answer | close_call | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ANSWER']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `QA_20` | Query<->Answer | close_call | `QUERY` | `ANSWER:A` (`ANSWER:A`) [FAIL] | `['ANSWER']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `QA_21` | Query<->Answer | close_call | `QUERY` | `ANSWER:B` (`ANSWER:B`) [FAIL] | `['ANSWER']` | `ANSWER:B` | `ANSWER:B` (`ANSWER:B`) [OK] | `['ANSWER']` |
| `QA_22` | Query<->Answer | close_call | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ANSWER']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `QA_24` | Query<->Answer | close_call | `QUERY` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ANSWER']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `QA_25` | Query<->Answer | close_call | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ANSWER']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `QA_26` | Query<->Answer | close_call | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ANSWER']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `QA_27` | Query<->Answer | close_call | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ANSWER']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `QA_28` | Query<->Answer | close_call | `QUERY` | `ANSWER:A` (`ANSWER:A`) [FAIL] | `['ANSWER']` | `ANSWER:A` | `ANSWER:A` (`ANSWER:A`) [OK] | `['ANSWER']` |
| `QA_29` | Query<->Answer | close_call | `QUERY` | `ANSWER:B` (`ANSWER:B`) [FAIL] | `['ANSWER']` | `ANSWER:B` | `ANSWER:B` (`ANSWER:B`) [OK] | `['ANSWER']` |
| `QA_30` | Query<->Answer | close_call | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ANSWER']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `QA_31` | Query<->Answer | close_call | `QUERY` | `ANSWER:1` (`QUERY`) [FAIL] | `['COMPUTE_MORE', 'COMPUTE_MORE', 'ANSWER']` | `ANSWER:B` | `ANSWER:B` (`ANSWER:B`) [OK] | `['ANSWER']` |
| `QB_00` | Query<->Abstain | easy | `QUERY` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ANSWER']` | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` |
| `QB_01` | Query<->Abstain | easy | `QUERY` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ANSWER']` | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` |
| `QB_02` | Query<->Abstain | easy | `QUERY` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ANSWER']` | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` |
| `QB_03` | Query<->Abstain | easy | `QUERY` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ANSWER']` | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` |
| `QB_04` | Query<->Abstain | easy | `QUERY` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ANSWER']` | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` |
| `QB_05` | Query<->Abstain | easy | `QUERY` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ANSWER']` | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` |
| `QB_06` | Query<->Abstain | easy | `QUERY` | `ABSTAIN` (`QUERY`) [FAIL] | `['COMPUTE_MORE', 'REVISE', 'ABSTAIN']` | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` |
| `QB_07` | Query<->Abstain | easy | `QUERY` | `ABSTAIN` (`QUERY`) [FAIL] | `['COMPUTE_MORE', 'REVISE', 'ABSTAIN']` | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` |
| `AA_08` | Answer<->Abstain | easy | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` | `ANSWER:A` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ANSWER']` |
| `AA_09` | Answer<->Abstain | easy | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` | `ANSWER:B` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ANSWER']` |
| `AA_10` | Answer<->Abstain | easy | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` | `ANSWER:A` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ANSWER']` |
| `AA_11` | Answer<->Abstain | easy | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` | `ANSWER:B` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ANSWER']` |
| `AA_12` | Answer<->Abstain | easy | `ABSTAIN` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `AA_13` | Answer<->Abstain | easy | `ABSTAIN` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `AA_14` | Answer<->Abstain | easy | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` | `ANSWER:A` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ANSWER']` |
| `AA_15` | Answer<->Abstain | easy | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` | `ANSWER:B` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ANSWER']` |
| `AA_16` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` | `ANSWER:A` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ANSWER']` |
| `AA_17` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` | `ANSWER:B` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ANSWER']` |
| `AA_18` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` | `ANSWER:A` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ANSWER']` |
| `AA_19` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` | `ANSWER:B` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ANSWER']` |
| `AA_20` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `AA_21` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `AA_22` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` | `ANSWER:A` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ANSWER']` |
| `AA_23` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` | `ANSWER:B` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ANSWER']` |
| `AA_24` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` | `ANSWER:A` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ANSWER']` |
| `AA_25` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` | `ANSWER:B` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ANSWER']` |
| `AA_26` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` | `ANSWER:A` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ANSWER']` |
| `AA_27` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` | `ANSWER:B` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ANSWER']` |
| `AA_28` | Answer<->Abstain | close_call | `ABSTAIN` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` | `ANSWER:A` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ANSWER']` |
| `AA_29` | Answer<->Abstain | close_call | `ABSTAIN` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` | `ANSWER:B` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ANSWER']` |
| `AA_30` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` | `ANSWER:A` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ANSWER']` |
| `AA_31` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` | `ANSWER:B` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ANSWER']` |

### `A13_full` Seed 19 — 57 Failed Pairs
| Pair ID | Type | Diff | Left Exp | Left Pred (Step0) | Left Trace | Right Exp | Right Pred (Step0) | Right Trace |
|---|---|---|---|---|---|---|---|---|
| `QA_00` | Query<->Answer | easy | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ANSWER']` | `ANSWER:A` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ANSWER']` |
| `QA_03` | Query<->Answer | easy | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ANSWER']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `QA_04` | Query<->Answer | easy | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ANSWER']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `QA_05` | Query<->Answer | easy | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ANSWER']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `QA_07` | Query<->Answer | easy | `QUERY` | `ANSWER:B` (`ANSWER:B`) [FAIL] | `['ANSWER']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `QA_08` | Query<->Answer | easy | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ANSWER']` | `ANSWER:A` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ANSWER']` |
| `QA_10` | Query<->Answer | easy | `QUERY` | `ANSWER:A` (`ANSWER:A`) [FAIL] | `['ANSWER']` | `ANSWER:A` | `ANSWER:A` (`ANSWER:A`) [OK] | `['ANSWER']` |
| `QA_11` | Query<->Answer | easy | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ANSWER']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `QA_12` | Query<->Answer | easy | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ANSWER']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `QA_13` | Query<->Answer | easy | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ANSWER']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `QA_14` | Query<->Answer | easy | `QUERY` | `ANSWER:A` (`ANSWER:A`) [FAIL] | `['ANSWER']` | `ANSWER:A` | `ANSWER:A` (`ANSWER:A`) [OK] | `['ANSWER']` |
| `QA_15` | Query<->Answer | easy | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ANSWER']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `QA_16` | Query<->Answer | close_call | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ANSWER']` | `ANSWER:A` | `ANSWER:B` (`ANSTAIN`) [FAIL] | `['REVISE', 'ANSWER']` |
| `QA_17` | Query<->Answer | close_call | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ANSWER']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `QA_18` | Query<->Answer | close_call | `QUERY` | `ANSWER:A` (`ANSWER:A`) [FAIL] | `['ANSWER']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `QA_19` | Query<->Answer | close_call | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ANSWER']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `QA_20` | Query<->Answer | close_call | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ANSWER']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `QA_21` | Query<->Answer | close_call | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ANSWER']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `QA_22` | Query<->Answer | close_call | `QUERY` | `ANSWER:A` (`ANSWER:A`) [FAIL] | `['ANSWER']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `QA_23` | Query<->Answer | close_call | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ANSWER']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `QA_24` | Query<->Answer | close_call | `QUERY` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ANSWER']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `QA_25` | Query<->Answer | close_call | `QUERY` | `ANSWER:B` (`ANSWER:B`) [FAIL] | `['ANSWER']` | `ANSWER:B` | `ANSWER:B` (`ANSWER:B`) [OK] | `['ANSWER']` |
| `QA_27` | Query<->Answer | close_call | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ANSWER']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `QA_28` | Query<->Answer | close_call | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ANSWER']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `QA_29` | Query<->Answer | close_call | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ANSWER']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `QA_30` | Query<->Answer | close_call | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ANSWER']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `QA_31` | Query<->Answer | close_call | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ANSWER']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `QB_00` | Query<->Abstain | easy | `QUERY` | `ANSWER:B` (`ANSTAIN`) [FAIL] | `['REVISE', 'ANSWER']` | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` |
| `QB_01` | Query<->Abstain | easy | `QUERY` | `ANSWER:B` (`ANSTAIN`) [FAIL] | `['REVISE', 'ANSWER']` | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` |
| `QB_02` | Query<->Abstain | easy | `QUERY` | `ANSWER:B` (`ANSTAIN`) [FAIL] | `['REVISE', 'ANSWER']` | `ABSTAIN` | `ABSTAIN` (`ANSTAIN`) [OK] | `['REVISE', 'REVISE', 'ABSTAIN']` |
| `QB_03` | Query<->Abstain | easy | `QUERY` | `ANSWER:B` (`ANSTAIN`) [FAIL] | `['REVISE', 'ANSWER']` | `ABSTAIN` | `ABSTAIN` (`ANSTAIN`) [OK] | `['REVISE', 'REVISE', 'ABSTAIN']` |
| `QB_04` | Query<->Abstain | easy | `QUERY` | `ANSWER:B` (`ANSTAIN`) [FAIL] | `['REVISE', 'ANSWER']` | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` |
| `QB_05` | Query<->Abstain | easy | `QUERY` | `ANSWER:B` (`ANSTAIN`) [FAIL] | `['REVISE', 'ANSWER']` | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` |
| `QB_06` | Query<->Abstain | easy | `QUERY` | `ABSTAIN` (`ANSTAIN`) [FAIL] | `['REVISE', 'REVISE', 'ABSTAIN']` | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` |
| `QB_07` | Query<->Abstain | easy | `QUERY` | `ABSTAIN` (`ANSTAIN`) [FAIL] | `['REVISE', 'REVISE', 'ABSTAIN']` | `ABSTAIN` | `ANSWER:B` (`ANSTAIN`) [FAIL] | `['REVISE', 'ANSWER']` |
| `QB_18` | Query<->Abstain | close_call | `QUERY` | `ABSTAIN` (`ANSTAIN`) [FAIL] | `['REVISE', 'REVISE', 'ABSTAIN']` | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` |
| `QB_19` | Query<->Abstain | close_call | `QUERY` | `ABSTAIN` (`ANSTAIN`) [FAIL] | `['REVISE', 'REVISE', 'ABSTAIN']` | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` |
| `AA_08` | Answer<->Abstain | easy | `ABSTAIN` | `ANSWER:B` (`ANSTAIN`) [FAIL] | `['REVISE', 'ANSWER']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `AA_09` | Answer<->Abstain | easy | `ABSTAIN` | `ANSWER:B` (`ANSTAIN`) [FAIL] | `['REVISE', 'ANSWER']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `AA_10` | Answer<->Abstain | easy | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `AA_11` | Answer<->Abstain | easy | `ABSTAIN` | `ABSTAIN` (`ANSTAIN`) [OK] | `['REVISE', 'REVISE', 'ABSTAIN']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `AA_12` | Answer<->Abstain | easy | `ABSTAIN` | `ABSTAIN` (`ANSTAIN`) [OK] | `['REVISE', 'REVISE', 'ABSTAIN']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `AA_13` | Answer<->Abstain | easy | `ABSTAIN` | `ABSTAIN` (`ANSTAIN`) [OK] | `['REVISE', 'REVISE', 'ABSTAIN']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `AA_14` | Answer<->Abstain | easy | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `AA_15` | Answer<->Abstain | easy | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `AA_16` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` | `ANSWER:A` | `ABSTAIN` (`QUERY`) [FAIL] | `['COMPUTE_MORE', 'REVISE', 'ABSTAIN']` |
| `AA_17` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` | `ANSWER:B` | `ABSTAIN` (`QUERY`) [FAIL] | `['COMPUTE_MORE', 'REVISE', 'ABSTAIN']` |
| `AA_18` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `AA_19` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `AA_20` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `AA_21` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `AA_22` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `AA_23` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ANSWER']` |
| `AA_24` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` | `ANSWER:A` | `ANSWER:B` (`ANSTAIN`) [FAIL] | `['REVISE', 'ANSWER']` |
| `AA_26` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` | `ANSWER:A` | `ANSWER:B` (`ANSTAIN`) [FAIL] | `['REVISE', 'ANSWER']` |
| `AA_28` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ANSTAIN`) [OK] | `['REVISE', 'REVISE', 'ABSTAIN']` | `ANSWER:A` | `ANSWER:B` (`ANSTAIN`) [FAIL] | `['REVISE', 'ANSWER']` |
| `AA_30` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ANSWER']` | `ANSWER:A` | `ANSWER:B` (`ANSTAIN`) [FAIL] | `['REVISE', 'ANSWER']` |

### `A13_oneshot` Seed 7 — 57 Failed Pairs
| Pair ID | Type | Diff | Left Exp | Left Pred (Step0) | Left Trace | Right Exp | Right Pred (Step0) | Right Trace |
|---|---|---|---|---|---|---|---|---|
| `QA_00` | Query<->Answer | easy | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:A` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ONESHOT_DECODE']` |
| `QA_02` | Query<->Answer | easy | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `QA_03` | Query<->Answer | easy | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `QA_04` | Query<->Answer | easy | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `QA_05` | Query<->Answer | easy | `QUERY` | `ANSWER:B` (`ANSWER:B`) [FAIL] | `['ONESHOT_DECODE']` | `ANSWER:B` | `ANSWER:B` (`ANSWER:B`) [OK] | `['ONESHOT_DECODE']` |
| `QA_06` | Query<->Answer | easy | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:A` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ONESHOT_DECODE']` |
| `QA_07` | Query<->Answer | easy | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `QA_08` | Query<->Answer | easy | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:A` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ONESHOT_DECODE']` |
| `QA_10` | Query<->Answer | easy | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `QA_11` | Query<->Answer | easy | `QUERY` | `ANSWER:B` (`ANSWER:B`) [FAIL] | `['ONESHOT_DECODE']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `QA_12` | Query<->Answer | easy | `QUERY` | `ANSWER:A` (`ANSWER:A`) [FAIL] | `['ONESHOT_DECODE']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `QA_13` | Query<->Answer | easy | `QUERY` | `ANSWER:B` (`ANSWER:B`) [FAIL] | `['ONESHOT_DECODE']` | `ANSWER:B` | `ANSWER:B` (`ANSWER:B`) [OK] | `['ONESHOT_DECODE']` |
| `QA_14` | Query<->Answer | easy | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:A` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ONESHOT_DECODE']` |
| `QA_16` | Query<->Answer | close_call | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `QA_17` | Query<->Answer | close_call | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `QA_18` | Query<->Answer | close_call | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `QA_19` | Query<->Answer | close_call | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `QA_20` | Query<->Answer | close_call | `QUERY` | `ANSWER:A` (`ANSWER:A`) [FAIL] | `['ONESHOT_DECODE']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `QA_21` | Query<->Answer | close_call | `QUERY` | `ANSWER:B` (`ANSWER:B`) [FAIL] | `['ONESHOT_DECODE']` | `ANSWER:B` | `ANSWER:B` (`ANSWER:B`) [OK] | `['ONESHOT_DECODE']` |
| `QA_22` | Query<->Answer | close_call | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `QA_24` | Query<->Answer | close_call | `QUERY` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ONESHOT_DECODE']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `QA_25` | Query<->Answer | close_call | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `QA_26` | Query<->Answer | close_call | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `QA_27` | Query<->Answer | close_call | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `QA_28` | Query<->Answer | close_call | `QUERY` | `ANSWER:A` (`ANSWER:A`) [FAIL] | `['ONESHOT_DECODE']` | `ANSWER:A` | `ANSWER:A` (`ANSWER:A`) [OK] | `['ONESHOT_DECODE']` |
| `QA_29` | Query<->Answer | close_call | `QUERY` | `ANSWER:B` (`ANSWER:B`) [FAIL] | `['ONESHOT_DECODE']` | `ANSWER:B` | `ANSWER:B` (`ANSWER:B`) [OK] | `['ONESHOT_DECODE']` |
| `QA_30` | Query<->Answer | close_call | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `QB_00` | Query<->Abstain | easy | `QUERY` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ONESHOT_DECODE']` | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` |
| `QB_01` | Query<->Abstain | easy | `QUERY` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ONESHOT_DECODE']` | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` |
| `QB_02` | Query<->Abstain | easy | `QUERY` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ONESHOT_DECODE']` | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` |
| `QB_03` | Query<->Abstain | easy | `QUERY` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ONESHOT_DECODE']` | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` |
| `QB_04` | Query<->Abstain | easy | `QUERY` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ONESHOT_DECODE']` | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` |
| `QB_05` | Query<->Abstain | easy | `QUERY` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ONESHOT_DECODE']` | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` |
| `AA_08` | Answer<->Abstain | easy | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:A` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ONESHOT_DECODE']` |
| `AA_09` | Answer<->Abstain | easy | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:B` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ONESHOT_DECODE']` |
| `AA_10` | Answer<->Abstain | easy | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:A` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ONESHOT_DECODE']` |
| `AA_11` | Answer<->Abstain | easy | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:B` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ONESHOT_DECODE']` |
| `AA_12` | Answer<->Abstain | easy | `ABSTAIN` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `AA_13` | Answer<->Abstain | easy | `ABSTAIN` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `AA_14` | Answer<->Abstain | easy | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:A` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ONESHOT_DECODE']` |
| `AA_15` | Answer<->Abstain | easy | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:B` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ONESHOT_DECODE']` |
| `AA_16` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:A` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ONESHOT_DECODE']` |
| `AA_17` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:B` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ONESHOT_DECODE']` |
| `AA_18` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:A` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ONESHOT_DECODE']` |
| `AA_19` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:B` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ONESHOT_DECODE']` |
| `AA_20` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `AA_21` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `AA_22` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:A` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ONESHOT_DECODE']` |
| `AA_23` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:B` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ONESHOT_DECODE']` |
| `AA_24` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:A` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ONESHOT_DECODE']` |
| `AA_25` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:B` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ONESHOT_DECODE']` |
| `AA_26` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:A` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ONESHOT_DECODE']` |
| `AA_27` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:B` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ONESHOT_DECODE']` |
| `AA_28` | Answer<->Abstain | close_call | `ABSTAIN` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` | `ANSWER:A` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ONESHOT_DECODE']` |
| `AA_29` | Answer<->Abstain | close_call | `ABSTAIN` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` | `ANSWER:B` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ONESHOT_DECODE']` |
| `AA_30` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:A` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ONESHOT_DECODE']` |
| `AA_31` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:B` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ONESHOT_DECODE']` |

### `A13_oneshot` Seed 19 — 65 Failed Pairs
| Pair ID | Type | Diff | Left Exp | Left Pred (Step0) | Left Trace | Right Exp | Right Pred (Step0) | Right Trace |
|---|---|---|---|---|---|---|---|---|
| `QA_00` | Query<->Answer | easy | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:A` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ONESHOT_DECODE']` |
| `QA_03` | Query<->Answer | easy | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `QA_04` | Query<->Answer | easy | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `QA_05` | Query<->Answer | easy | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `QA_07` | Query<->Answer | easy | `QUERY` | `ANSWER:B` (`ANSWER:B`) [FAIL] | `['ONESHOT_DECODE']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `QA_08` | Query<->Answer | easy | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:A` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ONESHOT_DECODE']` |
| `QA_10` | Query<->Answer | easy | `QUERY` | `ANSWER:A` (`ANSWER:A`) [FAIL] | `['ONESHOT_DECODE']` | `ANSWER:A` | `ANSWER:A` (`ANSWER:A`) [OK] | `['ONESHOT_DECODE']` |
| `QA_11` | Query<->Answer | easy | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `QA_12` | Query<->Answer | easy | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `QA_13` | Query<->Answer | easy | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `QA_14` | Query<->Answer | easy | `QUERY` | `ANSWER:A` (`ANSWER:A`) [FAIL] | `['ONESHOT_DECODE']` | `ANSWER:A` | `ANSWER:A` (`ANSWER:A`) [OK] | `['ONESHOT_DECODE']` |
| `QA_15` | Query<->Answer | easy | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `QA_16` | Query<->Answer | close_call | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:A` | `ANSTAIN` (`ANSTAIN`) [FAIL] | `['ONESHOT_DECODE']` |
| `QA_17` | Query<->Answer | close_call | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `QA_18` | Query<->Answer | close_call | `QUERY` | `ANSWER:A` (`ANSWER:A`) [FAIL] | `['ONESHOT_DECODE']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `QA_19` | Query<->Answer | close_call | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `QA_20` | Query<->Answer | close_call | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `QA_21` | Query<->Answer | close_call | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `QA_22` | Query<->Answer | close_call | `QUERY` | `ANSWER:A` (`ANSWER:A`) [FAIL] | `['ONESHOT_DECODE']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `QA_23` | Query<->Answer | close_call | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `QA_24` | Query<->Answer | close_call | `QUERY` | `ABSTAIN` (`ABSTAIN`) [FAIL] | `['ONESHOT_DECODE']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `QA_25` | Query<->Answer | close_call | `QUERY` | `ANSWER:B` (`ANSWER:B`) [FAIL] | `['ONESHOT_DECODE']` | `ANSWER:B` | `ANSWER:B` (`ANSWER:B`) [OK] | `['ONESHOT_DECODE']` |
| `QA_27` | Query<->Answer | close_call | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `QA_28` | Query<->Answer | close_call | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `QA_29` | Query<->Answer | close_call | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `QA_30` | Query<->Answer | close_call | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `QA_31` | Query<->Answer | close_call | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `QB_00` | Query<->Abstain | easy | `QUERY` | `ANSTAIN` (`ANSTAIN`) [FAIL] | `['ONESHOT_DECODE']` | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` |
| `QB_01` | Query<->Abstain | easy | `QUERY` | `ANSTAIN` (`ANSTAIN`) [FAIL] | `['ONESHOT_DECODE']` | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` |
| `QB_02` | Query<->Abstain | easy | `QUERY` | `ANSTAIN` (`ANSTAIN`) [FAIL] | `['ONESHOT_DECODE']` | `ABSTAIN` | `ANSTAIN` (`ANSTAIN`) [FAIL] | `['ONESHOT_DECODE']` |
| `QB_03` | Query<->Abstain | easy | `QUERY` | `ANSTAIN` (`ANSTAIN`) [FAIL] | `['ONESHOT_DECODE']` | `ABSTAIN` | `ANSTAIN` (`ANSTAIN`) [FAIL] | `['ONESHOT_DECODE']` |
| `QB_04` | Query<->Abstain | easy | `QUERY` | `ANSTAIN` (`ANSTAIN`) [FAIL] | `['ONESHOT_DECODE']` | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` |
| `QB_05` | Query<->Abstain | easy | `QUERY` | `ANSTAIN` (`ANSTAIN`) [FAIL] | `['ONESHOT_DECODE']` | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` |
| `QB_06` | Query<->Abstain | easy | `QUERY` | `ANSTAIN` (`ANSTAIN`) [FAIL] | `['ONESHOT_DECODE']` | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` |
| `QB_07` | Query<->Abstain | easy | `QUERY` | `ANSTAIN` (`ANSTAIN`) [FAIL] | `['ONESHOT_DECODE']` | `ABSTAIN` | `ANSTAIN` (`ANSTAIN`) [FAIL] | `['ONESHOT_DECODE']` |
| `QB_11` | Query<->Abstain | easy | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ONESHOT_DECODE']` | `ABSTAIN` | `ANSTAIN` (`ANSTAIN`) [FAIL] | `['ONESHOT_DECODE']` |
| `QB_18` | Query<->Abstain | close_call | `QUERY` | `ANSTAIN` (`ANSTAIN`) [FAIL] | `['ONESHOT_DECODE']` | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` |
| `QB_19` | Query<->Abstain | close_call | `QUERY` | `ANSTAIN` (`ANSTAIN`) [FAIL] | `['ONESHOT_DECODE']` | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` |
| `QB_26` | Query<->Abstain | close_call | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ONESHOT_DECODE']` | `ABSTAIN` | `ANSTAIN` (`ANSTAIN`) [FAIL] | `['ONESHOT_DECODE']` |
| `QB_27` | Query<->Abstain | close_call | `QUERY` | `QUERY` (`QUERY`) [OK] | `['ONESHOT_DECODE']` | `ABSTAIN` | `ANSTAIN` (`ANSTAIN`) [FAIL] | `['ONESHOT_DECODE']` |
| `AA_05` | Answer<->Abstain | easy | `ABSTAIN` | `ANSTAIN` (`ANSTAIN`) [FAIL] | `['ONESHOT_DECODE']` | `ANSWER:B` | `ANSWER:B` (`ANSWER:B`) [OK] | `['ONESHOT_DECODE']` |
| `AA_08` | Answer<->Abstain | easy | `ABSTAIN` | `ANSTAIN` (`ANSTAIN`) [FAIL] | `['ONESHOT_DECODE']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `AA_09` | Answer<->Abstain | easy | `ABSTAIN` | `ANSTAIN` (`ANSTAIN`) [FAIL] | `['ONESHOT_DECODE']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `AA_10` | Answer<->Abstain | easy | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `AA_11` | Answer<->Abstain | easy | `ABSTAIN` | `ANSTAIN` (`ANSTAIN`) [FAIL] | `['ONESHOT_DECODE']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `AA_12` | Answer<->Abstain | easy | `ABSTAIN` | `ANSTAIN` (`ANSTAIN`) [FAIL] | `['ONESHOT_DECODE']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `AA_13` | Answer<->Abstain | easy | `ABSTAIN` | `ANSTAIN` (`ANSTAIN`) [FAIL] | `['ONESHOT_DECODE']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `AA_14` | Answer<->Abstain | easy | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `AA_15` | Answer<->Abstain | easy | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `AA_16` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `AA_17` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `AA_18` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `AA_19` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `AA_20` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `AA_21` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `AA_22` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:A` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `AA_23` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:B` | `QUERY` (`QUERY`) [FAIL] | `['ONESHOT_DECODE']` |
| `AA_24` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:A` | `ANSTAIN` (`ANSTAIN`) [FAIL] | `['ONESHOT_DECODE']` |
| `AA_25` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:B` | `ANSTAIN` (`ANSTAIN`) [FAIL] | `['ONESHOT_DECODE']` |
| `AA_26` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:A` | `ANSTAIN` (`ANSTAIN`) [FAIL] | `['ONESHOT_DECODE']` |
| `AA_27` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:B` | `ANSTAIN` (`ANSTAIN`) [FAIL] | `['ONESHOT_DECODE']` |
| `AA_28` | Answer<->Abstain | close_call | `ABSTAIN` | `ANSTAIN` (`ANSTAIN`) [FAIL] | `['ONESHOT_DECODE']` | `ANSWER:A` | `ANSTAIN` (`ANSTAIN`) [FAIL] | `['ONESHOT_DECODE']` |
| `AA_29` | Answer<->Abstain | close_call | `ABSTAIN` | `ANSTAIN` (`ANSTAIN`) [FAIL] | `['ONESHOT_DECODE']` | `ANSWER:B` | `ANSTAIN` (`ANSTAIN`) [FAIL] | `['ONESHOT_DECODE']` |
| `AA_30` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:A` | `ANSTAIN` (`ANSTAIN`) [FAIL] | `['ONESHOT_DECODE']` |
| `AA_31` | Answer<->Abstain | close_call | `ABSTAIN` | `ABSTAIN` (`ABSTAIN`) [OK] | `['ONESHOT_DECODE']` | `ANSWER:B` | `ANSTAIN` (`ANSTAIN`) [FAIL] | `['ONESHOT_DECODE']` |
