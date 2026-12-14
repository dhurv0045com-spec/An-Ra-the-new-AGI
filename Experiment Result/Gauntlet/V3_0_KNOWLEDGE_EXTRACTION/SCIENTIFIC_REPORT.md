# GAUNTLET v3.0.0 Scientific Extraction Report (`gauntlet-v3-abb6e43221`)

## 1. Benchmark & Evaluation Independence Contract
- **Engine:** `3.0.0` | **Core Interface:** `2.0.0` | **Scorer:** `gauntlet-scorer-v2.1` | **Ranking Gate:** `COHORT_INCOMPLETE_NO_ARCHITECTURE_RANKING`
- **Decision Benchmark:** `gauntlet-v3.2-anchor` (`v3_decision_fresh_v2`: `fresh_unseen` vs `seen_contrast` strictly separated)
- **Audited Generations:** `{
  "V9": 110,
  "V9.1": 92,
  "X9A": 54
}
`

## 2. Capability & Decision Performance Table (`FreshJ` = `fresh_unseen` only, `SeenJ` = `seen_contrast`)
```text
Checkpoint ID                          | Gen  | Dev    | FreshJ | SeenJ | Regret |  Flip |  Comp |  FewU |      s
-----------------------------------------------------------------------------------------------------------------
X9A_DISC_A01_S9_19                     | X9A  | cpu    |  0.000 | 0.000 |  50.90 | 0.000 | 0.000 | 0.000 |  98.40
X9A_DISC_A02_S9_19                     | X9A  | cpu    |  0.000 | 0.000 |  50.90 | 0.000 | 0.040 | 0.010 |  99.07
X9A_DISC_A05-Sham_S9_19                | X9A  | cpu    |  0.000 | 0.000 |  50.90 | 0.000 | 0.060 | 0.000 | 156.03
X9A_DISC_A13_S9_19                     | X9A  | cpu    |  0.000 | 0.062 |  58.17 | 0.150 | 0.050 | 0.020 | 103.96
X9A_DISC_A15-AdamW_S9_19               | X9A  | cpu    |  0.000 | 0.000 |  50.90 | 0.000 | 0.050 | 0.010 | 249.87
A-full-S1-ce-109                       | V9   | cpu    |  0.050 | 0.000 |  86.19 | 0.267 |  N/A  |  N/A  |   3.60
A-free-S1-ce-109                       | V9   | cpu    |  0.000 | 0.000 |  95.44 | 0.333 |  N/A  |  N/A  |   3.51
core-numeric-223                       | V9.1 | cpu    |  0.050 | 0.062 |  51.85 | 0.600 |  N/A  |  N/A  |  11.38
core-value-223                         | V9.1 | cpu    |  0.400 | 0.562 |  12.38 | 0.200 |  N/A  |  N/A  |  11.45
core-byte_value-223                    | V9.1 | cpu    |  0.050 | 0.125 |  62.00 | 0.500 |  N/A  |  N/A  |   6.53
core-raw-223                           | V9.1 | cpu    |  0.000 | 0.062 | 113.50 | 0.550 |  N/A  |  N/A  |   6.36
core-sham-223                          | V9.1 | cpu    |  0.050 | 0.062 |  29.26 | 0.000 |  N/A  |  N/A  |  11.39
core-numeric-251                       | V9.1 | cpu    |  0.400 | 0.375 |   5.78 | 0.000 |  N/A  |  N/A  |  11.52
core-value-251                         | V9.1 | cpu    |  0.200 | 0.750 |  31.99 | 0.117 |  N/A  |  N/A  |  11.71
core-byte_value-251                    | V9.1 | cpu    |  0.300 | 0.312 |  13.24 | 0.183 |  N/A  |  N/A  |   6.14
core-raw-251                           | V9.1 | cpu    |  0.050 | 0.000 |  99.54 | 0.583 |  N/A  |  N/A  |   6.98
core-sham-251                          | V9.1 | cpu    |  0.100 | 0.062 |  24.82 | 0.000 |  N/A  |  N/A  |  11.38
core-numeric-277                       | V9.1 | cpu    |  0.250 | 0.375 |  35.52 | 0.400 |  N/A  |  N/A  |  11.71
core-value-277                         | V9.1 | cpu    |  0.200 | 0.438 |  63.64 | 0.300 |  N/A  |  N/A  |  11.98
core-byte_value-277                    | V9.1 | cpu    |  0.100 | 0.250 |  27.98 | 0.400 |  N/A  |  N/A  |   6.56
```

## 3. Split-Bound Resource Pareto Frontiers (Within Comparable Interfaces)
- **`V9.1::decision_fresh_unseen`**: frontier=`['core-byte_value-251', 'core-value-223']`, dominated=`['core-numeric-223', 'core-byte_value-223', 'core-raw-223', 'core-sham-223', 'core-numeric-251', 'core-value-251', 'core-raw-251', 'core-sham-251', 'core-numeric-277', 'core-value-277', 'core-byte_value-277']`
- **`V9::decision_fresh_unseen`**: frontier=`['A-full-S1-ce-109']`, dominated=`['A-free-S1-ce-109']`
- **`X9A::decision_fresh_unseen`**: frontier=`['X9A_DISC_A01_S9_19']`, dominated=`['X9A_DISC_A02_S9_19', 'X9A_DISC_A05-Sham_S9_19', 'X9A_DISC_A13_S9_19', 'X9A_DISC_A15-AdamW_S9_19']`

## 4. Cross-Generation Matrix Rows
- Rows measured: `3`

## 5. Append-Only Claim & Revocation Ledger
- `CLAIM-X9A-A13-EXECUTED-METACOG` -> **REVOKED**: ExecutedMetacognitiveController (D04-v2) improves VOI decision accuracy via closed-loop revision.

## 6. Findings & Evidence Levels
### FINDING-001 (CONTROLLED_TREATMENT_DIFF, conf=INSUFFICIENT_SEEDS, split=fresh_unseen)
- **Claim:** On v3_decision_fresh_v2 [fresh_unseen], V9 A-full-S1-ce improved paired joint accuracy by +0.050 relative to A-free-S1-ce across 1 shared seed(s) (20 paired parents).
- **Control:** V9 A-free-S1-ce (matched seeds)
- **Falsification:** Evaluate all remaining seeds for V9 A-full-S1-ce and A-free-S1-ce on disjoint unseen stakes.
### FINDING-002 (CONTROLLED_TREATMENT_DIFF, conf=LOW, split=fresh_unseen)
- **Claim:** On v3_decision_fresh_v2 [fresh_unseen], V9.1 core:byte_value worsened paired joint accuracy by -0.083 relative to core:numeric across 3 shared seed(s) (60 paired parents).
- **Control:** V9.1 core:numeric (matched seeds)
- **Falsification:** Evaluate all remaining seeds for V9.1 core:byte_value and core:numeric on disjoint unseen stakes.
### FINDING-003 (CONTROLLED_TREATMENT_DIFF, conf=INSUFFICIENT_SEEDS, split=fresh_unseen)
- **Claim:** On v3_decision_fresh_v2 [fresh_unseen], V9.1 core:raw worsened paired joint accuracy by -0.200 relative to core:numeric across 2 shared seed(s) (40 paired parents).
- **Control:** V9.1 core:numeric (matched seeds)
- **Falsification:** Evaluate all remaining seeds for V9.1 core:raw and core:numeric on disjoint unseen stakes.
### FINDING-004 (CONTROLLED_TREATMENT_DIFF, conf=INSUFFICIENT_SEEDS, split=fresh_unseen)
- **Claim:** On v3_decision_fresh_v2 [fresh_unseen], V9.1 core:sham worsened paired joint accuracy by -0.150 relative to core:numeric across 2 shared seed(s) (40 paired parents).
- **Control:** V9.1 core:numeric (matched seeds)
- **Falsification:** Evaluate all remaining seeds for V9.1 core:sham and core:numeric on disjoint unseen stakes.
### FINDING-005 (CONTROLLED_TREATMENT_DIFF, conf=LOW, split=fresh_unseen)
- **Claim:** On v3_decision_fresh_v2 [fresh_unseen], V9.1 core:value improved paired joint accuracy by +0.033 relative to core:numeric across 3 shared seed(s) (60 paired parents).
- **Control:** V9.1 core:numeric (matched seeds)
- **Falsification:** Evaluate all remaining seeds for V9.1 core:value and core:numeric on disjoint unseen stakes.
### FINDING-006 (CONTROLLED_TREATMENT_DIFF, conf=INSUFFICIENT_SEEDS, split=fresh_unseen)
- **Claim:** On v3_decision_fresh_v2 [fresh_unseen], V9.1 core:byte_value improved paired joint accuracy by +0.150 relative to core:raw across 2 shared seed(s) (40 paired parents).
- **Control:** V9.1 core:raw (matched seeds)
- **Falsification:** Evaluate all remaining seeds for V9.1 core:byte_value and core:raw on disjoint unseen stakes.
### FINDING-007 (CONTROLLED_TREATMENT_DIFF, conf=INSUFFICIENT_SEEDS, split=fresh_unseen)
- **Claim:** On v3_decision_fresh_v2 [fresh_unseen], V9.1 core:numeric improved paired joint accuracy by +0.200 relative to core:raw across 2 shared seed(s) (40 paired parents).
- **Control:** V9.1 core:raw (matched seeds)
- **Falsification:** Evaluate all remaining seeds for V9.1 core:numeric and core:raw on disjoint unseen stakes.
### FINDING-008 (CONTROLLED_TREATMENT_DIFF, conf=INSUFFICIENT_SEEDS, split=fresh_unseen)
- **Claim:** On v3_decision_fresh_v2 [fresh_unseen], V9.1 core:sham improved paired joint accuracy by +0.050 relative to core:raw across 2 shared seed(s) (40 paired parents).
- **Control:** V9.1 core:raw (matched seeds)
- **Falsification:** Evaluate all remaining seeds for V9.1 core:sham and core:raw on disjoint unseen stakes.
### FINDING-009 (CONTROLLED_TREATMENT_DIFF, conf=INSUFFICIENT_SEEDS, split=fresh_unseen)
- **Claim:** On v3_decision_fresh_v2 [fresh_unseen], V9.1 core:value improved paired joint accuracy by +0.275 relative to core:raw across 2 shared seed(s) (40 paired parents).
- **Control:** V9.1 core:raw (matched seeds)
- **Falsification:** Evaluate all remaining seeds for V9.1 core:value and core:raw on disjoint unseen stakes.
### FINDING-010 (CONTROLLED_TREATMENT_DIFF, conf=INSUFFICIENT_SEEDS, split=fresh_unseen)
- **Claim:** On v3_decision_fresh_v2 [fresh_unseen], V9.1 core:byte_value improved paired joint accuracy by +0.100 relative to core:sham across 2 shared seed(s) (40 paired parents).
- **Control:** V9.1 core:sham (matched seeds)
- **Falsification:** Evaluate all remaining seeds for V9.1 core:byte_value and core:sham on disjoint unseen stakes.
### FINDING-011 (CONTROLLED_TREATMENT_DIFF, conf=INSUFFICIENT_SEEDS, split=fresh_unseen)
- **Claim:** On v3_decision_fresh_v2 [fresh_unseen], V9.1 core:numeric improved paired joint accuracy by +0.150 relative to core:sham across 2 shared seed(s) (40 paired parents).
- **Control:** V9.1 core:sham (matched seeds)
- **Falsification:** Evaluate all remaining seeds for V9.1 core:numeric and core:sham on disjoint unseen stakes.
### FINDING-012 (CONTROLLED_TREATMENT_DIFF, conf=INSUFFICIENT_SEEDS, split=fresh_unseen)
- **Claim:** On v3_decision_fresh_v2 [fresh_unseen], V9.1 core:raw worsened paired joint accuracy by -0.050 relative to core:sham across 2 shared seed(s) (40 paired parents).
- **Control:** V9.1 core:sham (matched seeds)
- **Falsification:** Evaluate all remaining seeds for V9.1 core:raw and core:sham on disjoint unseen stakes.
### FINDING-013 (CONTROLLED_TREATMENT_DIFF, conf=INSUFFICIENT_SEEDS, split=fresh_unseen)
- **Claim:** On v3_decision_fresh_v2 [fresh_unseen], V9.1 core:value improved paired joint accuracy by +0.225 relative to core:sham across 2 shared seed(s) (40 paired parents).
- **Control:** V9.1 core:sham (matched seeds)
- **Falsification:** Evaluate all remaining seeds for V9.1 core:value and core:sham on disjoint unseen stakes.
### FINDING-014 (CONTROLLED_TREATMENT_DIFF, conf=INSUFFICIENT_SEEDS, split=fresh_unseen)
- **Claim:** On v3_decision_fresh_v2 [fresh_unseen], X9A n07v5-residual-ce+adamw+curator_v2 matched paired joint accuracy by +0.000 relative to metacog-executed-rl-ce+adamw+metacog_voi_active across 1 shared seed(s) (20 paired parents).
- **Control:** X9A metacog-executed-rl-ce+adamw+metacog_voi_active (matched seeds)
- **Falsification:** Evaluate all remaining seeds for X9A n07v5-residual-ce+adamw+curator_v2 and metacog-executed-rl-ce+adamw+metacog_voi_active on disjoint unseen stakes.
### FINDING-015 (CONTROLLED_TREATMENT_DIFF, conf=INSUFFICIENT_SEEDS, split=fresh_unseen)
- **Claim:** On v3_decision_fresh_v2 [fresh_unseen], X9A pure-ce+adamw+broad_fresh matched paired joint accuracy by +0.000 relative to metacog-executed-rl-ce+adamw+metacog_voi_active across 1 shared seed(s) (20 paired parents).
- **Control:** X9A metacog-executed-rl-ce+adamw+metacog_voi_active (matched seeds)
- **Falsification:** Evaluate all remaining seeds for X9A pure-ce+adamw+broad_fresh and metacog-executed-rl-ce+adamw+metacog_voi_active on disjoint unseen stakes.
### FINDING-016 (CONTROLLED_TREATMENT_DIFF, conf=INSUFFICIENT_SEEDS, split=fresh_unseen)
- **Claim:** On v3_decision_fresh_v2 [fresh_unseen], X9A pure-ce+adamw+curator_v2 matched paired joint accuracy by +0.000 relative to metacog-executed-rl-ce+adamw+metacog_voi_active across 1 shared seed(s) (20 paired parents).
- **Control:** X9A metacog-executed-rl-ce+adamw+metacog_voi_active (matched seeds)
- **Falsification:** Evaluate all remaining seeds for X9A pure-ce+adamw+curator_v2 and metacog-executed-rl-ce+adamw+metacog_voi_active on disjoint unseen stakes.
### FINDING-017 (DIRECTIONAL_CAUSAL_INTERVENTION, conf=MEDIUM, split=fresh_unseen)
- **Claim:** Numeric-branch muting across 6 non-sham V9.1 checkpoint(s) produced mean action flip rate 0.421 and mean joint accuracy delta +0.200 (norm-matched sham flip rate 0.417).
- **Control:** Norm-matched random weight perturbation sham on numeric output layer
- **Falsification:** Compare clean vs muted across all seeds against Byte_value (no numeric branch).
### FINDING-018 (CONTROLLED_TREATMENT_DIFF, conf=MEDIUM, split=generative_ladders)
- **Claim:** Generative checkpoints evaluated on compositional 4-view + operator-reuse ladder (n=5, mean_acc=0.040) and multi-control few-shot ladder (n=5, unrestricted=0.008, constrained=0.080).
- **Control:** Shuffled demos, corrupted labels & length-matched irrelevant controls
- **Falsification:** Check output_support_gap across all 54 X9A checkpoints on GPU.
