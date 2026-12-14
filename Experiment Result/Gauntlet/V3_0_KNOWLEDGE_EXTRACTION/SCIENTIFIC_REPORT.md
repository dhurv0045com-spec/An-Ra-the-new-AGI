# GAUNTLET v3.0.0 Scientific Extraction Report (`gauntlet-v3-abb6e43221`)

## 1. Benchmark & Evaluation Independence Contract
- **Engine Version:** `3.0.0` | **Core Interface Contract:** `2.0.0` | **Scorer:** `gauntlet-scorer-v2.1`
- **Anchor Benchmark:** `gauntlet-v3.0-anchor` (`v3_decision_fresh_v1` unseen stakes `(70, 110, 165, 230, 380)` cents + 4-view format transformations + seen diagnostic contrast + `v3_comp_reuse_ladder_v1`).
- **Audited Generations:** `{
  "V9": 110,
  "V9.1": 92,
  "X9A": 54
}
`

## 2. Capability & Decision Performance Table
```text
Checkpoint ID                              | Gen   |  Joint | Single |  Regret |   Flip |   Comp | Time(s)
----------------------------------------------------------------------------------------------------------
core-raw-223                               | V9.1  |  0.000 |  0.054 |  102.24 |  0.604 |   N/A  |    5.14
core-byte_value-223                        | V9.1  |  0.179 |  0.571 |   29.22 |  0.417 |   N/A  |    4.72
core-value-223                             | V9.1  |  0.250 |  0.625 |    7.58 |  0.229 |   N/A  |   12.10
core-numeric-223                           | V9.1  |  0.000 |  0.393 |   18.39 |  0.688 |   N/A  |   12.06
core-sham-223                              | V9.1  |  0.036 |  0.411 |   37.21 |  0.000 |   N/A  |   11.84
core-paired-223                            | V9.1  |  0.000 |  0.304 |   88.47 |  0.688 |   N/A  |    4.93
rep1-value-1223                            | V9.1  |  0.393 |  0.625 |   11.51 |  0.188 |   N/A  |   11.64
rep1-numeric-1223                          | V9.1  |  0.036 |  0.357 |   16.91 |  0.083 |   N/A  |   12.17
A-full-S1-ce-109                           | V9    |  0.000 |  0.268 |   46.69 |  0.333 |   N/A  |    2.40
A-free-S1-ce-109                           | V9    |  0.000 |  0.143 |   78.29 |  0.354 |   N/A  |    2.37
X9A_DISC_A01_S9_19                         | X9A   |  0.000 |  0.500 |   11.54 |  0.000 |  0.000 |   12.78
X9A_DISC_A02_S9_19                         | X9A   |  0.000 |  0.500 |   11.54 |  0.000 |  0.125 |   15.46
X9A_DISC_A05-Sham_S9_19                    | X9A   |  0.000 |  0.500 |   11.54 |  0.000 |  0.000 |   15.07
X9A_DISC_A13_S9_19                         | X9A   |  0.036 |  0.464 |   30.52 |  0.354 |  0.125 |   16.66
X9A_DISC_A15-AdamW_S9_19                   | X9A   |  0.000 |  0.500 |   11.54 |  0.000 |  0.062 |   22.83
core-byte_value-251                        | V9.1  |  0.214 |  0.536 |   17.07 |  0.000 |   N/A  |    4.69
```

## 3. Resource-Capability Pareto Frontier
- Frontier checkpoints (`4`): `['A-full-S1-ce-109', 'X9A_DISC_A13_S9_19', 'core-byte_value-251', 'rep1-value-1223']`
- Dominated checkpoints (`12`): `['core-raw-223', 'core-byte_value-223', 'core-value-223', 'core-numeric-223', 'core-sham-223', 'core-paired-223', 'rep1-numeric-1223', 'A-free-S1-ce-109', 'X9A_DISC_A01_S9_19', 'X9A_DISC_A02_S9_19', 'X9A_DISC_A05-Sham_S9_19', 'X9A_DISC_A15-AdamW_S9_19']`

## 4. Cross-Generation Matrix & Regressions
- Live matrix rows: `3`
- Regression checks computed: `3`

## 5. Append-Only Claim & Revocation Ledger
- `CLAIM-X9A-A13-EXECUTED-METACOG` -> **REVOKED**: ExecutedMetacognitiveController (D04-v2) improves VOI decision accuracy via closed-loop revision.

## 6. Findings & Evidence Levels
### FINDING-001 (CONTROLLED_TREATMENT_DIFF, confidence=MEDIUM)
- **Claim:** V9.1 auxiliary Value utility supervision improves fresh unseen-stake joint accuracy and QUERY recall relative to Numeric, while preserving multi-metric regret/abstention trade-offs.
- **Control:** V9.1 core:numeric (identical architecture, seeds, updates & numeric branch)
- **Falsification:** Re-test over all 5 paired V9.1 seeds on unseen stakes + matched byte_value comparator.
- **Next:** Compare core:byte_value vs core:value vs core:raw across all 5 seeds on unseen stakes and closed-loop post-observation revision.
### FINDING-002 (DIRECTIONAL_CAUSAL_INTERVENTION, confidence=MEDIUM)
- **Claim:** V9.1 models with a separate numeric pathway depend causally on that branch on unseen fresh stakes, though activation-scale perturbation confounds strict pathway attribution.
- **Control:** Norm-matched random weight perturbation sham on numeric output layer
- **Falsification:** If Byte_value matches Value on unseen stakes with lower format flip rate, the separate numeric branch is non-essential.
- **Next:** Retire separate unmasked numeric shortcut if Byte_value + normalized price dominates on Pareto frontier.
### FINDING-003 (REPLICATED_ASSOCIATION, confidence=EXPLORATORY_ONLY)
- **Claim:** EXPLORATORY: Long-horizon Rep1 Value training reached higher secondary language composition validation (34.69% vs 20.94% Numeric) despite unchanged primary VOI objective.
- **Control:** Rep1 core:numeric at 8,192 updates
- **Falsification:** Evaluate saved rep1-value & rep1-numeric weights directly through native GAUNTLET compositional depth & symbol-rename ladders.
- **Next:** Run frozen T2 compositional depth ladder (C02/C04/D11) across all Rep1/Rep2 checkpoints in the GPU Kaggle Extraction Notebook.
