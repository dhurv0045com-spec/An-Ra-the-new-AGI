# GAUNTLET v3.0.0 Knowledge Extraction — Owner Summary

- **Campaign ID:** `gauntlet-v3-abb6e43221`
- **Total Artifacts Audited:** `256` across `['V9.1', 'V9', 'X9A']`
- **Distinct Parameter Hashes:** `251` (`5` exact duplicate artifacts deduplicated by canonical SHA-256)
- **Models Directly Hydrated & Benchmarked (Zero New Training):** `16` in `10.29s`
- **Remaining Deferred Obligations Tracked Honestly:** `235` (never silently coerced to zero)

## Engineered & Exact Baselines on `v3_decision_fresh_v1` (Disjoint Unseen Stakes)

- `exact_bellman_oracle`: joint=`1.000`, single=`1.000`, mean_regret=`0.00` cents
- `fee_below_prize_rule`: joint=`0.000`, single=`0.500`, mean_regret=`11.31` cents
- `always_answer_a`: joint=`0.000`, single=`0.125`, mean_regret=`77.33` cents
- `always_abstain`: joint=`0.000`, single=`0.250`, mean_regret=`33.86` cents

## Key Evaluated Checkpoint Highlights

- **Top Fresh-Panel Decision Checkpoint in Cohort:** `rep1-value-1223` (`V9.1` / `rep1:value`) -> joint=`0.393`, single=`0.625`, regret=`11.51` cents, format_flip=`0.1875`

## Key Scientific Findings

- **[FINDING-001 | CONTROLLED_TREATMENT_DIFF | conf=MEDIUM]** V9.1 auxiliary Value utility supervision improves fresh unseen-stake joint accuracy and QUERY recall relative to Numeric, while preserving multi-metric regret/abstention trade-offs.
  - *Trade-off:* Value lowers abstain_recall (0.429 vs 0.000).
- **[FINDING-002 | DIRECTIONAL_CAUSAL_INTERVENTION | conf=MEDIUM]** V9.1 models with a separate numeric pathway depend causally on that branch on unseen fresh stakes, though activation-scale perturbation confounds strict pathway attribution.
- **[FINDING-003 | REPLICATED_ASSOCIATION | conf=EXPLORATORY_ONLY]** EXPLORATORY: Long-horizon Rep1 Value training reached higher secondary language composition validation (34.69% vs 20.94% Numeric) despite unchanged primary VOI objective.

## Next Recommended Action

- Evaluate all 92 V9.1 checkpoints on unseen stakes + closed-loop post-observation Step-2 revision via GAUNTLET_V3_KNOWLEDGE_EXTRACTION_KAGGLE.ipynb.
- Promote matched testing of Raw and Byte_value with format-invariance regularization (decimal padding & complement phrasing).
- Keep A13 ExecutedMetacognitiveController retired (`CLAIM-X9A-A13-EXECUTED-METACOG` = REVOKED) until re-trained with non-overlapping prompts and two-class stopping balance (L11).
