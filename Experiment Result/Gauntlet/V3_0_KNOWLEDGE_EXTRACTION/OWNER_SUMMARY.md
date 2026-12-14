# GAUNTLET v3.0.0 Knowledge Extraction — Owner Summary

- **Campaign ID:** `gauntlet-v3-abb6e43221` | **Devices Used:** `['cpu']` (`GPU_RUNTIME_UNMEASURED_ON_CPU_HOST`)
- **Total Artifacts Audited:** `256` across `['V9.1', 'V9', 'X9A']`
- **Distinct Parameter Hashes:** `251` (`5` exact duplicates deduplicated)
- **Models Directly Hydrated & Benchmarked (Zero New Training):** `20` in `839.96s`
- **Remaining Obligations:** `231` | **Ranking Gate:** `COHORT_INCOMPLETE_NO_ARCHITECTURE_RANKING`

## Engineered & Exact Baselines on `v3_decision_fresh_v2` (`fresh_unseen` split)

- `exact_bellman_oracle`: fresh_joint=`1.000`, fresh_single=`1.000`, regret=`0.00c`
- `fee_below_prize_rule`: fresh_joint=`0.250`, fresh_single=`0.625`, regret=`11.97c`
- `always_answer_a`: fresh_joint=`0.000`, fresh_single=`0.250`, regret=`88.38c`
- `always_abstain`: fresh_joint=`0.000`, fresh_single=`0.250`, regret=`50.70c`

## Extracted Findings (Bound to Benchmark Split & Control)

- **[FINDING-001 | CONTROLLED_TREATMENT_DIFF | conf=INSUFFICIENT_SEEDS]** On v3_decision_fresh_v2 [fresh_unseen], V9 A-full-S1-ce improved paired joint accuracy by +0.050 relative to A-free-S1-ce across 1 shared seed(s) (20 paired parents).
- **[FINDING-002 | CONTROLLED_TREATMENT_DIFF | conf=LOW]** On v3_decision_fresh_v2 [fresh_unseen], V9.1 core:byte_value worsened paired joint accuracy by -0.083 relative to core:numeric across 3 shared seed(s) (60 paired parents).
  - *Trade-off:* mean_regret changed by +3.36c vs core:numeric
- **[FINDING-003 | CONTROLLED_TREATMENT_DIFF | conf=INSUFFICIENT_SEEDS]** On v3_decision_fresh_v2 [fresh_unseen], V9.1 core:raw worsened paired joint accuracy by -0.200 relative to core:numeric across 2 shared seed(s) (40 paired parents).
  - *Trade-off:* abstain_recall changed by -0.350 vs core:numeric
  - *Trade-off:* mean_regret changed by +77.71c vs core:numeric
  - *Trade-off:* query_recall changed by -0.333 vs core:numeric
- **[FINDING-004 | CONTROLLED_TREATMENT_DIFF | conf=INSUFFICIENT_SEEDS]** On v3_decision_fresh_v2 [fresh_unseen], V9.1 core:sham worsened paired joint accuracy by -0.150 relative to core:numeric across 2 shared seed(s) (40 paired parents).
  - *Trade-off:* abstain_recall changed by -0.100 vs core:numeric
- **[FINDING-005 | CONTROLLED_TREATMENT_DIFF | conf=LOW]** On v3_decision_fresh_v2 [fresh_unseen], V9.1 core:value improved paired joint accuracy by +0.033 relative to core:numeric across 3 shared seed(s) (60 paired parents).
  - *Trade-off:* abstain_recall changed by -0.100 vs core:numeric
  - *Trade-off:* mean_regret changed by +4.96c vs core:numeric
- **[FINDING-006 | CONTROLLED_TREATMENT_DIFF | conf=INSUFFICIENT_SEEDS]** On v3_decision_fresh_v2 [fresh_unseen], V9.1 core:byte_value improved paired joint accuracy by +0.150 relative to core:raw across 2 shared seed(s) (40 paired parents).
- **[FINDING-007 | CONTROLLED_TREATMENT_DIFF | conf=INSUFFICIENT_SEEDS]** On v3_decision_fresh_v2 [fresh_unseen], V9.1 core:numeric improved paired joint accuracy by +0.200 relative to core:raw across 2 shared seed(s) (40 paired parents).
- **[FINDING-008 | CONTROLLED_TREATMENT_DIFF | conf=INSUFFICIENT_SEEDS]** On v3_decision_fresh_v2 [fresh_unseen], V9.1 core:sham improved paired joint accuracy by +0.050 relative to core:raw across 2 shared seed(s) (40 paired parents).
- **[FINDING-009 | CONTROLLED_TREATMENT_DIFF | conf=INSUFFICIENT_SEEDS]** On v3_decision_fresh_v2 [fresh_unseen], V9.1 core:value improved paired joint accuracy by +0.275 relative to core:raw across 2 shared seed(s) (40 paired parents).
- **[FINDING-010 | CONTROLLED_TREATMENT_DIFF | conf=INSUFFICIENT_SEEDS]** On v3_decision_fresh_v2 [fresh_unseen], V9.1 core:byte_value improved paired joint accuracy by +0.100 relative to core:sham across 2 shared seed(s) (40 paired parents).
  - *Trade-off:* mean_regret changed by +10.58c vs core:sham
- **[FINDING-011 | CONTROLLED_TREATMENT_DIFF | conf=INSUFFICIENT_SEEDS]** On v3_decision_fresh_v2 [fresh_unseen], V9.1 core:numeric improved paired joint accuracy by +0.150 relative to core:sham across 2 shared seed(s) (40 paired parents).
  - *Trade-off:* mean_regret changed by +1.77c vs core:sham
  - *Trade-off:* query_recall changed by -0.433 vs core:sham
- **[FINDING-012 | CONTROLLED_TREATMENT_DIFF | conf=INSUFFICIENT_SEEDS]** On v3_decision_fresh_v2 [fresh_unseen], V9.1 core:raw worsened paired joint accuracy by -0.050 relative to core:sham across 2 shared seed(s) (40 paired parents).
  - *Trade-off:* abstain_recall changed by -0.250 vs core:sham
  - *Trade-off:* mean_regret changed by +79.48c vs core:sham
  - *Trade-off:* query_recall changed by -0.767 vs core:sham
- **[FINDING-013 | CONTROLLED_TREATMENT_DIFF | conf=INSUFFICIENT_SEEDS]** On v3_decision_fresh_v2 [fresh_unseen], V9.1 core:value improved paired joint accuracy by +0.225 relative to core:sham across 2 shared seed(s) (40 paired parents).
  - *Trade-off:* query_recall changed by -0.233 vs core:sham
- **[FINDING-014 | CONTROLLED_TREATMENT_DIFF | conf=INSUFFICIENT_SEEDS]** On v3_decision_fresh_v2 [fresh_unseen], X9A n07v5-residual-ce+adamw+curator_v2 matched paired joint accuracy by +0.000 relative to metacog-executed-rl-ce+adamw+metacog_voi_active across 1 shared seed(s) (20 paired parents).
- **[FINDING-015 | CONTROLLED_TREATMENT_DIFF | conf=INSUFFICIENT_SEEDS]** On v3_decision_fresh_v2 [fresh_unseen], X9A pure-ce+adamw+broad_fresh matched paired joint accuracy by +0.000 relative to metacog-executed-rl-ce+adamw+metacog_voi_active across 1 shared seed(s) (20 paired parents).
- **[FINDING-016 | CONTROLLED_TREATMENT_DIFF | conf=INSUFFICIENT_SEEDS]** On v3_decision_fresh_v2 [fresh_unseen], X9A pure-ce+adamw+curator_v2 matched paired joint accuracy by +0.000 relative to metacog-executed-rl-ce+adamw+metacog_voi_active across 1 shared seed(s) (20 paired parents).
- **[FINDING-017 | DIRECTIONAL_CAUSAL_INTERVENTION | conf=MEDIUM]** Numeric-branch muting across 6 non-sham V9.1 checkpoint(s) produced mean action flip rate 0.421 and mean joint accuracy delta +0.200 (norm-matched sham flip rate 0.417).
- **[FINDING-018 | CONTROLLED_TREATMENT_DIFF | conf=MEDIUM]** Generative checkpoints evaluated on compositional 4-view + operator-reuse ladder (n=5, mean_acc=0.040) and multi-control few-shot ladder (n=5, unrestricted=0.008, constrained=0.080).

## Next Recommended Action

- Complete remaining 231 deferred checkpoints via GAUNTLET_V3_KNOWLEDGE_EXTRACTION_KAGGLE.ipynb before drawing population rankings.
- Audit format_flip_rate across unseen stakes when comparing Byte_value, Value, and Raw arms.
