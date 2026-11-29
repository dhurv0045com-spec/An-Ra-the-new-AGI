# Avendi V8-Y7 readiness report

## CPU verification
- Level/doctor/calibrate/shield: passed (Level 7).
- `tasks.preflight(7, families=72)`: passed.
- `u0000_smoke_all_y7_models("cpu")`: passed (executor, reader, VoI, byte).
- `measure_y7_architecture_params`: recorded.
- Regression tests: `tests/test_avendi_y7.py` (7 passed).
- CLI preflight: passed.
- Notebook build/check: matched bytes.

## Registered campaign
- 87 jobs (29 per seed × 3 seeds), 12 required work packages.
- Training depths 1-3; held-out 4-8; stress 9/12.
- 12 feasible cells (complete/missing × none/distractor; remembered × keep/edit/forget; contradictory × overwrite/forget/edit).

## Donor custody
- Y4 7d006b2e..., Y5 f144523c..., Y6 1edf8403... registered; missing inputs return BLOCKED with visible dependency.

## Scientific gates
- X1 >.90 family at each held-out depth 4-8.
- X2 >.90 families, <.05 premature/false abstention.
- X3 >.90 memory families, relevant erase >=.30, irrelevant <=.05, edit change >.90.
- X4 positive paired utility, regret <=.05, >.90 noiseless post-query.
- R1 familiar >=.95, unseen gain >=.10, one-shot >=.90 and >=.15 above irrelevant.
- F old and new >.90 after subsequent episode.
- D1 >=.20 family rescue and >=.90 oracle-start next-step.
- D2 >.90 twin answers, >.95 distractor invariance.

## Owner inputs
- Work root `/kaggle/working/y7-state`, output `/kaggle/working`, minutes 420.
- Discover inputs: AVENDI_Y4_FULL.zip, AVENDI_Y5_FULL.zip, AVENDI_Y6_FULL.zip.
EOF