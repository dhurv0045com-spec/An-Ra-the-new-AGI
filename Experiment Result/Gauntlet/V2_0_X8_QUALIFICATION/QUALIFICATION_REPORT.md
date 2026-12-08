# GAUNTLET v2.0.0 Independent Audit of Reported V8-X8 Campaign (`69` Jobs)

- **Source Archive:** `X8_ALL_69_RESULTS.zip` (`69` job receipts, `69` `GAUNTLET_POSTTRAIN.json` files)
- **Checkpoint Binaries in Archive:** `0` (`BLOCKED_MISSING_ARTIFACT`, expected SHA-256 count: `69`; zero retraining launched)
- **Confirm Custody State:** `[{'pending_confirm_jobs_count': 30, 'status': 'CONFIRM_SEALED_PARTIAL_COHORT'}]`

## Confirmed X8 Measurement Defects Quantified on Actual Artifacts
1. **Dict-Stringified Scoring (`valid_syntax_rate == 0.0`):** `69/69` jobs evaluated predictions stringified from dicts while matching substrings via `final_ans in pred_s`.
2. **Actual Training-Stream Leakage (`D10`):** status=`FAIL`, overlap=`367/8192` (`overlap_rate=0.0447998046875` against declared disjoint splits `['dev', 'confirm', 'transfer']`).
3. **Unpaired Causal Ablations (`I07`):** `36` jobs paired a `32`-case dev baseline against `12`-case ablation probes (`status=FAIL`).
4. **Unfair S20 vs S50 Exposure (`I08`):** `S20` (`54` jobs) received `[8192]` presentations (`batch_size=8`), whereas `S50` (`15` jobs) received `[4096]` presentations (`batch_size=4`) (`status=FAIL`).
5. **Output Truncation Contract (`I07`):** X8 evaluated trajectory tasks with `max_new_bytes=24` (`I07` catches bound `< required_target_bytes + 4`).
6. **Unsupported Epistemic Labels:** `58/69` jobs were stamped `TERMINAL_UNIDENTIFIABILITY` purely from low dev+transfer accuracy; GAUNTLET v2.0 enforces `OBSERVED_LIMITATION_CAUSE_UNKNOWN` unless direct algebraic rank deficiency (`D07`) or causal lesion wiring (`A03`/`A13`) is established.
7. **Checkpoint Re-evaluation Blocker:** Actual `.pt` binaries for the `69` trained X8 jobs are absent from `X8_ALL_69_RESULTS.zip` (`0` `.pt` files inside), so frozen checkpoint rescore is explicitly marked `BLOCKED_MISSING_ARTIFACT` without retraining.
