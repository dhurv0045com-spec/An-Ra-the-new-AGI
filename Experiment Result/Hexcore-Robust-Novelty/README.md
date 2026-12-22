# Robust novelty screening under unreliable evidence

The detector tracks answers by source and returns familiar, novel or uncertain. On 2,048 mixed cases with one persistent liar and 10% noise on the remaining sources, the default detector made zero errors. A single five-source vote made 61 errors. This gain required more questions. The default failed every case with four colluding sources. The stricter setting abstained on all of them.

## Measurements

Four seeds (2201–2204), two stored rule counts (48 and 205), and all 256 four-state functions give 2,048 cases per condition and policy. Every input reuses a stored sensor cue, even for genuinely new rules. Each condition has 1,012 familiar and 1,036 novel targets. These are repeated synthetic CPU comparisons on the same banks. No sealed evaluation or general real-world reliability claim is implied.

| Evidence | Single errors | Vote errors | Default correct / wrong / uncertain | Strict correct / wrong / uncertain | Mean calls, vote / default / strict |
|---|---:|---:|---:|---:|---:|
| Clean |0|0|2048 / 0 / 0|2048 / 0 / 0|16.98 / 16.98 / 67.93|
| 10% noise |233|7|2048 / 0 / 0|1625 / 0 / 423|16.98 / 22.43 / 104.92|
| One liar |2048|0|2048 / 0 / 0|0 / 0 / 2048|16.98 / 22.10 / 41.77|
| One liar plus noise |2048|61|2048 / 0 / 0|0 / 0 / 2048|17.06 / 29.15 / 107.15|
| Two against two, one missing |2048|2048|0 / 0 / 2048|0 / 0 / 2048|19.46 / 24.37 / 15.00|
| Four colluding |2048|2048|0 / 2048 / 0|0 / 0 / 2048|19.46 / 22.63 / 41.77|

The evaluator selects the nearest rule of opposite membership by number of differing outputs. Misleading sources consistently answer from that rule. Source zero is misleading in every adversarial condition. The single-source control always trusts source zero. Voting takes the plurality among present responses, breaking ties by arrival order, so ties favor the misleading side here. Those two controls are intentionally exposed to source order. Random errors uniformly select another output, with matched draws keyed by seed, rule, source, state and visit. Missing answers cost a query. Query budgets differ across methods.

[All 192 measurement rows](trials.json) include false familiar and false novel counts where nonzero. Zero-valued counters are omitted. The mixed voting errors include 31 missed novel rules and 30 false alarms. In the first iteration the default spent all 64 calls on every split. The revised detector stops after three identical rounds on a state if removing the allowed sources can erase every candidate's lead. This reduced split cost to 24.37 calls per observation, including earlier resolved states.

## How to use the detector

Load a correction-compatible checkpoint with RobustNoveltyMemory.restore(encoder(), state, threshold=original_threshold) from research.green.robust_novelty. Call model.robust_screen(views, ask). The callback ask(row, source, state) returns an integer 0 through 3 or None for missing. Map source IDs to stable, distinct evidence providers. Multiple calls to one provider share its identity. Return records contain status, total queries, resolved state outputs and disputed states. A dispute may subsequently resolve.

- Defaults use five sources, at most one arbitrary identity, a 10% conditional error ceiling for the others, 1% per-observation risk and 64 calls per observation.
- For up to four arbitrary identities among five, pass faults=4 and budget=128. This requires strong agreement from every source. One persistent liar can prevent a decision.
- Use the original clean API only with trusted evidence. Robust screening is read-only. A verdict alone never inserts a rule or modifies a verified record. Obtain trusted evidence before any separate learning step.

## Decision rule and limits

For each state chosen by the previous adaptive membership tree, cycle through sources. For each rival, compute the leading output's vote margin after dropping up to f sources with the greatest positive contributions to that margin. Require every remaining margin to reach the threshold. This includes the possibility that the allowed bad sources are exactly those favoring the leader. Disagreement or missing data can exhaust the budget. No decision is forced.

For error ceiling p between zero and one half and per-row risk d, the threshold is ceil(log(12/d) / log((1-p)/p)), which is four with the defaults. At p = 0 one surviving vote of margin suffices. For a fixed wrong output versus the truth, an honest nonmissing response increments the wrong-minus-true margin by one with probability at most p and decrements it with probability at least 1-p. With r = (1-p)/p, the conditional expected multiplier of r raised to this margin is at most one. Missing and arbitrary-source turns contribute zero to the honest margin. The chance of ever crossing threshold h on the honest subsequence is therefore at most r raised to -h. A wrong decision requires that crossing because removing all arbitrary sources is an allowed removal. Summing over four states and three rivals gives the per-row bound. This is an unconditional wrong-decision bound, not a conditional guarantee among answered rows.

The argument assumes a fixed true function per row, a fixed set of at most f arbitrary source identities, and the conditional noise ceiling given the entire past for each other nonmissing answer. Shared upstream failures, repeated cached errors or more collusion can violate these conditions. Fully coordinated false evidence cannot be distinguished from truth using these observations alone.

## Retention and reproduction

After each condition and policy the runner compares every persistent model tensor and passive cue prediction with the pre-screening snapshot. No changes occurred. Peak tested persistent tensor storage was 14,311 of 14,336 bytes. The detector adds no persistent tensors. Temporary vote counts, planner workspace, output traces and runtime RAM are outside the persistent budget.

    python -B -m unittest tests.test_robust_novelty tests.test_novelty_memory tests.test_transfer tests.test_self_correction tests.test_consolidation tests.test_neural_memory
    python -B research/green/robust_novelty_trials.py repeat.json

The next evaluation should vary common-source correlations and compare policies at matched query budgets, including a baseline that abstains on ties.
