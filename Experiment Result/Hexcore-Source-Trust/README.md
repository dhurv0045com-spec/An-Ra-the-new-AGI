# Learning source reliability under a fixed memory limit

Can verified feedback identify repeated shared errors, avoid redundant questions and preserve existing skills? In a synthetic stream with an always-wrong and an unavailable source, the learned scheduler answered all 1,024 cases correctly. The previous fixed scheduler answered 536 and abstained on 488. With four sources that began copying errors only after calibration, the learned scheduler alone made 252 errors. Independent monitoring reduced that to zero observed errors, with 364 abstentions.

## Experiment

Four seeds (2301–2304) each fill all 205 routes with distinct rules and test all 256 four-state functions on existing cues. The four policies see the same source behavior. There are 96 policy, seed and condition combinations. Calibration uses external labels for 32 questions per seed and all five reports per label. Refreshed uses 64 questions, the first half before the change. Monitoring also obtains fresh external labels during screening. These labels are simulated, truthful and separate from the source panel.

Counts are correct / wrong / uncertain per 1,024 decisions. Fixed uses the previous five-source robust detector. Rank filters and sorts by reliability alone. Adaptive also merges linked sources into groups. Monitored adds periodic feedback and checks a disputed answer independently.

| Condition | Fixed | Rank | Adaptive | Monitored |
|---|---|---|---|---|
| Independent 10% errors |1024 / 0 / 0|1024 / 0 / 0|1024 / 0 / 0|640 / 0 / 384|
| One wrong, one missing |536 / 0 / 488|1024 / 0 / 0|1024 / 0 / 0|1024 / 0 / 0|
| Three copying |332 / 0 / 692|332 / 0 / 692|332 / 0 / 692|545 / 0 / 479|
| Four copying |772 / 252 / 0|772 / 252 / 0|332 / 0 / 692|545 / 0 / 479|
| Four start copying after calibration |772 / 252 / 0|772 / 252 / 0|772 / 252 / 0|660 / 0 / 364|
| Same change with refreshed history |772 / 252 / 0|772 / 252 / 0|332 / 0 / 692|545 / 0 / 479|

Copying sources return the same wrong alternative on every fifth state question by deterministic question ID and repeat it on retries. This pattern is deliberately simple. The seeds vary the bank and noise, while the copying schedule is shared. The monitored learner linked all six pairs in the delayed four-source group in every seed. It linked no pairs under independent noise. Shared errors can also come from a common faulty upstream service. This heuristic cannot establish intent.

## Evidence cost

Totals across four seeds. Screening includes panel spot checks. The separate calibration cost for every learned policy is 640 source calls and 128 trusted labels, doubled for refreshed. Fixed has no calibration cost. The last column counts additional independent answers used during monitored screening.

| Condition | Fixed calls | Rank calls | Adaptive calls | Monitored calls | Extra trusted answers |
|---|---:|---:|---:|---:|---:|
| Independent |22649|22647|22647|23352|947|
| Wrong and missing |61152|20688|20688|21328|128|
| Three copying |19835|19835|17574|18214|800|
| Four copying |19301|20685|19280|19920|800|
| Delayed copying |19301|19301|19301|20544|800|
| Refreshed |19301|20685|19280|19920|800|

Filtering poor sources saved 65.1% of panel calls including calibration (21,328 versus 61,152). Independent noise did not justify the calibration cost here. Monitoring there also rejected many otherwise correct answers. Use monitoring when drift matters and an independent verifier is available. [Per-seed results](trials.json) include initial profiles, final links, query costs and error directions. Profiles are logged for comparison even in control arms that ignore them. Missing count fields mean zero.

## How to use the learner

Use SourceTrustMemory from research.green.source_trust with an ElasticMemory bank. To import a previous correction-compatible or source-trust checkpoint use SourceTrustMemory.restore(encoder(), state, threshold=original_threshold). Keep five stable source IDs. Recalibrate when providers change.

1. Call feedback(truth, answers) with an independently checked state output and the five reports for that same question. Use None for missing reports. No prediction trains the trust history. Counts halve before the next update at 64 rounds.
2. profile() returns smoothed success rates, pair links and ordered representatives. Missing and wrong responses both lower success. After at least 16 rounds the scheduler accepts rates of at least 0.70. It flags three or more matching errors if they occur at twice the independent error-frequency product or cover at least 75% of the larger error count. Connected sources share one representative. These are heuristic thresholds.
3. adaptive_screen(views, ask) calls ask(row, source, state), prioritizing reliable representatives. It abstains with fewer than two eligible groups. Otherwise it uses the prior one-fault margin with adaptive stopping and a 64-call default budget per row.
4. monitored_screen(views, ask, verify) returns verdicts and the count of independent calls to verify(row, state). It checks all five sources against one verified state every eighth row, rotating states within the batch. This panel updates trust. It also requests at most one further trusted answer per row for disputed states, drops unresolved disputed outputs and recomputes membership over the remaining evidence. The latter checks do not update the panel statistics. Trusted calls are separate from the source limit.

## Retention, scope and reproduction

Narrowing four bounded bank counters from 64 to 16 bits frees 24 bytes. The new history uses 21 bytes for one round count, five errors, five missing counts and ten shared-error counts. The full 205-rule bank measured 14,308 persistent tensor bytes under the 14,336-byte limit. Temporary workspaces are excluded. Screening preserved all passive predictions in these trials. No skill is rewritten by feedback. Tests cover counter aging, checkpoint restoration, pinned corrections, cold start, grouping and accounting.

Coordinated sources that never disagree with one another can still mislead the detector between audits. The earlier one-fault reliability bound depends on actual source behavior after grouping. The grouping heuristic does not guarantee that assumption. These CPU results do not establish general protection from deception. Next test randomized audit timing, correlated benign outages and noisy independent verifiers under matched total costs.

    python -B -m unittest tests.test_source_trust tests.test_robust_novelty tests.test_novelty_memory tests.test_transfer tests.test_self_correction tests.test_consolidation tests.test_neural_memory
    python -B research/green/source_trust_trials.py repeat.json
