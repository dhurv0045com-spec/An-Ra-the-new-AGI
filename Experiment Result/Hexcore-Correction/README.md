# Evidence-driven correction in Hexcore

Can a limited number of questions repair more wrong context matches if we prioritize conflicting or weak routes? In paired CPU trials, risk ranking repaired 355 wrong answers versus 165 with random selection. Both spent 2,048 clean state queries. On exact replay, all 1,517 previously correct answers survived in the risk arm.

## Matched results

| Sensor regime | Views | Answered before | Exact before | Exact after random | Exact after ranking | Fresh exact before and after ranking |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary |1,152|1,124|981|1,016|1,124|990|
| Overlapping |1,152|1,148|536|666|748|538|

Eight new seeds, two regimes and two policies give 32 runs. Each uses a paired-view calibrated encoder and the protected bank with threshold 0.79. We present 48 distinct four-state rules once, then generate three observations per context in random order. Overlap places the second center in each pair close to the first. Policies start with copies of the same memory. The evaluator reveals a state output only when asked. Exact means all four outputs match. Each arm audits 32 answered observations per run, with four questions each. Both leave initial abstentions outside the selection pool.

Risk ranking repaired more errors in all 16 paired comparisons. It found 143 of 143 wrong hits on ordinary views and 212 of 612 on overlapping views. In overlap, 400 wrong hits remained. The audit pays for the full rule on every selected view. Replay measures correction and retention on those observations. On an additional 2,304 sensor views the risk arm changed zero outputs. This is evidence for isolation and also a clear limitation on transfer. These are synthetic CPU diagnostics. No GPU performance, sealed confirmation or general no-forgetting guarantee is claimed.

## Implementation

Wrap an existing ElasticMemory in CorrectingMemory from research.green.self_correction. Use the wrapper for subsequent predictions.

- predict(batch) uses exact sensor records first and the original protected router otherwise.
- inspect_view(view) reports a risk score and the most informative state. Among answered routes, disagreement between distinct rules takes priority, followed by low similarity of the oldest matching route. The first question maximizes output entropy across competing rules.
- audit_hits(batch, ask, budget) ranks answered views and calls ask(row, state) for clean evidence. It returns a dictionary keyed by batch position. No context IDs are passed to the learner.
- check(view, ask, budget=4) can challenge even a confident hit. It returns the rule, status and query count. A clean mismatch with insufficient evidence returns contradiction and no rule. Partial agreement stays uncertain. A new unmatched observation can acquire a route. A verified hit or correction is pinned when space permits. Conflicting clean checks of a pinned view cause passive abstention and require fresh evidence. The underlying skill remains available.
- With known independent symmetric noise, check maintains a uniform prior per state and asks about the highest-entropy state until joint confidence reaches 0.999 by default or the budget runs out. No noisy result changes persistent knowledge. The noise path has unit coverage only. Incorrect answers presented as clean can cause incorrect pins.
- Restore with CorrectingMemory.restore(encoder(), model.state_dict(), threshold=original_threshold). Use CPU float32 views. Each exact pin costs 66 bytes including the signed rule code. Pins draw from unused route capacity after consolidation. With 32 pins there are 164 available route slots and 14,332 persistent tensor bytes. Temporary workspaces and process memory are excluded. When space runs out, a correction can be returned for the current call only. The saturation test retained 158 pins alongside one route.

## Reproduction

Run from the repository root with PyTorch and assertions enabled. See [per-seed measurements](trials.json). The next test should measure transfer to fresh observations from repeated corroboration, with an explicit limit on changing previously correct outputs.

    python -B -m unittest tests.test_self_correction tests.test_consolidation tests.test_neural_memory
    python -B research/green/correction_trials.py repeat.json
