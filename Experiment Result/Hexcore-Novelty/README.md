# Hexcore novelty detection

Can we decide whether a four-state rule is already represented without always asking for all four outputs? Across 8,192 clean membership decisions the adaptive detector used 26,120 requests and made no classification errors. This saved 20.3% against full identification and 4.6% against early stopping in fixed state order. It added zero persistent tensors.

## What counts as new

A skill is familiar if its four discrete outputs exactly match any current bank rule or any non-quarantined verified record. This measures membership in the learner's current knowledge. A new cue for a known rule is familiar. An old cue with a different, unrepresented rule is novel. A rule missing from memory may have been seen in the past. The detector never uses visual similarity to certify membership.

The planner starts with all 256 possible rules. Each clean answer eliminates inconsistent completions. If all survivors are represented, the result is familiar, even if the exact rule is still unknown. If none are represented, the result is novel. A mixed set at the budget limit returns uncertain. With truthful answers from a fixed deterministic rule, the true completion always survives. This explains why both definite decisions are sound. A wrong label or a changing rule breaks that argument.

At each branch, dynamic programming compares all unasked states. It minimizes the number of unresolved completions at the requested budget, then total requests, weighting all rules equally. The tree is temporary, shared across one batch and rebuilt on the next call so changes in knowledge are visible. No planning cache is saved in a checkpoint. The 14,336-byte bound applies to persistent tensors only. Temporary Python objects, tensors and execution time are outside this bound.

## Paired experiment

Eight seeded rule orders (2101–2108) fill the protected learner through both consolidation stages. At each of four sizes, all 256 rules are evaluated on existing sensor cues. Every cue has a route. A route-only familiarity test would therefore miss all 5,080 novel cases. The 3,112 familiar cases include rules presented under different cues. Rule order and labels stay with the evaluator. A strict 0.99999 threshold separates storage from perception. Each row below covers 2,048 decisions, with 8,192 requests for exhaustive identification.

| Stored rules | Fixed order requests | Adaptive requests | Decided with adaptive cap of three | Uncertain at three |
|---|---:|---:|---:|---:|
| 8 | 4,892 | 4,596 | 1,824 | 224 |
| 48 | 7,252 | 6,928 | 1,116 | 932 |
| 128 | 7,936 | 7,656 | 536 | 1,512 |
| 205 | 7,308 | 6,940 | 1,072 | 976 |
| Total | 27,388 | 26,120 | 4,548 | 3,644 |

With four questions available, both policies classified every case. Adaptive screening averaged 3.19 questions. At three, adaptive used 22,624 requests and decided 4,548 cases versus 3,780 decisions for fixed order using 22,976 requests. Neither policy made a false claim. At half capacity many three-answer patterns contain both known and unknown rules. A fourth answer can be necessary.

The second iteration accepts previous evidence for the same observation. Starting with state zero supplied, all cases resolved with 18,220 additional requests. Including the earlier 8,192 answers gives 26,412 total. Reuse helps when evidence already exists. Asking state zero first deliberately costs more here than letting the planner choose. The initial 128 result rows reproduced exactly after adding 32 reuse rows. [All measurements](trials.json) count new requests only, including under resume. Missing count fields mean zero.

## Integration

Use NoveltyMemory from research.green.novelty_memory with an ElasticMemory bank or restore a prior correction or transfer checkpoint using NoveltyMemory.restore(encoder(), state, threshold=original_threshold).

- screen(views, ask, budget=4) returns one verdict per row. The callback ask(row, state) must give a clean integer output in 0 through 3. The budget applies per row. Keep the bank fixed during the call.
- inspect_rule(view, ask, budget=4) takes a single-state callback and returns the verdict plus optional learning information. Pass prior=previous.evidence only for the same unchanged observation. Budget counts additional requests. Use the resulting status to defer uncertain cases or request more evidence.
- With learn=True and enough budget, the learner completes all four outputs using earlier answers once, then invokes the protected correction path. It reports the original verdict and a tuple of rule, storage status and additional requests. Full acquisition still costs four distinct outputs. At saturation inspect the status before assuming a rule was saved. Screening alone never changes stored knowledge.

## Verification

The runner checks every verdict against ground truth, verifies the per-view budget and compares model tensors before and after screening. Peak persistent storage was 14,336 bytes. Tests cover identical cues, previously unseen rules, pins and quarantine, checkpoint restoration, budgets, resumed evidence and optional learning. CPU synthetic evaluation only. No claim of robustness to noisy labels, open-ended novelty or larger rule spaces. Next measure error rates under corrupted evidence before enabling automatic writes from noisy sources.

    python -B -m unittest tests.test_novelty_memory tests.test_transfer tests.test_self_correction tests.test_consolidation tests.test_neural_memory
    python -B research/green/novelty_trials.py repeat.json
