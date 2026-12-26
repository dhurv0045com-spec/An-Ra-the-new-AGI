# Janus · Does experience teach AnRq how to change its mind?

**DIA revision study 01 · exploratory CPU research, 26 December 2026.** This is a separate analytical line alongside Optimus-1. The proposed continuous DIA-03 remains open. [Pilot evidence](JANUS_PILOT.md) · [source](../../experiments/janus/) · [notebook](../../notebooks/BALAH_JANUS.ipynb)

A teacher may change the rule, or simply make a mistake. For one observation these explanations can be indistinguishable. What should a small learner carry into a new situation? Our hypothesis is that the *relationship* between old and revised explanations can be learned separately from their contents. A transferable habit of revision can improve one-shot transfer and produce a particularly confident failure.

## The controlled comparison

Six named doors each return a bit given a permutation of six ranks. A hidden ordered pair selects two channels. The bit says whether the first selected rank exceeds the second. The learner sees a public door name, ranks and feedback. It gets no pair, change flag, lesson phase, or edit label. It is given the comparison language, context address, hypothesis enumeration, exact filtering, and a hard contradiction detector. The environment is noiseless except for the explicit glitch intervention. This isolates revision within a familiar representation. Finding that representation and inferring context from raw observations remain open.

For each block, draw a random ring of six sensors. Initially each door compares consecutive sensors. After 40 sweeps, use the reversed edges of that same ring for another 40 sweeps. Assign them to doors with offsets 0, −1, +1 or +2. These yield reversal, preserved left endpoint, preserved right endpoint or neither endpoint. For every input the multiset of labels and the complete pre/post rule inventory are identical across histories. Only the assignment across doors differs. All four histories cost 480 interactions per block. This is stronger than comparing an educated learner only with a fresh learner.

Track one identity for four blocks, including automatic cold JSON restoration at every boundary. At 0, 6 and 24 presented changes, fork disposable test copies. Each receives 48 examples of a new comparison, one teacher-selected contradiction, then three more labels. The learner is never told that a change occurred. Test 64 disjoint rank vectors after one and four labels. Novel contexts use more sensors. Some index pairs can recur, but a fresh context starts uniform and cannot consult prior context-specific probabilities. Test labels never enter the parent. The study measures earlier experience changing future adaptation. It does not demonstrate an autonomous curriculum.

## Mechanism

For n sensors, retain n(n−1) hypothesis weights per context. Eliminate inconsistent comparisons. If none survive, retain the previous singleton h as an anchor, if available. Canonicalize the concatenation of h and candidate g by numbering distinct indices in order of appearance. For example (7,2) → (7,5) becomes 0102. These equality patterns are architectural priors. Only their frequencies are learned.

Let c(s) count resolved transitions of signature s and m(h,s) count candidate rules of type s. On contradiction, give g weight

    1[g agrees with feedback] × (1 + c(signature(h,g))) / m(h,signature(h,g)).

This amounts to a symmetric pseudocount per signature and uniform allocation within each signature before conditioning. Without the divisor, increasing n would give disjoint rewrites quadratic prior mass, regardless of experience. Renaming sensors preserves signatures by construction. This is an inductive bias, not learned invariance. Increase one count only when a unique successor survives. A new contradiction with an ambiguous anchor restarts flat. Noisy observations can corrupt the inferred changes. The learned histogram estimates frequency among *resolved* changes, which can be selection-biased.

Predictions marginalize the surviving weights. The active arm chooses the closest probability to 1/2 from a pool of 32 then 31 then 30, maximizing binary entropy for deterministic hypotheses. The verification arm spends its first extra question maximizing absolute disagreement with the pre-correction prediction. If the old account predicted that label with certainty, it rolls back that provisional change. Otherwise it keeps the new account. Two entropy questions follow. Random-check uses the same rollback rule with a random first question. These are designed strategies. They are never given a target kind.

**Exact limitation.** For a known comparison, reversing its order flips every result because ranks are distinct. One erroneous label on the stable comparator produces exactly the same first observation as a genuine reversal. The paired generator uses the same input, support, candidate pool and test vectors. With equal prior chances, every deterministic first answer has mean accuracy 1/2 across those two worlds. A randomized answer cannot improve the expectation. For a probability p, paired Brier loss is (p−1/2)² + 1/4. One additional reliable observation distinguishes these two possibilities perfectly if the initial comparison is known. It need not distinguish partial rewrites. This is why reporting only the matching-history diagonal is misleading.

## Comparisons and decisions

- Primary descriptive effect is fixed-prior Brier loss minus Janus loss after one correction, by history, target, width and stage. Positive favors learned revision. Compare final with birth, matched with mismatched histories, and inspect the full matrix. At birth the fixed and learned priors must agree.
- Fixed removes learned counts at equal lifetime, flat restarts uniformly over pairs, invert strongly prefers reversal, frozen ignores impossible observations, Janus uses the learned prior. These five use random follow-ups. Active, verify and random-check each receive exactly three extra labels. Query compute differs. Ties earn half accuracy. Exact retrieval of a support input cannot help on the disjoint test set.
- A constant reversal heuristic can win reversal alone. Require gains on both partial edits and compare against flat before claiming useful structural transfer. Report harm under changed regimes. Evaluate verify against active and random-check separately. Stable noisy probes test the cost of premature revision. A gain over active alone does not establish query selection value.
- Retention probes the first six final rules on 32 unseen vectors after intervening lessons. Storage is explicitly indexed and protected. This is a check for corruption, not evidence of learned interference control. The 64-context eviction limit is tested separately. No gradients, neural parameters, optimizer, replay database or hidden teacher exist. Deduced rule weights, transition counts and a per-context timestamp are persistent. At most six non-identity equality types receive counts. Candidate search and scoring each take O(n²) per input. Reported JSON sizes exclude process overhead, cached rule tuples, redundant audit copies and temporary fork memory.
- Results are grouped by seed before calculating standard errors. Do not count correlated vectors as independent replications. No aggregate intelligence score, formal promotion or sealed confirmation. If partial rewrites fail under richer operators, test a learned relation representation against this fixed one. If verification overreacts, compare a posterior over transient errors and persistent changes, with repeated noisy feedback and a cost for asking.

## Teach an individual

From the repository root with Python 3.11+, run `python -m experiments.janus.teach janus-life`. Enter a line at a time.

```text
predict gate 0 2 1 3
teach gate 1 0 2 1 3
teach gate 0 3 0 2 1
ask gate [[2,1,0,3],[3,2,0,1]]
state
quit
```

Return with the same command. The latest numbered snapshot restores the learner. Inputs are distinct ranks 0 through n−1 with 4–24 sensors, and feedback is 0 or 1. A cue keeps its width. Only teach writes a revision. Each JSON includes before/after prediction, input, parent state digest and complete state. Keep one writer per directory and keep private histories outside Git. The interactive console uses the basic update. Verification is evaluated on experimental forks. The console is a restricted teaching interface, not a language model.

## Reproduce and continue

Use the repository train and test extras, a CPU runtime and one thread. Run from the repository root.

```sh
python -m pytest -q tests/test_janus.py
python -m experiments.janus.screen pilot ../janus-pilot
python -m experiments.janus.screen screen ../janus-output
```

For the larger run, open the notebook in Colab on CPU and Run all. It fetches the exact public base commit and expands the included new files. Requires Git, Python 3.11+, torch, NumPy, pytest and matplotlib. Regenerate with `python tools/build_janus_notebook.py`. The pilot uses seeds 81–84 and width 10. The external screen uses 201–232, widths 8 and 12, 16 test draws per target per seed. It covers 128 histories, 61,440 test forks before policy branching. This is exploratory replication with new seeds. Freeze a separate independent confirmation set after reviewing failure modes.

The runner checks Gauntlet selfcheck, v4 and IVIL calibration, Palantiri doctor and three shields, the focused tests and the GauntletBridge Stage 0 fixture. All four data checks must pass. No live neural adapter or loss exists, so H01, L01–03 and A01–02 return NOT_APPLICABLE. The task-specific CPU evaluator is separate from Gauntlet GPU and IVIL capability scoring. No C01–C07 overrides. No GPU scorecard or scientific completion is claimed.

Re-run the same command and output directory with unchanged source and Python version. Each job resumes from its last atomic block. Seeds and block indices reconstruct isolated random streams. Completed jobs skip work. A failed job leaves a traceback and does not block other jobs. Interrupted jobs can repeat the open block. Save the whole output directory before a runtime expires. The final janus.zip includes per-history checkpoints, measurements, protocol, logs, source and tests. The protocol fingerprints learner code and Python. The notebook separately pins infrastructure. Each JSON wraps state with an integrity digest. Inspect metrics by block/width/history/target. Check all trajectories before interpreting averages.
