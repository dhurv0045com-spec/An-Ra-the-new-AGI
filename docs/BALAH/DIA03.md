# DIA-03 | Can AnRq learn something we did not specify?

**26 December 2026 · BALAH · exploratory CPU study**

[Teach Loom offline](../../notebooks/BALAH_LOOM.ipynb) · [Experiments](../../experiments/dia03/) · [Measurements](../../Experiment%20Result/BALAH/) · [36 branch snapshots and research sources](DIA03_SOURCES.md)

**The strongest evidence is for reuse. The larger question remains open.** On 32 tests with both kinds of answer in the holdout, a learner with three earlier procedures solved 32 exactly. Removing the relevant procedure reduced this to 29. The designer supplied the operators, chose the task family and constructed informative examples. No independent teacher has yet tried the frozen learner. Loom is a separate symbolic prototype. It has not been integrated into Optimus or demonstrated general intelligence.

## What would count as progress?

A new task name proves little. Ask what the learner could already express, what its earlier experience changed, which observations were necessary and what survives when the teacher leaves. A stronger claim needs a rule devised independently after the learner is frozen, disjoint challenge inputs, and an intervention on the learner's history. Improving the ability to learn would mean that the same learner changes how it gathers or uses evidence and benefits on subsequent, structurally different lessons. We have evidence against a broad version of that last claim here.

### A first independent lesson

1. Use the [self-contained notebook](../../notebooks/BALAH_LOOM.ipynb). Keep the learner source fixed at SHA-256 `8dab40ec55770310e1322354957520dd32c4491923a6f8eee0b24f842b186e16`. A teacher who has not seen the example tasks should choose a consistent yes/no rule on strings over two characters. Write it down privately before teaching. Keep the answer key outside the notebook.
2. Preselect a pool of at least 64 unique test inputs, including long strings and near misses. Reserve both answer classes. If teaching overlaps some inputs, use the first 32 unused ones in the prespecified order, reporting exclusions and class counts. Reject a one-class evaluation. Record the first attempt even if it fails.
3. Set BEGIN to True. Spend 64 binary answers, pause and restart once, then save the lesson history. A failed fit counts. No editing the source or relabeling a question during the trial.
4. Supply only the unused words and save the prediction receipt. Then enter GOLD. A provisional pass requires all 32 correct, no abstention and identical predictions after a fresh load and an intervening lesson. A later counterexample overturns the pass. Keep failed receipts and the first distinguishing input.
5. Compare the stored-program and no-prior scores. The latter shares queried examples and question policy. It isolates prior contents only. On a first lesson both should agree. For a claim about learning how to learn, repeat from fresh and educated histories on new lessons at matched label and symbol budgets.

The teacher can see the learner and alter files. Digests detect accidental changes, with no protection against a teacher rewriting history. No finite sample establishes that an architect never anticipated an ability. Record how the teacher chose it, and whether the learner needed a new representation or only a different combination. The notebook deliberately uses no external services, packages or GPU.

## How a convincing success failed

Loom asks for answers to strings, groups prefixes by their responses to continuations and constructs an executable state machine. When a prediction conflicts with a purchased answer, an additional continuation can separate states. The teacher supplies no states, task ID or free counterexample. Earlier useful continuations can bias future questions. The judge independently checks the reachable product of learned and true machines, and never feeds that result back into search.

**First attempt.** After meters of periods 2 through 5, the learner failed on period 7 in 20/20 runs at 80 labels. It accepted a four-state explanation in the first run, refuted by `xxxxxy`. All stored executables survived a reload, but none of the 20 histories had learned all four earlier meters exactly. Persistence and correctness need separate tests.

**Intervention.** Probe apparent self-loops with repeated symbols before a diagnostic suffix. With a new 128-label education and test budget per task, compare methods from the same saved state on seeds 31–40. The first and second attempts have different budgets. The useful comparison is within the second screen.

| Exact over all finite strings | Random probes with learned hints | Loop probes with learned hints | Loop probes with reset hints | Loop probes with scrambled hints |
|---|---:|---:|---:|---:|
| Period 7 | 0/10 | 6/10 | 5/10 | 2/10 |
| Roles reversed | 0/10 | 1/10 | 4/10 | 6/10 |
| Unrelated machines | 10/10 | 10/10 | 10/10 | 10/10 |

Loop probes used 978 input symbols on average for the new period versus 931 with random probes. A judge's first exact candidate is an offline diagnostic, never a stopping signal. All ten period trials contain two words with identical old output vectors but different new labels. This excludes every pointwise decoder of those vectors. Programs with internal state, access to raw words or sequential calls can still solve it. The role swap exposed negative transfer from symbol-index hints.

### Changing the language of programs

A finite machine cannot recognize equal numbers of u and v at every length. For i and j distinct, appending i copies of v distinguishes the prefixes u^i and u^j. The number of distinguishable prefixes is unbounded. I therefore **supplied** integer counts of letters and adjacent pairs, a small coefficient search and later conjunction. Loom selected expressions and biases from labels. The programmer provided these representational changes.

Across ten seeds and two question strategies, the first three lessons recovered equal counts, one more v than twice the number of u, and equal counts of uu and vv. Each used 64 labels. Training lengths reached 26 and held-out lengths started at 28. Each lesson had 48 long test entries, which can repeat. All three passed 20/20 runs after reload. Palindrome recognition passed 0/20. There was no demonstrated gain from the extra disagreement probes.

The fourth lesson required n copies of v followed by n copies of u. **Six programs got every long test right, yet all six were wrong.** Exhausting all 2,047 strings through length 10 exposed shortcuts including `uuvuv` and `uvuvv`. Overall there were 16 wrong programs and four failures to fit. The length test mostly preserved the same ordering and made a poor judge.

After inspecting the failure I added conjunction and replayed identical evidence. A reused equal-count predicate plus zero occurrences of uv is sufficient at every length. No uv forces all v before all u, and equal counts fixes the two block lengths. Reuse and a broad fresh search both solved 8/20 at 32 labels and 20/20 at 64. A restricted search with or without unrelated prior procedures solved none. This is a development repair.

**The apparent 10.7-fold search advantage disappeared.** Exhaustive selection tested 576 candidate-example pairs with memory and 6,144 from scratch. Stopping at the first consistent solution cost 448 for both. Neither count measures elapsed time, expression complexity, neural FLOPs or the 192 labels spent on prior education.

### Does memory ever matter under the stronger control?

[Variants](../../experiments/dia03/variants.py) crossed the three previously learned concepts with six count features and four intercepts. Of 72 combinations, 35 supplied enough short words for the same 64-example design, including examples that defeat either conjunct alone. No test result determined eligibility. This is a structured curriculum with known relevant priors. Every arm received the identical sample for each target. Evaluation covered all 4,031 remaining strings through length 11 per task, including all 3,072 strings of lengths 10 and 11. Three targets had no positive example outside support.

| Search | All 35 exact tasks | Both classes present, 32 tasks | Mean candidate-example checks |
|---|---:|---:|---:|
| First fit with prior procedures | 35 | 32 | 426 |
| First fit after removing the relevant one | 33 | 30 | 1,750 |
| First fit from scratch | 33 | 30 | 1,622 |
| Notebook solver with prior procedures | 35 | 32 | Unmeasured |
| Notebook solver after removing the relevant one | 32 | 29 | Unmeasured |
| Notebook solver from scratch | 32 | 29 | Unmeasured |

First fit benefited in checks on 14 tasks, cost more on 10 and tied on 11. The mean is sensitive to enumeration order. Two first-fit accuracy gains occurred with more work. The notebook comparison calls its program selector on the same supplied examples, bypassing its interactive question chooser. Results concern this finite family, with one sample per target and correlated tasks. Prioritize independent lessons and randomized search order before scaling.

## What earlier BALAH evidence can support

### Optimus-1 and revision

[Audit](../../experiments/dia03/audit.py) retrained the first three stages and both edits on CPU for seeds 701, 727 and 751. The separate teacher and interface cannot write the consolidated tables and were omitted. An ideal library of 18 functions has 324 ordered pairs and 292 distinct resulting functions. Across 4,896 three-example cases the expected held-out accuracy from uniform consistent pairs was 99.6875%. The generator strongly favors composition.

For a fairer test, cache compositions of the actual learned parent probabilities. Give each learner the same stage-four batches including duplicates. Score all 30 unseen cells exactly. At 96 labels, with 58–67 distinct observations, pair search and a function-weighted version got 30/30 on every seed. Optimus got 25, 28 and 30. At 192 labels all three runs reached 30. The search cache costs 685,584 bytes and 31,104 likelihood reads at 96 labels, in addition to prior education. Earlier success is compatible with highly effective reuse of a known composition family.

[Revision](../../experiments/dia03/revision.py) found unique ordered parent pairs (8,5) and (8,2) for skills 14 and 23. Changing 8 by seven makes all 23 entries stale in each descendant. With five proposed causes, one or two probes separated a glitch, local exception, global replacement, interface change and retrieval fault. Each gave zero errors on 2,016 held-out calls. Restricting access to the same context, task and channel left four causes indistinguishable after a persistent change. The diagnostic abstains. The initial address and candidate explanations were supplied.

[Optimus-2](../../Experiment%20Result/BALAH/OPTIMUS2_REPORT.md) at 2706dd0d already demonstrated propagation into 16 and 24 and a local override in 16. Its runner specifies which unlock operation to perform. The unresolved step is deciding what changed and when to refrain from writing. Keep that live graph as a baseline. The separate noisy-question test does not update it.

### Optimus-2 noisy teacher

The published G3 result remains **HOLD** at 81.28% versus 67.66%, below the 15 percentage point margin. The original policies receive different noise and leave different questions for scoring. The simulator always changes a corrupted answer. The learner's mixture allows unchanged answers and its posterior sharpens evidence. The follow-ups compare that original inference to a joint change using the exact forced-swap likelihood and unit temperature. They do not separate those two effects.

| Three questions, accuracy | Random | Information gain | Expected accuracy policy |
|---|---:|---:|---:|
| Block one target, original inference | 66.57% | 79.28% | 81.34% |
| Block one target, corrected inference | 66.96% | 80.18% | 83.73% |
| Grade every unasked coordinate, original inference | 65.94% | 79.67% | 80.04% |
| Grade every unasked coordinate, corrected inference | 66.53% | 81.60% | 81.42% |

The [paired study](../../experiments/dia03/paired.py) blocks the same target for every policy and shares the corrupted answer at each index. The last policy knows which index matters, never its label. It maximizes expected correct prediction on that index after one more question. Each of three CPU fits sees four panels of 64 rules × 13 targets. These rules come from the training bank.

The [pool study](../../experiments/dia03/pool.py) uses 16 new noise panels per fit. Its last policy maximizes expected correct predictions over all coordinates that would remain. The evaluation set again depends on the policy. Corrected information gain beats corrected random by 14.91, 15.14 and 15.16 points for the three fits. The 15.07-point mean is fragile. This follow-up changes the protocol and omits the passive arm. It cannot upgrade the earlier gate. Freeze the comparison and test independent fits before making a promotion decision.

### Hexcore scoring check

At [anra-hexcore 0e4f8690](https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI/tree/0e4f8690/research/green), the five-model filename hides a six-entry registry. The Briareus wrapper uses a sequence parser and readout. The frontier choice scorer uses shifted logits over the joined prompt and answer. Bidirectional context in this parser can see a suffix during scoring. With the corresponding BALAH V4 parser, fresh width-32 weights and seed 61, replacing only the suffix changed prefix logits by maxima 0.331, 0.323 and 0.310 at lengths 4, 12 and 32. Suffix gradients were nonzero. Padding moved logits by less than 0.000001. Require prefix-only scoring or validated causal masks before interpreting that wrapper as a next-token baseline. This check establishes a possible information path. It estimates no trained score inflation and says nothing adverse about full-input classification.

## Reproduction and decision

Use Python with this repository's NumPy and CPU PyTorch. Run from the repository root in a fresh output directory. The compact evidence is in the five DIA03 JSON files under Experiment Result/BALAH. Timing depends on the machine.

```sh
mkdir dia03-out
python -m experiments.dia03.audit dia03-out/audit.json
python -m experiments.dia03.arena dia03-out/loom.json
python -m experiments.dia03.screen dia03-out/stress.json
python -m experiments.dia03.extrapolate dia03-out/general2.json
python -m experiments.dia03.repair dia03-out/repair2.json
python -m experiments.dia03.collect dia03-out dia03-out/summary.json
python -m experiments.dia03.variants dia03-out/variants.json
python -m experiments.dia03.paired dia03-out/paired.json
python -m experiments.dia03.pool dia03-out/pool.json
python tools/build_loom_notebook.py
python -m pytest -q tests/test_dia03.py tests/test_optimus2.py tests/test_janus.py tests/test_janus_joint.py tests/test_echo.py
```

Gauntlet selfcheck, v4 and IVIL calibration, Palantiri doctor and the three shield commands through Level 9 passed. These are engineering checks. No Gauntlet cognition score, independent confirmation, GPU training or scientific completion is claimed for Loom. The separate [Echo T4×2 campaign](ECHO.md) remains pending.

**Decision for the next agent.** Preserve the first failure under a frozen learner. Identify the cheapest competing explanation, give it the same evidence, and try to falsify both on a new teacher's rule. If a human adds a primitive after seeing a failure, credit that improvement to the human. The next model change worth testing is whether the learner itself can identify when its current representation is inadequate and select an informative question or a different representation without being handed the cause.
