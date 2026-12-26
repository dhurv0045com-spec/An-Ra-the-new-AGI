# DIA-04 | Can earlier programs teach AnRq which question to ask next?

**26 December 2026 · BALAH · CPU experiments**

[Run the Apprentice notebook](../../notebooks/BALAH_APPRENTICE.ipynb) · [Question selection](../../experiments/dia03/analogy.py) · [Measurements](../../Experiment%20Result/BALAH/DIA04.json) · [Initial plan](DIA04_PLAN.md)

**Earlier procedures changed which questions the learner could ask effectively.** With mixed earlier lessons, it learned 47 of 48 related rules on a fresh set of seeds. The identical learner with an empty bank solved 23. On independent endings, prior experience hurt performance, with 12 of 48 versus 16 for the empty bank. A teacher can still give it a rule that its search almost never discovers. These results concern binary finite-state lessons. The architect supplied both the state-machine learner and the operation that extends a word by insertion. The learner discovered useful instances of that operation. Whether AnRq can invent an unforeseen ability remains open.

## What changed in the learner

In the [earlier study](DIA03.md), an old hint often directed the learner to the wrong symbol. In a replay, it asked dozens of questions before finding that `yyx` was different. There are two separate problems. An old skill might predict which questions to ask, and the current lesson can reveal which interpretation fits.

1. Start from stored executable programs. Find a shortest input that changes each program's initial answer by traversing its reachable states. No teacher access or task ID is needed.
2. Look for an insertion turning one such string into another. For example, `rrs` and `rrrs` suggest continuing to insert r. Give more weight to edits that predict further old examples. Try both symbol mappings.
3. Use these suggestions only while all current answers agree and the observation table has no outstanding evidence request. Keep every third free choice for exploration. A teacher charges one label and the full length of each input. A contradiction triggers ordinary state refinement.
4. Require a consistent procedure and at least two distinct observed answers before saving. Preserve unfinished lessons, including the pending question. A fresh process can resume from the JSON snapshot.

The notebook is an offline worked example and an optional interactive teacher. The demonstration first obtains a positive answer on question 14 with memory and question 70 without it. Both eventually pass all 2,047 strings through length 10. The private section starts empty. This is a new experimental interface. The original [Loom blind notebook](../../notebooks/BALAH_LOOM.ipynb) remains frozen.

## 1 · Replaying the failure and separating the causes

The first screen used only old continuation statistics. It derived repeating blocks from pairs of old useful suffixes, tried both mappings and prioritized a sequence after observing different replies along it. Static uses the same edits without that prioritization. Fresh generates generic one- and two-symbol blocks without earlier experience. The older transfer and reset arms use DIA-03's loop probes.

All new lessons share a maximum of 128 labels and 1,024 input symbols. Earlier checkpoints use 64/480 and 96/768. A judge compares the reachable product of the two finite machines, so an exact pass covers every finite input. It never supplies counterexamples or stopping decisions to the learner.

| Exact at final budget | Old hints | Reset | Fresh | Static | Adaptive |
|---|---:|---:|---:|---:|---:|
| Original role reversal, 10 replays | 1 | 4 | 10 | 10 | 10 |
| Varied meters, 24 trials | 9 | 8 | 23 | 24 | 24 |
| Exact delay with overflow, 24 | 0 | 0 | 16 | 24 | 24 |
| Independent suffix, 24 | 6 | 8 | 8 | 7 | 7 |
| Random machines, 24 | 24 | 21 | 22 | 24 | 24 |

Fresh search solved the original role reversal. The delay result supports a benefit from prior patterns. At the final budget the adaptive policy tied the static one in every row. At 96 labels it got 21 varied meters versus 16 for static. Earlier success can reflect a more efficient order. The suffix regression rules out general promotion of this policy.

## 2 · Removing the clue about which history to use

The crossover, the mixed experiment and the write check were follow-ups prompted by the screen. Only the initial screen had a prior local plan.

The crossover taught one of four groups of short endings and tested longer ones. Selecting the matching group externally got 41/48. Generic fresh search got 23/48. Even this comparison reuses only 24 distinct target words. To remove the hint, pool the four groups of executable programs and shuffle their order. On those same trials, extrapolating shortest paths got 39/48, versus 33/48 for mixed continuation statistics and 15/48 when the order of symbols in each old path was randomized.

Next, draw four random three-character bases, insertion sites and symbols per history. Teach the shorter variants in a shuffled stream of 12 lessons, up to 1,536 labels. Hold out longer variants and vary the symbol mapping. Independently drawn controls have matching lengths. No teacher supplies a family identifier, target length or insertion site. Each target starts from a copy of the same history.

| Seeds 311–322, 48 trials per row | Fresh | Continuation statistics | Shuffled paths | Intact paths |
|---|---:|---:|---:|---:|
| Longer related endings | 9 | 21 | 30 | 45 |
| Independent endings | 8 | 12 | 9 | 8 |

The intact arm won 15 paired comparisons against shuffled paths and lost none on related endings. It averaged 982 symbols against 969. Against fresh search on independent endings it won six and lost six. All 48 related target endings occurred in the proposed list, versus nine independent ones. The test generator deliberately favors the insertion operation. The shuffled control retains symbol counts, which can itself be useful. The 48 related trials use 36 distinct strings and only 12 histories. Scores are descriptive and trials sharing a history are correlated.

## 3 · What should enter memory?

When all answers are identical, the constant rule and a rule that changes only on an untested ending are indistinguishable. Apprentice exhibits a specific missing ending and defers the write. A teacher can continue the lesson. This is a conservative choice, with a clear cost.

| Fresh seeds 411–422, 48 trials each | Empty bank exact | Fresh search exact | Exact saved | Wrong saved | Deferred | Incomplete |
|---|---:|---:|---:|---:|---:|---:|
| Related | 23 | 15 | 47 | 0 | 0 | 1 |
| Independent | 16 | 11 | 12 | 0 | 30 | 6 |
| Random machines | 44 | 42 | 44 | 3 | 0 | 1 |
| Constant | 48 | 48 | 0 | 0 | 48 | 0 |

Empty bank uses the identical path-based algorithm without earlier programs. Fresh search uses generic edits. Both baseline columns grade raw predictions before any write filter. Without the filter, the educated learner got 47, 12, 44 and 48 exact respectively. It would have stored 30 incorrect independent endings. All 48 genuine constant trials were deferred, covering two distinct constant rules. Three wrong programs still entered memory after nonuniform answers. Consistency with observed examples cannot certify correctness. The random generator's original Y/N labels initially triggered the binary input check. The harness now maps those to 1/0 before teaching and grading.

**Decision.** Keep Apprentice experimental. The sharpest next test is an independent teacher's family that cannot be reached by repeated insertion. Test whether the learner can discover a different transformation from evidence. Count the cost of the earlier education and collect false writes on tasks with two observed answers, especially those that fooled the current guard. Do not merge this into the neural model on this evidence alone.

## Reproduction

Use the repository CPU environment. The learner and notebook use only standard Python. The first two commands reproduce the original comparisons. Remaining commands generate the follow-ups. The compact file keeps outcome strings ordered by seed and within-seed index. Raw runs belong outside version control.

```sh
mkdir dia04-out
python -m experiments.dia03.transfer replay dia04-out/transfer-replay.json
python -m experiments.dia03.transfer new dia04-out/transfer-new.json
python -m experiments.dia03.crossover dia04-out/transfer-cross.json
python -m experiments.dia03.mixed dia04-out/transfer-mixed.json
python -m experiments.dia03.guard dia04-out/transfer-guard.json
python -m experiments.dia03.transfer_report dia04-out dia04-out/summary.json
python tools/build_apprentice_notebook.py
python -m pytest -q tests/test_dia04.py tests/test_dia03.py tests/test_optimus2.py tests/test_janus.py tests/test_janus_joint.py tests/test_echo.py
```

Gauntlet selfcheck and both calibrations passed. Palantiri doctor and all three shields through Level 9 passed. These checks qualify the infrastructure. The measurements above come from an exact finite-machine judge. The GPU was unnecessary. There is no neural training or general intelligence score here.
