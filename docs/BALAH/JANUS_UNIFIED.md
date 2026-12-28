# Phase I | Janus 2 Unified

**Engineering milestone complete. Revision B merits replication.** A 1,731-parameter
neural learner with an explicit permutation solver reused old demonstrations,
used discarded guesses, and chose useful new examples in an eight-bit task.
It has no language training, open-ended rule discovery or persistent memory
across lessons. The earlier Meridian Janus2 binary stream model is unchanged.

## What runs in one learner

[Model](../../experiments/janus_unified/mind.py) · [Feedback constraints](../../experiments/janus_unified/constraints.py) · [Teaching interface](../../tools/janus_session.py)

1. Four demonstrations, six yes/no replies on one probe and up to three
   new demonstrations make up a 13-row episodic memory.
2. For each output position the model considers eight possible input
   positions. A trained gate weights prior observations against new ones.
   A shared neural network scores all 64 possible connections.
3. In B a programmed solver counts compatible mappings within groups of
   identical input columns. It removes disjoint rejected events, conditions
   on a hit, and adjusts learned edge weights. Inconsistent feedback falls
   back to neural scoring. Only recent demonstrations constrain the solver.
4. The learner requests the unused example with greatest summed predicted
   bit variance. Only that example's label enters the next prediction.
5. A critic trained on bit accuracy estimates first-pass quality. With
   confidence below 90% or maximum column imbalance above 0.05, B runs four
   rounds of column and row normalization. The critic targets fast bit
   accuracy, not the probability that an entire word is correct.

The hypothesis family, counting, acquisition rule, refinement and stopping
thresholds are supplied by the designer. Training changes the trust gate,
edge scorer and critic. The network learns from random purchases during
training. Active choices emerge from applying the fixed policy to its predictions.

## Why the first version was held

[A registration](JANUS_UNIFIED_PLAN.md) · [A measurements](../../Experiment%20Result/BALAH/JANUS_UNIFIED.json)

A learned from signed reply features alone. It got 5,445/6,912 words right
across rare, alternating and third-rule returns. Removing rejected guesses
cost only 12 answers overall and improved one seed. Routing lost 160 answers
against always refining. Both violated the registered checks.

## Revision B and frozen transfer

[B registration](JANUS_UNIFIED_B_PLAN.md) · [B measurements](../../Experiment%20Result/BALAH/JANUS_UNIFIED_B.json) · [Transfer registration](JANUS_UNIFIED_TRANSFER.md) · [Transfer measurements](../../Experiment%20Result/BALAH/JANUS_UNIFIED_TRANSFER.json)

Each column scores exact eight-bit words. An error on any bit loses that word.
The transfer generator moved the returning rule to different positions.
The last column assigns the highest probabilities to as many ones as the
input contains. Each policy uses the same decoder within a column.

| Policy | B development, 6,912 words | Transfer, 9,216 words | Transfer preserving ones |
|---|---:|---:|---:|
| Unified B | 81.66% | 87.88% | 88.41% |
| Always refine | 81.66% | 87.93% | 88.41% |
| Ignore rejected guesses | 79.92% | 85.96% | 87.10% |
| Single pass | 69.81% | 76.70% | 86.34% |
| Remove prior memory | 65.09% | 65.72% | 75.36% |
| Uniform exact recent solver | 54.66% | 57.62% | 76.20% |
| Random purchases | 52.45% | 58.89% | 64.11% |
| Meridian backbone | 0.06% | 0.08% | 2.65% |

B passed all registered development checks on fresh seeds. Compared with
ignoring rejected guesses it gained 35, 62 and 23 words per seed. It skipped
1,044/6,912 refinement calls with no overall loss on the three development
schedules. On transfer it skipped 526/4,608 calls and lost five words to
always refining under original scoring. Preserving ones eliminated that gap.
Skipped calls measure conditional work. They do not imply a proportional speedup.

The transfer totals are 8,099/9,216 and 8,148/9,216. All three seeds passed
both decoder comparisons. The transfer generator reuses words and rules
across schedules within each seed. This gives 384 underlying draws, each
with three histories and eight queries. There are only three training seeds.
A and B use different seeds. Differences across columns or revisions do
not isolate the effect of any one change.

**Failures remain.** B got only 26/2,304 on the independent-rule control.
The exact solver had lower overall bit Brier loss than B (0.0668 versus
0.0684) despite worse exact words. With seed 307 on a separate live lesson
(generator seed 81345, one rare case, old order 1,1,0,1), all six probe
guesses missed. It asked for 00111001, 10001101 and 01011110 and got only
3/8 follow-ups right. Average gains do not guarantee reliable adaptation.

## Evidence and limits

Each trained arm used 256 AdamW updates of 32 episodes per seed. The
60,040-parameter one-layer Meridian backbone had the same examples and
interaction budget. It had no explicit permutation machinery. Its poor
performance under this short schedule says little about scaling. FLOPs,
learning rates, inductive biases and auxiliary losses differ. Within-model
ablations share weights and budget ceilings. No FLOP-matched or sealed
confirmation was run. The independent generator is local and visible.

The Palantiri compiler records paired plans. A local CPU runner verifies
the next optimizer step from a checkpoint, weight identity before and
after intervention, and predictions after cold bundle loading. Experiments
ran on one CPU thread. Timing includes the recovery check. Only the short
step-one recovery is tested. This runner does not resume long training.

GAUNTLET Stage 0 passed nine checks, including causal, gradient and batch
checks. Its data fixture covers the shared permutation interface on fully
observed Meridian examples. Separate tests enumerate all 40,320 mappings
at four prefix lengths on eight histories. Stage 1 passed four numeric
checks, with ten unavailable. The initial Stage 2 reports lacked paired
case outcomes. [The review](../../tools/janus_unified_review.py) joined
training counts and the first unseen query per history. G01 and G02 passed.
G03 and G04 lacked shared cognitive metrics and sealed cases. No generic
cognition score or GPU performance is inferred.

## Reproduction and use

Use source 1406999a for A and 5a3cc6b2 for B. The current tree runs B.
Run the repository health and calibration gates first. Use empty output
folders outside Git for fresh runs and the same environment for replay.

~~~powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '1'
python -m experiments.janus_unified.train ../pilot --smoke
python -m experiments.janus_unified.train ../pilot --smoke --replay
python -m experiments.janus_unified.train ../study
python -m experiments.janus_unified.train ../study --replay
python -m tools.janus_unified_review ../study
python -m tools.janus_session ../study/conditioned-307/weights.pt
~~~

The session accepts one JSON line with prior (four input/output pairs),
probe (one eight-bit string), replies (six guess/boolean pairs), and pool
(eight input strings). Answer each of three printed questions with a raw
eight-bit label. Finally supply a JSON list of fresh eight-bit queries.
No two inputs may be equal or complementary. The result includes predicted
words, per-bit probabilities, estimated fast accuracy and refinement status.

The frozen transfer audit checks the recorded B weight digests. Run
`python -m tools.janus_transfer ../J2U-5a3cc6b2-study ../transfer.json`
against the original receipts. A repeated invocation checks all non-timing
fields. Each arm's weights and handoff bundle stay outside Git.

## Phase II handoff

Keep B as a baseline. Introduce interventions with causal effects beyond
position permutations. Test whether the learner can distinguish two worlds
that agree on passive observations and disagree after an action. Keep the
teacher private and compare the same actions, costs and held-out outcomes.
