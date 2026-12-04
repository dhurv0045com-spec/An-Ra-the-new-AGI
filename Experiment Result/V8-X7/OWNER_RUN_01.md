# X7 owner run 01 | Objective screening on two Tesla T4s

4 December 2026. **PARTIAL.** Nine of 205 registered fits completed, all at seed 7 on the same 20,267,976-parameter P-Ref+ architecture. One grammar-objective fit saved update 917 of 1,024. No worker error was recorded. There is enough evidence to describe seed-7 learning and localize errors. There is no qualified objective winner, architecture comparison, S50 scaling result or independent confirmation.

## What ran and what was verified

The supplied X7_ALL_OUTPUTS.zip is 2,446,573,432 bytes. Its source is 57a6ed2b49b6de72478b2121c57037e315d3f188. We checked the outer file inventory, all 75 manifest entries by size and SHA-256, the inner analysis ZIP against the same manifest, and all ten checkpoint pointers against their weight files. The complete arms' final scores and checkpoint references agree with their receipts. Rescoring used recorded public responses, without re-running neural inference or training. Archive hashes, family counts, trajectories, action confusions and checkpoint hashes are in [the compact metrics](OWNER_RUN_01_METRICS.json).

We checked 39 development panels, each with 1,408 parent groups across 22 families. Each group contains two worlds and two renderers per world. All 39 panels had the same parent IDs, prompts and targets in the same order. All 219,648 individual correctness flags and every four-view joint score reproduced. Repeated evaluations of these same parents do not supply additional independent training seeds. The development instrument recorded 5,632/5,632 public-oracle agreements. Of the 5,632 view prompts, 5,532 are distinct strings, with no conflicting expected answer for duplicate strings. This check covers within-panel duplication only.

## Learning curves

Entries count parents with all four responses correct, out of 1,408. Every arm began at zero. Gains and losses count paired parents that changed success relative to pure cross-entropy at update 1,024. Optimization seconds exclude evaluation and session overhead. The three belief-recipe arms used different training exposure from pure CE, so their contrasts combine recipe and objective effects.

| Objective | 256 | 512 | 1,024 | Final joint | Gained / lost vs CE | Optimization seconds |
|---|---:|---:|---:|---:|---:|---:|
| pure-ce | 655 | 687 | 783 | 55.61% | 0 / 0 | 481 |
| pairmargin-v2 | 667 | 534 | 782 | 55.54% | 31 / 32 | 1109 |
| difficulty-weighted-control | 694 | 701 | 780 | 55.40% | 47 / 50 | 498 |
| exactcf-v2 | 630 | 666 | 760 | 53.98% | 31 / 54 | 1079 |
| ecco-v2 | 686 | 589 | 614 | 43.61% | 31 / 200 | 516 |
| equivariance-v2 | 548 | 548 | 614 | 43.61% | 32 / 201 | 2137 |
| action-margin-v2 | 0 | 0 | 0 | 0.00% | 0 / 783 | 2063 |
| adaptive-margin-v2 | 0 | 0 | 0 | 0.00% | 0 / 783 | 2093 |
| step-utility-v2 | 0 | 0 | 0 | 0.00% | 0 / 783 | 3020 |
| grammar-ce-v2 | 532 | 565 | pending | pending | pending | pending |

Pure cross-entropy solved 783 groups. Pair margin finished one group behind, gaining 31 groups and losing 32. It used about 2.3 times the optimization time of pure CE. Difficulty weighting led CE at update 256 (694 versus 655) but finished three groups behind. ECCO declined from 686 to 589 and recovered to 614. That trajectory documents a drop on fixed development worlds. It leaves training interference, optimization dynamics and objective design as competing explanations. The six broad-fresh receipts share one exposure digest. All nine complete runs logged 1,024 successful updates.

## Where the model succeeded and failed

Every evaluated pair had a different expected response after the world edit. The pure-CE learner got both worlds right under both renderers in 783 groups. A fixed answer across the edit cannot pass those groups. That is evidence of input-sensitive prediction on this distribution. It leaves open which features the learner used.

The aggregate hides a large gap. CE passed 637/768 groups across X01-X12 (82.9%) and 146/640 across C01-C10 (22.8%). It solved 64/64 relational graph groups, 48/64 adaptive-memory revision groups, 18/64 open-world deduction groups and 16/64 self-check groups. Across all nine completed fits, no fit solved a single four-view group in finite-state rule composition, grid transformation, compositional instruction following, hierarchical ListOps or language-math transfer. That statement concerns joint success; a model can get an individual view right in those families.

Across all 5,632 views, pure CE generated 3,721 exact responses. Of the 1,911 errors, 1,712 had valid grammar and the right action but the wrong payload, 198 had valid grammar and the wrong action, and one was grammatically invalid. The first observable failure for most misses is therefore in the emitted value or sequence. A failure of rule induction, evidence binding or decoding could produce that pattern. **CAUSE UNRESOLVED.**

All three completed belief-trained objectives scored zero joint groups at every saved milestone. Individually they did get some views right at the final checkpoint (241 action-margin, 236 adaptive-margin, 133 step-utility out of 5,632). Their update counters and auxiliary activity show that training executed. The specialized training distribution and the objective change together in a comparison with broad CE. The missing belief-CE control is essential to interpreting these zeros.

## Compute, recovery and the next decision

The runtime recorded two Tesla T4s and a passing next-update parity check on both. The nine completed fits consumed 3.61 summed hours inside optimization updates. This excludes the partial fit, evaluation, profiling and other overhead. The archive supplies no end-to-end timing basis for turning that number into campaign wall time.

The final queue recorded 9 complete, 1 deferred for time, 62 eligible, 99 waiting for S2 completion, 30 waiting for a parent, and 4 blocked by missing X6 leaves. All 27 registered primary comparisons had incomplete cohorts. No objective was selected. Time deferral and missing prerequisites explain why this volume cannot settle later stages. They are distinct from empirical failures on evaluated cases.

**Resume the same source and protocol.** Mount the saved volume with the JSON files and all ten checkpoints exposed under Kaggle input, and attach ELENDRIL_V8_X6_FULL.zip for the four donor-dependent jobs. Recover the grammar run from update 917, preserve completed receipts, and complete S2 including belief-CE and seeds 19 and 41. Retain pure CE as the comparison reference. For the next diagnosis, compare the same worlds at each milestone and locate the first wrong payload token on rule, sequence and arithmetic families. A matched intervention must improve held-out behavior across seeds before assigning a causal explanation or advancing an objective. No training or checkpoint modification was performed during this analysis.
