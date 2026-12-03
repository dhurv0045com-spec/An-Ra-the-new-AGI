# X7 evidence intake and frozen X6 error analysis

3 December 2026. The supplied An-Ra-X7-execution directory is the source checkout at 19331f41. It contains the experiment, reproducible CPU qualification and historical replay data. No X7 campaign volume, job receipts or analysis ZIP were found there. The separate downloaded X7 notebook has three code cells with empty outputs and no execution counts. Its launch setting describes what a future execution will do. The outcome of any remote Kaggle run is unknown.

## Where the historical learner failed

We rescored the 40 saved public responses from X6-S1-broad-fresh-s7 by literal equality with the target and checked that all 40 IDs were distinct. All outputs were syntactically valid. Twelve were exact. The learner chose ANSWER on all 40 cases. In three cases that action was already wrong (two ABSTAIN, one QUERY). In another 25 cases the action was correct but its payload was wrong. For those 25 the observable error is in the emitted answer value or sequence. The internal cause remains unresolved. [Raw responses and checkpoint identity](../../research/x7/X6_BASELINE.json)

| Family | Exact responses |
|---|---:|
| C01_NOVEL_OP_INDUCTION | 1/4 |
| C02_FST_RULE_COMPOSITION | 0/4 |
| C03_GRID_TRANSFORM_ARC | 0/4 |
| C04_COMPOSITIONAL_SCAN | 0/4 |
| C05_RELATIONAL_GRAPH_CF | 4/4 |
| C06_OPEN_WORLD_DEDUCTION | 1/4 |
| C07_HIERARCHICAL_LISTOPS | 0/4 |
| C08_ADAPTIVE_MEMORY_REVISION | 3/4 |
| C09_METACOGNITION_SELF_CHECK | 3/4 |
| C10_LANGUAGE_MATH_TRANSFER | 0/4 |

The 3/4 self-check score is especially misleading in isolation. The model returned ANSWER:OK on all four cases, exactly matching a constant-response baseline on those cases. In hierarchical ListOps, four different targets elicited ANSWER:5 every time. In compositional instruction following, each of the four targets contained eight action tokens and each prediction contained four. Two predictions matched the last four target actions exactly. This warrants testing sequence truncation, recency and instruction binding separately. The traces alone cannot distinguish them. Four correct graph answers on one checkpoint likewise leave transfer to unseen structures open.

## What the graft probe establishes

A separate frozen seed-7 graft checkpoint was tested on three prompts. Disabling the donor changed the first-byte probability distribution on all three, with total variation between 0.0000000914 and 0.000000403. The highest-probability byte stayed fixed. The archived and repaired systems emitted identical full responses, including the same wrong induction answer. This probe compares first-byte distributions at a shared action prefix. A stronger measurement is the correct-versus-foil log-probability margin at the first byte where their payloads differ, conditioned on an identical prefix. [Measured graft intervention](../../research/x7/X6_GRAFT_PROBE.json)

## Next decision

Obtain X7_ANALYSIS.zip from the saved Kaggle output x7-volume. Check its volume manifest, source identity, admitted devices, job receipts, stage eligibility and evaluated seed coverage before reporting any X7 effect. Partial runs can support comparisons for fully observed matched cohorts. Preserve the full volume separately for training recovery.

For the first eligible models, compare paired worlds under unchanged wording and changed evidence. Balance ANSWER, QUERY and ABSTAIN targets. Record action correctness, conditional payload correctness and first divergent token. For composition, independently vary instruction length and the position of the changed subinstruction. Compare active, sham and dense controls across seeds. These measurements can distinguish failure to select an action from failure to produce its argument, and length sensitivity from position sensitivity. Any causal attribution needs a matched intervention that changes behavior on held-out worlds.
