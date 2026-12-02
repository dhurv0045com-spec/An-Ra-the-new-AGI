# ELENDRIL V8-X5 | B1 owner results | 29 November 2026

**Decision: retain the 14 fitted checkpoints and repair the evaluation before another training campaign.** Broader training coverage improved correctness on individual rendered prompts in all three paired seeds. It did not produce a repeatable gain when both worlds in a pair had to be correct in both renderings. The training pipeline couples rendering style to intervention status; the development evaluator measures the initial decision on just four parent groups per family. These features limit which scientific conclusions can follow.

## What the archive establishes

The owner supplied a 7,252,781,496-byte FULL ZIP from source `35eceaa464ac7acc40e60a2376f3b251db86668b`. SHA-256 `a9ee45174f25536cdd7a5b014977758258aa41f11049c4efdf4b22cd0a2b8aa0`. All 308 manifest-listed files verified by size and digest. The registry, individual and aggregate receipts, latest checkpoint manifests, component digests and inference leaf hashes agree for 14 completed jobs. These are 12 S20 R-Ref pure byte-CE fits and two seed-7 repeats. The receipts jointly report 14,336 successful updates, zero AMP skips and 2,605 summed job seconds (43.4 worker-minutes; excludes campaign overhead). Each run presented 16,384 training rows. Reconstructing all six repeated schedules reproduced the archived exposure digests. Their within-seed narrow/broad target-byte differences met the 3% per-family tolerance. Across all four cells, within-seed total target-byte spreads were ≤0.13% and total prompt-byte spreads ≤2.39%.

Only B1 training is evidenced. The generic confirmation lock says UNLOCKED; the archive contains development scores and no scored sealed confirmation or OOD cohort. The packaged rescore receipt is a PASS status without episode-level predictions. The X5-specific factorial report is written after generic export in the pinned runner. This analysis reconstructs the contrasts from the job receipts. FULL does not by itself establish Stage A scientific qualification or completion of later X5 stages.

## The 2 × 2 result

The published primary score takes the conjunction of four first-decision judgments per parent: base and edited world, each rendered two ways. There are 88 parents, 352 judgments per fit, equal family weights. Development used the same four parents per family across all fits. The design requested at least 64 per family and full terminal outcomes for tool tasks. Marginal accuracy measures correctness on one rendered world at a time. All numbers below exclude the duplicate controls.

| Training coverage | Sampling | Marginal accuracy | Joint accuracy | Parents correct jointly, seeds 7 / 19 / 41 |
|---|---|---:|---:|---|
| Narrow | Repeated | 31.91% | 11.36% | 12 / 4 / 14 |
| Narrow | Fresh | 32.77% | 9.09% | 4 / 10 / 10 |
| Broad | Repeated | 49.05% | 9.85% | 10 / 11 / 5 |
| Broad | Fresh | 44.03% | 8.71% | 10 / 8 / 5 |

* **Coverage.** Broad minus narrow averaged **+14.20 points marginal** (+20.17, +12.93, +9.52 per seed) and **−0.95 points joint** (+2.27, +2.84, −7.95). Improved average responses coexist with fragile paired behavior.
* **Freshness.** Fresh minus repeated averaged −1.70 points joint (−4.55, +1.70, −2.27). The coverage-by-freshness interaction averaged +1.14 points (+9.09, −10.23, +4.55). Three seeds, mixed directions and the small shared panel leave both questions unresolved. Exploratory paired resampling across seeds and family-stratified parents yields 95% ranges of −8.33 to +5.87 points for coverage, −5.49 to +2.08 for freshness and −10.23 to +10.99 for the interaction. Three training replicates limit the precision of these ranges. Repeated jobs all used cuda:0 and fresh jobs all used cuda:1; the two factors were never counterbalanced. Narrow uses seed modulo four: seeds 7 and 19 select motif 3, seed 41 selects motif 1. This samples two narrow motifs.
* **Training trajectory.** Mean joint accuracy at 0/256/512/1,024 updates was 0%, 17.90%, 12.50%, 9.75%. All three broad-fresh fits finished below their 256-update scores. The checkpoint at 256 was observed on this same development panel; choosing it now would require new evaluation. Mechanisms for the decline remain unresolved.
* **Repeatability.** The broad repeated duplicate changed seven of 88 joint outcomes relative to seed 7; the fresh duplicate changed eight. Net scores changed by one and two parents respectively. Both repeats had matching exposure digests and used the same device as their original. The duplicates are useful same-device repeatability checks. They cannot separate device from exposure.
* **Family outcomes.** C01 rule induction, C02 transducers, C04 instructions, C06 deduction, C09 metacognition and C10 arithmetic each had zero final joint successes in all 12 factorial fits. C03 grid transformation had one successful model-parent result in total. C08 memory revision had five. Different task definitions and denominators preclude treating these as numerical regressions from X4. All per-seed family scores and milestone counts are available in the metrics.

## What the test actually measures

**A family-only negative control reaches 9/88 joint (10.23%) and 148/352 marginal (42.05%).** I fitted one constant typed answer per family on 32 independent training pairs per family using the same edit policy and a separate generator namespace, with lexicographic tie breaks. It received diagnostic family identity and ignored all evidence. It exceeded three of the four cell means on the joint endpoint. The joint wins are possible because nine of the 88 purportedly changed pairs have the same first target. Six of those are in X10 and X12. Some share a sensible initial action despite different hidden states; terminal outcomes would distinguish them.

**The production panel fails its own public-oracle agreement check.** I regenerated all four presentations of all 88 parents using the pinned evaluator coordinates. On eight edited worlds the public oracle either disagreed with the stored first target or raised an error in both renders (16/352 judgments). For C07 motif 2 the generator labels the edited expression ANSWER:9 while the solver returns ANSWER:8. Two other C07 edits produce solver exceptions. Five discrepancies occur in tool-toggle worlds. The disagreement alone cannot tell us whether every tool label or policy is wrong. Of 88 parents, 74 have differing first targets and pass the oracle check on both sides in renderer 0. The compact metrics retain the original score, this exploratory diagnostic subset, and the IDs and discrepancies. Subset scores cannot substitute for fresh confirmation.

**Rendering style was a training cue.** In `experiments/x5/tasks.py`, the default train renderers are (0,1). `build_semantic_group` always renders the base in 0 and the edit in 1. Both B1 training schedules use that default. The score in `experiments/x5/eval.py:compute_b1_joint_endpoint` crosses both sides with both renders at evaluation. This makes the crossed cells a valuable shortcut diagnostic. The experiment needs a training counterbalance before attribution to the neural architecture.

**Frozen-weight rendering intervention.** I restored the broad-fresh seed-41 checkpoints at 512 and 1,024 updates. On CPU in FP32 I scored the same 88 parents (352 views at each checkpoint). In the matched column the base used template 0 and the edit used template 1, as in training. The crossed column reverses them; the underlying worlds and expected decisions stay fixed.

| Update | Matched, /176 | Crossed, /176 | Joint, /88 | Archived joint, /88 |
|---:|---:|---:|---:|---:|
| 512 | 105 | 70 | 6 | 6 |
| 1024 | 97 | 50 | 5 | 5 |

This is a controlled effect of rendering on these saved weights. Its size across other seeds and its contribution to the training-time decline still require a counterbalanced intervention.

**Some development prompts were present in training.** I regenerated the broad repeated seed-7 schedule and matched the archived digest. Eight of 352 development views matched a training prompt byte-for-byte: four in C04 and four in C07. This arm had 976 distinct training prompts. The overlap is measured for this one arm and supplies an additional reason to evaluate new parent worlds and reject exact prompt collisions.

**The trained policy's terminal competence is unmeasured in the owner receipts.** `compute_b1_joint_endpoint` compares one parsed output against the initial gold operation/argument. It does not call the closed-loop trajectory evaluator to consume a tool result and check the subsequent answer. The training packer likewise supervises the example's initial typed target. The output parser accepts some malformed strings (for example, a bare payload as ANSWER). Separate exact grammar validity, first-action correctness, final supported answer and regret before evaluating information-seeking claims.

## Execution decision

1. Repair edited C07 expressions and regenerate semantic labels from an independent public solver. Adjudicate the five tool conflicts with replayable environment fixtures. For each applicable panel enforce a true first-action or terminal change, whichever was registered, and quantify both.
2. Keep the trained weights fixed. Generate a new **development audit** with at least 64 independent parents per family, four counterbalanced views per parent, fresh structural IDs and full trajectories for tool cases. Include the same family prior plus a public-format-only baseline. Persist the four predictions, parse status, observations and final supported answers. Compare available 512 and 1,024 weights at identical worlds. Use the recorded 256 milestone only as historical evidence wherever those weights are absent.
3. If failures concentrate on the crossed renderings, train the minimum counterbalanced bridge: same worlds, bytes, updates and model; randomize base/edit-to-renderer assignment within balanced blocks. Pair seeds and rotate devices across exposure conditions. Compare matched and crossed views separately. Only then choose a data recipe or start B2 objective comparisons.

**Scientific status:** B1 scheduler and training completed. Broad coverage improved the marginal development measure. Evidence-sensitive terminal reasoning, a preferred world-sampling policy and the cause of the late decline remain unresolved.

[Compact per-job metrics, factorial effects and audit measurements](OWNER_RUN_01_METRICS.json)
