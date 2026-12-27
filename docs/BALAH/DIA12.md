# DIA-12 | Which three examples should AnRq choose?

27 December 2026 · BALAH · [Registered design](DIA12_PLAN.md) · [All arm metrics](../../Experiment%20Result/BALAH/DIA12.json) · [Inspect a history offline](../../notebooks/BALAH_ACTIVE.ipynb)

**Decision — hold.** On two recurring rules, choosing examples for the distinctions they could reveal improved first guesses from 616 to 720 out of 1,024. The first block was too uncertain to pass the registered repeatability test. When a rare rule returned, the same policy scored 69/512 against random selection’s 71/512. Keep DIA-10 as the reference learner. Do not make the new selector its default.

**Coverage** This is a public symbolic CPU screen. No neural model, sealed evaluation or cognitive benchmark was run. Gauntlet measured six checks and marked eight unavailable. Stage 1, including C01–C07, was unrun. Its namesake GPU scorecard is an archive format.

| World and feedback | New selector | Random | Difference in percentage points, paired 95% interval |
|---|---:|---:|---:|
| Two recurring rules, six guesses | 316/512 | 280/512 | +7.03 [−2.54, +16.99] |
| Fresh repeat, six guesses | 404/512 | 336/512 | +13.28 [+3.13, +23.63] |
| One stable rule | 511/512 | 492/512 | +3.71 [+0.98, +7.03] |
| Rare rule returns | 69/512 | 71/512 | −0.39 [−4.88, +4.30] |
| New random rule for every word | 17/512 | 16/512 | +0.20 [−0.98, +1.56] |
| Two recurring rules, full answers | 495/512 | 405/512 | +17.58 [+12.30, +23.05] |
| Fresh repeat, full answers | 502/512 | 436/512 | +12.89 [+7.81, +17.97] |

## What changed

AnRq starts with four examples of how a teacher rearranges eight letters. It must choose three of twelve new inputs. On each, it receives the empty-string response, then pays for six guesses even after a hit. A positive identifies a new input–output pair. Six misses leave its position memory unchanged. Every policy gets 21 binary replies and submits 144 guess symbols. The alternative teacher gives complete eight-bit answers for a total of 24 bits. It uses the same worlds and allows the policy to make different later choices.

[The selector](../../experiments/dia03/active.py) asks two questions. Within each plausible group of observations, how many outputs could this example distinguish? What fraction can the learner actually reach in six guesses? It multiplies the log of the first quantity by the second, then averages using DIA-10’s group weights. A word for which two groups each predict a different answer with certainty has high pooled uncertainty but zero within-group score. That distinction is useful for refining one rule and potentially harmful when the learner must identify which rule just returned.

The researcher specified the permutation family, the 32-partition beam, the scoring formula and the memory update. The learner infers possible groupings and position correspondences. It gets no rule identity or future test inputs. Repeated and complemented inputs are excluded within each history. The judge scores eight fixed new words after each purchase, with no answer feedback.

## What the extra effort bought

Two recurring blocks, 128 independent histories. The columns after the initial score show correct first guesses out of 1,024. A hit means a purchased example returned a positive among the six guesses. The final column measures a separate task with additional teacher replies.

| Policy | Initial | After 1 | After 2 | After 3 | Hit / 384 | Correct in top six / 1,024 | Exact procedures / 128 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Within-group choice | 175 | 278 | 483 | **720** | 313 | 972 | 128 |
| Random, same scoring work | 175 | 271 | 454 | 616 | 285 | 938 | 126 |
| Pooled entropy | 175 | 261 | 457 | 624 | 216 | 901 | 126 |
| Highest hit probability | 175 | 261 | 433 | 621 | **376** | 1,006 | 128 |
| Symbol counts only | 175 | 275 | 434 | 624 | 352 | **1,008** | 128 |
| No initial evidence | 35 | 42 | 54 | 77 | 83 | 355 | 76 |
| Frozen prior | 175 | 175 | 175 | 175 | 242 | 624 | 117 |
| Pool all evidence | 144 | 174 | 212 | 256 | 173 | 549 | 91 |
| Literal recall and fallback | 35 | 35 | 35 | 35 | 66 | 201 | 52 |

- **The gain emerged late.** The gap against random grew from 7 to 29 to 104 predictions. The policies first chose different words on purchase one in 115/128 histories. On the final score the new policy won 58 histories, tied 36 and lost 34.
- **Buying more positives was insufficient.** The hit policy bought 63 more positives but made 99 fewer correct first guesses. Symbol counts gave better top-six coverage than the new policy. If the downstream consumer can try several answers, rank one alone is a poor optimization target.
- **Evidence for the new score is conditional.** The pooled gain against random was +10.16 points [2.93, 17.09]. Pooled differences against entropy, hit probability and shape were +9.38, +9.67 and +9.38 points, respectively. All three intervals excluded zero. The registered rule also required both individual random comparisons to gain at least five points with positive lower bounds. The first missed. In the full-answer setting ordinary entropy scored 1,005/1,024 versus 997/1,024 for the new policy.
- **An inactive skill became harder to access.** With the new selector the earlier competing rule went from 178 to 65 correct first guesses, versus 178 to 71 for random selection. Neither individual relative loss exceeded the five-point alert threshold. The original four pairs remained intact. This shows a shift in ranking, not proof of erased knowledge.
- **The downstream test nearly saturated.** On the first unseen input per history the learner used its forecast to learn a prefix or suffix recognition program. It restarted after 12 answers and the judge checked the saved machine on all reachable state pairs. The new policy saved 128/128 exactly versus 126/128 for random, a +1.56 point difference [0.00, 3.91]. It used 15,364 versus 15,372 additional labels. First-positive cost, charging misses 129, fell from 845 to 692. This does not establish a material reduction in total learning cost. Across all 3,904 jobs there were 3,112 exact saves, 792 abstentions and zero wrong saves.

## Where rare returns broke down

With three previous examples of A and one of B, the teacher switched to B. The new strategy found no positive in 25/64 histories. The hit strategy did so in just 10/64. The hit strategy’s 101/512 first guesses make it a useful rival for the next study, although it also put the inactive rule first less often.

**Exploratory intervention after opening the results.** Keep the three selected inputs fixed. Recompute final rankings with different evidence. The judge alone can reveal answers missed by all six guesses or identify which previous examples came from the active rule. This comparison isolates the effect of changing evidence at readout. It does not measure a deployable policy.

| Evidence used to rank the same eight queries | Recurring / 1,024 | Rare / 512 |
|---|---:|---:|
| Original paid evidence | 720 | 69 |
| Also supply missed answers | 873 | 288 |
| Only the matching prior rule, observed positives unchanged | 805 | 118 |
| Both interventions | 921 | 339 |
| Remove the entire prior, keep observed positives | 284 | 59 |
| Remove the entire prior, supply all three answers | 379 | 212 |

In rare returns, supplying missed answers added 42.77 points [34.77, 50.98]. Filtering the prior alone added 9.57 [4.10, 15.23]. In history 4340, all three purchases missed. The recorded policy scored 0/8. Supplying the missing answers gave 4/8, filtering alone gave 0/8, and both together gave 5/8. The [script](../../tools/dia12_diagnosis.py) checks the unmodified forecast against every recorded score before applying the interventions. [Diagnostic results](../../Experiment%20Result/BALAH/DIA12_diagnosis.json).

**Cause unresolved.** Missing positives and competition at readout both matter under controlled replay. The test cannot tell whether the best affordable correction is a better choice of inputs, better guesses for the chosen input, or learning from rejected guesses. Some ambiguity survives even when all three answers and the right prior group are supplied.

**Next decision.** Freeze the exact same offered inputs, guesses and paid replies on fresh recurring and rare histories. Compare positive-only updates with a belief update that excludes mappings contradicted by each negative reply. Add a sham with the same number of mismatched exclusions. First measure whether the same transcripts improve held-out predictions while preserving the inactive rule. Only then let the policy alter later questions. Track both top-one and total cost to an exact program at a less saturated budget.

## Audit and reproduction

- Registration `0f06aa237a4c9ee8d3add9761ba89421b8bd5a23`. Study source `218ae51fd04ab5a45ee803c2c72d7ec520b6fe2b`. Protocol SHA-256 `475bbc3f1fa97066431730859412942a11daf83d39c8a7f12c546e3c87a214fd`.
- Palantiri compiled seven blocks. Five had nine arms, two had eight because a disclosed answer makes hit likelihood constant. There were 448 paired history records from 320 distinct worlds. The two full-answer blocks reuse worlds. All 3,904 jobs replayed, including every question, reply, ranking, state hash and saved procedure. Intervals use 10,000 paired history bootstrap draws. They are exploratory and unadjusted for multiple comparisons.
- Python 3.11.15, CPU only, 449.812 seconds elapsed and 445.453 CPU seconds through scoring before ZIP creation. The first two blocks spent about 3.53 CPU seconds on within-group acquisition and 3.33 seconds on random with all scores computed. These are aggregate process times with coarse timer resolution. Identical teacher budgets do not guarantee identical compute. No lifetime FLOP or GPU performance claim.
- Gauntlet Stage 0 gave 4 PASS, 0 FAIL, 6 NOT_APPLICABLE and 0 ADAPTER_ERROR. D01–D04 checked labels, splits, counterfactuals and label diversity. H01, L01–L03 and A01–A02 lacked an applicable neural interface. Warning `GAUNTLET_MAJORITY_NOT_APPLICABLE`. D04 did not establish independent replicas. The study counts distinct generating histories. The initial ranking matched DIA-10 in 3,840/3,840 cases.
- Stage 2 gave 2 PASS, 0 FAIL, 2 NOT_APPLICABLE and 0 ADAPTER_ERROR. G01 compared 384 completed purchases per policy. G02 used only the first fixed test per recurring history, 88/128 versus 69/128 with 32 gains and 13 losses, exact McNemar p = 0.006609. This secondary check cannot replace the primary decision. G03 lacked Stage 1 data. G04 lacked sealed cases. No confirmation jobs were registered. [Platform feedback](../../research/BALAH/PALANTIRI_FEEDBACK.md).
- All three ZIPs were verified against the pinned commit, manifests and sidecars. The FULL ZIP was independently reopened in a fresh process, with all jobs rescored and Stage 2 recomputed. This is a reproducibility check on the same histories. The SUMMARY contains `stage2.json`, `GAUNTLET_GPU_SCORECARD.md` and `GAUNTLET_GPU_SCORECARD.json`. The FULL ZIP SHA-256 is `ec0bb444cef8a35648a6dc0ca664aa8377a7f803d316d46174203a15d229dca3`.
- 101 selected tests passed across the DIA-03–12 line, Janus, Echo, Palantiri Level 9 and manual parity. Tests include a deliberately interrupted study, source mismatch, corrupted labels and a truncated ZIP. Three separate Jupyter kernels reproduced every archived choice, reply, rank and procedure for recurring 4001, rare 4340 and repeat_demo 4101. Only CPU timing was excluded from the comparisons.

Run at the reporting commit on BALAH with the repository environment. Use a fresh directory outside Git for a new run, or repeat the same command on a partial directory. A verified run refuses replacement. A new run stamps the checked-out source and new timing data. To reproduce the exact source identity, run the teaching command at the study commit and the verification tools at the reporting commit.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:CUDA_VISIBLE_DEVICES = ''
$folder = Join-Path $HOME 'Downloads/BALAH-DIA12-repeat'
python -m experiments.dia03.active_campaign $folder
python -m tools.verify_dia12 "$folder/exports"
```

For the original study exports, run `python -m tools.dia12_diagnosis PATH_TO_EXPORTS diagnosis.json`. That script intentionally accepts only the original study source. The [viewer](../../notebooks/BALAH_ACTIVE.ipynb) runs without the repository. Try panel `rare`, seed `4340`, then switch the displayed strategy from `within` to `hit`.
