# Xavier 22 | Matched local pilot

[Notebook](../../notebooks/XAVIER22_MATCHED_20M_50M_OFFLINE.ipynb) · [Protocol and recovery](../../research/green/xavier_campaigns/Xavier22/README.md) · [Measurements](PILOT.json) · [Checks](CHECKS.json)

**Use the repaired 20M model as the provisional development reference.** It scored 89.08% on the 5,120-answer panel, close to the repaired 50M result of 88.91%. The larger model has no demonstrated overall advantage here. The result depends on task-specific evidence processing and extra decoder training. Neither scale qualifies as a general-purpose agent.

## What improved

On the RTX 4050, both sizes trained from scratch for 1,600 optimizer updates at batch 48, seed 2003. The data and label hashes matched the corresponding X21 training streams at all five milestones. The new models have 20,381,684 and 50,426,740 parameters. The two new modules for optional tool consolidation and no-evidence fallback have separate costs. The main intervention combines multiple changes. This experiment does not identify a single cause.

| Matched panel | 20M | 50M |
|---|---:|---:|
| X21 routed reference | 65.45% | 65.57% |
| X22 final before decoder repair | 86.43% | 86.29% |
| X22 after decoder repair | 89.08% | 88.91% |
| X22 transformer answer with internal evidence, before repair | 86.25% | 86.00% |
| X22 plain, evidence removed | 39.26% | 36.33% |
| X22 plain plus approved frozen readouts | 42.75% | 43.67% |
| X21 backbone, closest earlier ablation | 42.93% | 43.16% |
| X22 repaired on a second set of 5,120 answers | 90.78% | 90.68% |

The main panel is shared with X21. Each of ten procedural domains contributes 512 answers. Tools use canonical first-action accuracy in the balanced mean. The separate three-action goal test checks actual completion. On the shared panel, the paired before-repair gains were 20.98 and 20.72 percentage points. Stratified paired case bootstrap intervals were 20.12 to 21.84 and 19.82 to 21.60 points. These intervals condition on one training seed. The second panel was withheld from selection. It remains an open simulation.

## Which changes mattered

- The evidence projection helped by exposing conditional character frequencies, signed coordinate matches, binary relations and states computed by the existing structured modules. Correct strings rose from 134 to 502 at 20M and from 181 to 501 at 50M. Shift rose from 158 and 117 to 512 at both sizes. Logic rose from 96 and 99 to 427 and 438. The model receives strong assumptions about how the synthetic worlds work.
- Four-command execution with internal evidence succeeded on 512/512 at each size. Without the extra evidence only 41 and 47 succeeded. The transformer can consume usable intermediate results. It has not independently learned general program execution. The plain fallback helps, with remaining regressions at individual tasks.
- On three-action goals, the initial X22 model regressed from X21's 358 and 382 successes to 297 and 289. An isolated repair reused 120 tool batches per model, generating 92,160 supervised subgoals from those demonstrations. Each decoder received 1,200 extra updates at batch 256. Validation accepted both. On the original three-action panel, repaired models reached 493 and 496 goals. On a separate repair test they rose from 292 and 276 to 498/512 each. Both patches reloaded correctly. The other nine domains were identical on both 5,120-answer panels.
- Active evidence collection improved native transfer at 15% noise from 8.46% to 24.87% for 20M and from 5.21% to 21.09% for 50M. At 30% noise the new models answered only 9.64% and 6.90% of transfer words correctly. Three questions are allowed and results cover 768 words per policy and noise level.
- A separate DIA-86-inspired neural policy solved 122/128 new corridor cases, tying the explicit planner. With frozen observations it solved 103. A feedforward control solved one. The recurrent model also passed state relabeling and hidden-reward checks. It runs 28 learned message passes over observed transitions, with a planner as the training teacher. The feedforward and recurrent training objectives and reward sampling differ. These are separate research results.

## What still fails

**Scaling and retention.** At 720, 1,440 and 1,600 updates, the standard 32-case-per-domain panel yielded 85.94%, 86.25% and 87.81% at 20M versus 85.00%, 86.25% and 84.69% at 50M. Three earlier correct cases were lost at 20M and two at 50M. The validation rule kept the final checkpoint at both sizes. It did not catch the larger model's late standard-panel decline. The fresh pre-repair 50M-minus-20M interval spanned −0.55 to +0.25 points. No scaling win is supported.

**Confidence under distribution shift.** The calibrated 20M policy accepted 3,664/5,120 fresh cases and missed 48. Under stress it missed 735 of 3,661 accepted cases. The 50M policy missed 42 of 3,422 accepted fresh cases and 752 of 3,429 accepted stress cases. Both rejected every native and logic case on this guard. Abstention does not solve those tasks. Evaluate unfamiliar distributions before using confidence to trigger actions.

**Scope.** No natural conversation, unrestricted tool discovery or desktop autonomy was demonstrated. Both very short smoke models failed all 12 temporary CSV tasks. The full Kaggle study is pending. Do not compare this one-seed local pilot with a full multi-seed run as evidence of superiority.

## Engineering checks

All 12 protocol tests passed. A deliberate interruption at update 24 reproduced the uninterrupted state at 38 after excluding time. Both main models and accepted tool variants passed cold replay. Stage 0 per main job recorded 9 PASS, 0 FAIL, 1 NOT_APPLICABLE, 0 ADAPTER_ERROR. Stage 1 per tested checkpoint recorded 4 PASS, 0 FAIL, 10 NOT_APPLICABLE, 0 ADAPTER_ERROR. Paired Stage 2 recorded 2 PASS, 0 FAIL, 2 NOT_APPLICABLE, 0 ADAPTER_ERROR. Numeric coverage only. GAUNTLET_NO_COGNITIVE_BENCHMARKS_MEASURED and GAUNTLET_MAJORITY_NOT_APPLICABLE apply. The pilot trainer was pinned before the additional evaluation and export scripts were added. The full notebook carries the same model, trainer and selection code. No sealed or scientifically complete campaign is claimed.
