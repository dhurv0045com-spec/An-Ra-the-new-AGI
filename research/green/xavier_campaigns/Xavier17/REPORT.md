# Xavier 17 | BALAH transfer and retention pilot

**Use REFERENCE_1701.pt as the baseline for future work.** It achieved the strongest joint logic and single-example text score in this pilot, before any dedicated text training. The isolated model is the best final retention candidate. Its text-specific component preserved all previously solved logic cases, but one previously correct text case regressed. This is a research checkpoint for structured reasoning, not a conversational model or autonomous computer agent.

## What ran

One local NVIDIA GeForce RTX 4050 Laptop GPU, PyTorch 2.11.0+cu128, seed 1701. Three arms trained from scratch for 1,536 updates each with batches of 64. All reached the same weight digest at 768 updates. The full notebook scales this to three seeds and 16,384 updates per strategy, 147,456 updates in total. Full Kaggle results are pending.

The 20,161,915-parameter architecture uses the BALAH Janus United model with a shared residual component. It trains a single encoder on changing bit permutations and on ranking programs from evidence. A text-only residual copy raises the isolated model to 20,261,851 parameters. It routes using a supplied domain indicator. It does not infer the task boundary.

## Matched outcomes

| Strategy | Logic /320 | Previously solved logic lost | Text /128 | Four-example text /128 | Clean native | 15% noise | 30% noise |
|---|---:|---:|---:|---:|---:|---:|---:|
| Common reference | 239 | — | 119 | 128 | 53.17% | 21.39% | 9.81% |
| Text only | 225 | 23 | 116 | 127 | 54.25% | 20.77% | 9.75% |
| Mixed practice | 238 | 7 | 116 | 127 | 53.08% | 21.48% | 10.40% |
| Isolated text adapter | 239 | 0 | 118 | 128 | 53.17% | 21.39% | 9.81% |

The common reference was recovered from the frozen base of the isolated model. Its weight digest and all evaluated outputs matched the halfway record exactly. Native results give equal weight to six panels, including the independent control. Logic and text count complete behavioral matches on all 256 benchmark inputs. Four-example text uses the same targets as single-example text and is a difficulty control.

**Text training gave negative transfer.** Against the reference, the isolated model lost text/0/413. Both other strategies lost three text cases. The separate adapter protects earlier tasks by construction. It does not prove lifelong learning. Mixed practice includes half as many text updates as text-only training, so the comparison tests whole training strategies.

## Where the gains and failures came from

| Reference test | Available in top 32 | Available in top 8 | Evidence alone | Neural | Random questions | Fixed teacher prior | Syntax masked |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logic | 311 | 300 | 228 | 239 | 207 | 232 | 233 |
| Text | 122 | 122 | 116 | 119 | 99 | 119 | 119 |

On logic, 9 targets were absent after search, another 11 fell out after questions and 61 survived but lost in ranking. The neural system won 18 cases and lost 7 relative to evidence alone. Limiting neural adjustments to one point scored 240. Active questions delivered a larger observed gain than reranking alone. The teacher history helped logic by seven cases, with no net gain on text. These are paired observations on one seed.

| Family | Committee /64 | Reference /64 | Text only /64 | Mixed /64 | Isolated /64 |
|---|---:|---:|---:|---:|---:|
| Chain | 42 | 43 | 43 | 41 | 43 |
| Branch | 45 | 47 | 41 | 48 | 47 |
| Repeated inputs | 44 | 47 | 40 | 47 | 47 |
| Switch | 54 | 54 | 55 | 54 | 54 |
| Deeper reuse | 43 | 48 | 46 | 48 | 48 |
| Familiar primitives | 59 | 60 | 60 | 60 | 60 |
| Withheld primitives | 57 | 59 | 56 | 56 | 58 |

**The strongest remaining weakness is change under noise.** With 15% label corruption, the reference obtained 66.60% exact predictions on stable histories, 7.42% on switches, 12.30% on rare changes, 14.84% on the third rule, 25.68% on alternating rules and 1.46% on the independent control. A single average hides the difference between tracking a stable rule and adapting after change.

## Verification

All three pilot runs replayed an optimizer update exactly and passed reload checks. The Gauntlet self-check, 28 v4 calibrations and 36 IVIL calibrations passed. Each model passed the causal probe and nine applicable stage 0 checks. Four stage 1 checks passed before and after training. Two stage 2 checks passed. G03 and G04 were inapplicable. No applicable checks failed. These are technical checks on the supplied adapters and comparison data. There is no sealed certification or evidence of AGI.

The one-seed pilot and smoke tests ran locally. A separate cross-directory resume test loaded all three smoke checkpoints and completed. The compact results archive includes the machine-readable receipts. Keep the individual checkpoints for continued training.


## Research sources and limits

The published BALAH snapshot checked for this study was 7a9c41d6a3ca57a1d8af393c11f0e1db1561464d through DIA-34. The separate BALAH-Astra checkout had local HEAD 19087b2f53fd027408f340c3f7d921b69a0e1f1a plus additional working files through DIA-55. The packaged source and PLAN.json specify the actual code used. Later working findings should be cited as local. The Xavier Desk string transforms are portable implementations. This benchmark never invokes a newly generated executable.

The local DIA-55 study reported 0/48 on repeated inputs where the correct proposal was absent. Xavier's narrow library also excludes this family by design. In this pilot, adding the repeated and deep programs raised top-32 logic coverage from 190 to 311 out of 320. That gain belongs to search. The neural scorer only sees eight survivors after three questions. It can improve selection within those eight. It cannot recover missing answers.

The test uses two target-disjoint cohorts. Each cohort has 32 targets from each family. Training uses 2,925 logic and 152 text programs. The held-out generator has access to primitive definitions and enumerated candidate behavior, including the two withheld string operations. Neither the program identities nor the private correctness labels are inputs to the scorer. Training does use supervised labels. The evidence policy and decaying teacher memory are programmed. Corruption flags become available for estimating trust after each simulated episode. Learning to obtain that audit in the real world remains open.

The scalar checker replicated all 1,433,600 logic and 112,640 text table entries. The text checker shares the primitive implementations and checks their composition and encoding. Replacing every unasked answer and inverting target labels left all purchased questions and feature tensors unchanged. This check does not exclude every shortcut.

## What to try next

1. Decide whether source trust really helps. Hold the question policy fixed, withhold corruption audits, and infer the source from delayed verified outcomes. Keep the independent-history panel separate.
2. Attack the remaining ranking errors with counterexamples that distinguish the last two plausible programs. Track proposal coverage, exact accuracy and cost separately.
3. Validate a retention rule on fresh targets before letting any new training replace an earlier model. Include per-case regressions. A flat total can hide individual losses.
4. Test unseen transformations without providing their implementations. Use a separate set of real files with independently verified outputs before making claims about tool use.

The full notebook uses three seeds on the same evaluation protocol. They measure training variability. They do not triple the number of independent targets. A new sealed cohort and independent comparison with older Xavier versions would be needed for a model promotion claim.
