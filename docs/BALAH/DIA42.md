# DIA-01 to DIA-42 | Janus United transfer and recovery

**29 December 2026 · BALAH · RTX 4050 · frozen checkpoints**

[All 42 scores](DIA42_SCORES.md) | [Plan and revisions](DIA42_PLAN.md) | [Per-seed metrics](../../Experiment%20Result/BALAH/DIA42.json) | [Runner](../../tools/run_united42.py) | [Independent checks](../../tools/audit_united42.py)

## What changed

On two fresh blocks of permutation problems, choosing two informative examples after a detected change raised late-switch accuracy to **51.27%**, compared with **35.60%** for buying two arbitrary examples at the same cost. With only three examples the original model scored **2.48%**. For Boolean problems, adding the existing DIA-36 search helped much more than choosing questions with Janus. Keep the improved search and use committee disagreement as the default comparison.

These results apply to the experimental inference policies in [united42.py](../../experiments/united42.py) and [united42_programs.py](../../experiments/united42_programs.py). No training or production default changed. Six 20,061,979-parameter checkpoints came from the owner's 54-job MERIDIAN_RESUME.zip. Each seed (401, 409, 419) has a clean and a noise-trained partner. Inputs are shared within each block across checkpoints. Reusing a world six times gives six model measurements on that world, not six independent worlds.

## What ran

Three blocks covered 42 study IDs on all six checkpoints. The first block established baselines. Block 1 tested revised interfaces. Block 2 repeated the revised screen, added more interventions and included a separate permutation repeat. Two further blocks tested a guarded policy. Two program-search variants were compared on identical worlds.

| DIA | What the 20M model did | Boundary |
|---|---|---|
| 01–02 | Predicted unseen arithmetic skill values and active-world outputs from bit-encoded examples. | Fixed public tables. No Optimus growth, lifelong training or register-level replay. The lookup control is given a bank containing the correct rule. |
| 03–06 | Predicted binary outputs of finite machines on 249 unseen eight-symbol strings per history. | Seven examples. Accuracy can be misleading on rare positives. No full language equivalence test. |
| 07–18 | Chose three examples and predicted eight-bit words under stable, recurring, changing and unrelated mappings. | Native Janus interface. Fixed width. These adaptations do not reproduce every symbolic selector, variable-length study or curriculum test. DIA-13 and 14 share worlds for the feedback comparison. |
| 19 | Predicted full ten-node intervention masks from two public interventions with candidate roots. | Restricted to eight root features. No neural graph discovery claim. |
| 20–31 | Original lifetime functions with Janus United acquiring demonstrations. Four lifetimes per block and checkpoint. | A small sample of the original studies. Planning and temporal inference include programmed strategies. DIA-22 counts correct goal bits. DIA-30 and 31 score the second half of each sequence. DIA-31 uses 30% missing observations. |
| 32 | Predicted rare returns with 30% corrupted demonstration bits. | Frozen checkpoints, one panel. The original [DIA-32 study](MERIDIAN_DIA32.md) used a broader panel. |
| 33–42 | Predicted Boolean labels, then chose queries for a program search in a separate follow-up. | The seven-example screen and 35-label search have different budgets. Neither reproduces the entire historic symbolic series. DIA-42 is a new intermittent-source test. |

## Iterations and decisions

### Preserve useful history, then buy evidence when needed

The original acquisition rule chooses examples with high output uncertainty. A replacement that maximizes distinct input-column signatures across all three purchases lost on some stable and recurring panels. It missed the general replacement criterion.

Discarding inconsistent history helped when two fresh examples remained in block 1, but the noise-trained models lost 16, 18 and 17 exact words out of 1,024 on DIA-32. One plausible explanation is that noise can make the same rule look inconsistent. The next test isolated that ambiguity.

We now count set bits in each observed input and output. A permutation must preserve that count. If even one example violates it, the guarded policy skips extra purchases. Otherwise it checks whether all three pairs could share a permutation by comparing their column signatures. If they cannot, it retains the latest pair and selects two new inputs to minimize indistinguishable columns. Both extra-purchase arms predict exactly as many set bits as the input contains. This prior is supplied and is invalid for fan-out and general Boolean functions.

| Test | Original | Count constraint only | Fixed extra examples | Selected extra examples | Mean additional examples |
|---|---:|---:|---:|---:|---:|
| Stable, DIA-07 | 99.89% | 99.98% | 99.98% | 99.98% | 0 |
| Late switch, DIA-15 | 2.48% | 2.91% | 35.60% | **51.27%** | 1.68 |
| Independent history, DIA-17 | 0.98% | 2.62% | 2.90% | 2.75% | 1.86 |
| Earlier switch, DIA-18 | 7.71% | 10.33% | 36.76% | **51.40%** | 1.62 |
| Noisy demonstrations, DIA-32 | 3.06% | **6.41%** | 6.30% | 6.27% | 0.05 |

Each cell pools 12,288 word predictions across two blocks, 128 histories per block, eight queries and six checkpoints. The strategic arm beat the matched fixed arm in all 12 comparisons on each switch. On DIA-32 the guard reduced additional purchases from 954 to 80 across 1,536 model-histories. Count-only decoding gave the best average noise score. The independent panel still wasted queries. Avoid buying extra labels when the teacher changes independently on every demonstration.

### Keep the simple controls

In block 2, direct prediction scored 0–2.22% across the two training conditions on DIA-01, versus perfect lookup with the supplied rule bank. On DIA-19 the balanced candidate representation reached 49.17–51.25%, below a 66.88% vote. The system remains poor at transferring its eight-bit permutation prior into these domains.

DIA-22 lookahead improved on greedy planning in both training conditions. Adaptive filtering lagged cold starts on DIA-24. Long-run templates and offset clocks trailed their comparisons on DIA-28 and 29. Renewal helped after changes on DIA-30, with a much smaller gain when observations were missing on DIA-31. These are descriptive results from short cohorts.

### Distinguish candidate generation from neural selection

No seven-example arm answered all 249 withheld labels correctly on any Boolean world in the three full blocks. The follow-up gave every method 32 initial labels and three purchased labels. It kept a shortlist of eight programs, asked three questions from 64 possibilities and checked agreement on **all 256 inputs**. The evaluator independently reconstructed each saved postfix expression as a truth table and checked the 160 withheld predictions.

| Search on 480 worlds | Correct function shortlisted | Fixed questions | Janus questions | Committee disagreement |
|---|---:|---:|---:|---:|
| DIA-33 with parity and six-input extensions | 114 | 104 | 103 | 111 |
| Add DIA-36 Flex proposals | 313 | 261 | 244–245 | **298** |

Flex improved six-input coverage from 0/48 to 20/48. The committee recovered all 20. Janus recovered 12. Across all panels 167 targets remained absent and the committee missed another 15 despite coverage. The extra symbolic search costs computation. These are paired development results on previously inspected worlds. Prioritize candidate generation and use the committee as a control before training a neural question policy.

### DIA-42 | Check the verifier too

In 192 seven-example histories, 59 had a corrupted reply. A nearest-neighbor surprise check found 23 of those errors with reliable verification, versus four for a random check. This targeting heuristic was supplied. At 25% verifier noise it corrected 19 and falsely challenged 45 correct replies. Unseen accuracy fell from 66.53% without checks to 65.78% with that verifier. Reliable targeted checks reached 67.19%. No arm passed the exact recovery criterion. The separate DIA-41 Any and Triage policies remain untested on this setup.

## Integrity and reproduction

The initial Stage 0 run flagged the scalar edge bias on clean seed 419. Its identical addition to every logit cancels under softmax. The evaluation path preserves its value, freezes that scalar and verifies exact probe parity. Gradient comparisons include all parameters requiring gradients. No benchmark logic was changed. The saved weight digests matched on load and after evaluation. All six cold reloads reproduced the original block 1 permutation scores.

GAUNTLET counts below use pass, fail, inapplicable and adapter error order.

- Revised Stage 0 per checkpoint was **9 / 0 / 1 / 0**. The causal check passed.
- Stage 1 was **4 / 0 / 10 / 0**. I01, I02, E01 and E02 passed. The numeric adapter did not support the cognition battery.
- Stage 2 was **2 / 0 / 2 / 0** except block 2, which was **1 / 1 / 2 / 0**. G02 flagged two comparisons against the clean 401 reference. Clean 419 dropped 9.4 points on the share of histories with at least one correct fixed-purchase noisy answer (Holm p = 0.0042). Stage 2 checks this binary outcome or exact program outcomes, not all 42 effect estimates. G03 lacked common cognition scores. G04 had no sealed cases.
- Palantiri health checks, shields, subject self-check and both GAUNTLET calibrations passed. Sealed confirmation and campaign-bundle certification remain open. Palantiri and GAUNTLET would benefit from native support for grouped histories, question cost and candidate coverage.

From the BALAH checkout, complete the repository health gates, then use a CUDA Python environment and a fresh evidence directory outside Git. The runner includes later diagnostic arms when repeating earlier blocks. The retained first-run receipts preserve which arms were actually available at each iteration.

```powershell
foreach ($block in 0,1,2,4,5,6,7) {
    ../.venv-cuda/Scripts/python.exe -m tools.run_united42 ../../MERIDIAN_RESUME.zip ../fresh42 --block $block
    if ($LASTEXITCODE) { throw "Stopped at block $block" }
}
../.venv-cuda/Scripts/python.exe -m tools.audit_united42 ../fresh42 ../fresh42/report
```

The local raw evidence directory is `../United42-20261229-143114/eval`. Keep it with the owner ZIP. The repository contains summary metrics only.
