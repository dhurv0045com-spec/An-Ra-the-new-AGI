# HEXCORE MAGNETO I–III

[Import the Kaggle notebook](../../notebooks/HEXCORE_MAGNETO.ipynb) · [Registered development plan](plan.json) · [CPU pilot by seed](pilot.json) · [Engineering receipt](magneto_smoke.json)

This release schedules 228 Magneto jobs first, then retains the [204 GREEN jobs](green204.json). The three seeds are 7, 19 and 41. Across both sets there are 144 configurations, 432 jobs, 420 fits at 1,024 requested updates each, 12 fixed evaluations and 121 candidate-to-control contrasts. The 430,080 requested updates exclude admission, smoke and auxiliary work. The interventions target finite predictions from Magneto. A successful run cannot establish all 23 mathematical results or demonstrate general intelligence.

## Four-hour Kaggle failure and recovery

The log for a243d57 reached 431/432 and printed the last result at 13,965.6 seconds. Analysis failed at 14,024.3 seconds in evidence.score. At 14,067.6 seconds the attempt to write a second copy of the run failed with ENOSPC. The supplied GREEN_SMOKE_FULL.zip reports SMOKE and training_complete=false. Full results cannot be reconstructed from those four-update fits.

The supplied Kaggle smoke archive was independently rescored with the corrected code. All 121 native contrasts matched. One I02 failure on X6 sham seed 41 (3/4 serial versus batched matches) and three G02 failures against the policy oracle remain recorded. These differ from the local CPU receipt below. The pasted console excerpt yielded only 65 unique rounded full-job scores.

For surviving original Kaggle jobs use [rescore_saved.py](rescore_saved.py) in the prepared Linux runtime with HEX_GREEN=1 and the same import paths as the notebook. Run `python -B research/green/rescore_saved.py /kaggle/working/jobs /kaggle/working/recovered` from the corrected repository. This checks the original source, protocol and job hashes and produces GREEN_RECOVERED_SUMMARY.zip without starting any training. Keep the original files. Do not pass a smoke ZIP to RESUME.

For a new run confirm checkout 60e1e67. Keep GREEN_SUMMARY.zip and GREEN_FULL.zip with sidecars. Check STORAGE.json. When external_weights is populated, keep the jobs/ folder alongside GREEN_FULL.zip for verification and resume. The ZIP retains cases, metrics, restart checkpoints and X7 warm states. Only final weights remain external in this mode. The worker stops accepting new fits below 3 GiB free. The reserve reduces exposure to disk exhaustion but cannot guarantee storage for every environment. The registered 432 jobs still test I�III. The newer reference suite checks 38 certificates separately.

The cold launch after the V9.5 branch sync also caught the missing spectral_guard_norm import before admission. This release restores the FP64 norm guard and the reset-safe scan from the previously qualified campaign. The [failure tests](../../tests/test_green_delivery.py) cover the G02 bridge and forced disk exhaustion. The Palantiri feedback index and command-line brief surfaced both records below.

### PALANTIRI_GAPS_AND_OVERRIDES

```text
PALANTIRI_FEEDBACK
experiment_id: magneto-neural-123
component: anra_v5.planthir.design.exact_mcnemar_test
gap_or_bug: G02 raises OverflowError at 1024 discordant pairs because float(1 << discordant) overflows. Reproduced on the synced Palantiri 4d6d8d2a code.
rule_overridden: Only the numerical implementation changed. Preserve two-sided exact McNemar, Holm, all cases and all decision thresholds.
local_workaround: Sum integer binomial terms by recurrence and divide twice the tail by the integer denominator once. Applied in anra-hexcore.
suggested_upstream_fix: Port the ratio to Palantiri. Test 1024 one-sided disagreements for 2**-1023 and 8192 balanced disagreements for 1.
```

```text
PALANTIRI_FEEDBACK
experiment_id: magneto-neural-123
component: anra_v5.planthir.archives.export_session_archives
gap_or_bug: GREEN requested a full copy before summary with no disk budget. ENOSPC masked the scoring error and suppressed summary delivery.
rule_overridden: GREEN publishes a verified summary before attempting FULL. Disable automatic summary truncation and label incomplete rescores.
local_workaround: Check free space, retry ENOSPC with a compact archive and include paths and job hashes for retained weights.
suggested_upstream_fix: Support summary-first delivery and a disk estimator. Inject ENOSPC on the first full write and verify summary, cases and weights.
```

```text
GAUNTLET_FEEDBACK
experiment_id: magneto-neural-123
component: gauntlet.v4.testers.G02
gap_or_bug: TESTER_RUNTIME_EXCEPTION advised reducing batch size for integer overflow in the imported Palantiri helper. The original exception lacked pair IDs.
rule_overridden: None. Scoring errors remain blocking.
local_workaround: Run large-discordance fixtures during admission. Preserve both job IDs in STAGE2_ERROR.json.
suggested_upstream_fix: Add a real G02 regression with 4096 discordant outcomes and report pair IDs and discordant count on failure.
```

## Earlier warm-parent correction on 2026-12-21

The original 432-job notebook stopped during smoke analysis at about 266 seconds. The first exception was `ValueError: Unmatched warm parent Mx7-Mx7_parent-41`. The later subprocess errors propagated that failure. Full training had not started. Successful ZIP integrity checks only confirmed that the files were readable.

The warm-parent repair first shipped in `a243d57` and remains in this release. Leave RESUME unset for this restart. Never attach the failed smoke archive as training state.

Previously each X7 variant independently trained its warm parent. The log establishes differing parameter bytes. It cannot identify the particular GPU operation responsible. Now each variant still performs the scheduled warm-up. The first worker to atomically publish a complete checkpoint for that seed supplies the common parent buffers, parameters and AdamW moments. Every variant reloads it before its first treatment update. The donor remains arm-specific. The three seed files are separate in smoke and full mode. The full archive includes them for recovery.

The audit rejects mismatched parent hashes and checks each job against its shared checkpoint file. Interrupted jobs that have crossed the warm boundary verify the file hash on restart. The concurrent [regression test](check_warm.py) deliberately starts four variants with different weights and moments, checks the next update and rejects a foreign seed. Run it under the prepared GREEN environment described in [the engineering guide](README.md).

## Run and recover

1. Import HEXCORE_MAGNETO.ipynb into a fresh Kaggle notebook. Enable Internet and GPU T4 ×2. One GPU also works with a smaller throughput budget. Leave MODE at FULL and RESUME at None. Run All. The current launcher pins 60e1e673fa09b3fa4e7608d65de3dcfdfc23193f. The plan records bee0c2ce as its design baseline. The notebook metadata records dependency revisions.
2. Check GREEN_ADMISSION.json. Six full-shape checks cover Mcore, Mscale, Mwide, Mx7, X6 and G7 before the reduced suite. If startup fails, keep GREEN_LAUNCH.json, GREEN_ADMISSION.json, CRASH_RECEIPT.json and the failing admission directory including stage0.json. The earlier Kaggle log omitted the tester receipt, so the original GPU failure remains unconfirmed.
3. The budget is 660 minutes including startup. Dispatch stops at minute 625, with a worker cutoff at 635 and 25 minutes reserved for scoring and export. A finished run exits early. T4 runtime is unmeasured. Download GREEN_FULL.zip, GREEN_SUMMARY.zip and both .sha256 files. Check STATUS.json for pending jobs and training_complete. A partial run provides evidence only for completed work.
4. For a partial run attach that trusted GREEN_FULL.zip intact in a fresh matching session and set RESUME to its mounted path. Keep the same notebook, device configuration and software. Recovery uses completed jobs and complete 128-update checkpoints. Old archives and smoke outputs are incompatible. A sudden VM loss before export can lose progress.
5. With the files together, run `python -B research/green/verify.py PATH/TO/GREEN_FULL.zip` in this branch. The checker verifies the ZIP pair, pins, plan, receipt inventory, job hashes, tester counts and selected targets. For a short engineering run choose SMOKE, which uses four updates per fit and separate GREEN_SMOKE files.

## What runs

Each row names the candidate first. The [design](design.py) gives exact control names and the [claim map](audit.py) links the registry to measurements. Each comparison reuses seeds. The audit checks case IDs, worlds and targets across arms within a block and seed.

| Block | Jobs | Intervention and controls | Interpretation limit |
|---|---:|---|---|
| Mtransfer | 18 | Active anchor choice versus trace, zero, random, sham and independently gated transfer. Test spectral ambiguity, Jordan structure and nuisance cycles. | Six synthetic operators. The gate is development-only. |
| Mstack | 18 | Typed byte event reader and differentiable stack/heap versus terminal, recurrent, disabled pop/delete and shuffled routes. Edit the final event and test 12, 32 and 64 after training at 4–8. | Fixed event grammar. |
| Mcore | 33 | One learner combines keyed overwrite and erase, learned operator products, paid observation and staged domain adaptation. Ablate addition, erase, key, conditioning, operator identity, purchase, growth, replay and snapping. | Structured inputs and domain IDs. Binding, terminal and gain supervision. The inverse shear is supplied. |
| Mscale and Mwide | 18 | Joint, fixed and no-whitening variants at approximately 21M and 49M parameters. Evaluate depth 2, 16 and 64. | Scaled Transformer operator dictionaries on synthetic data. |
| Mlift | 24 | Learn a 4-state representation in 12 dimensions from products. Compare ridge, transpose, no labels, no whitening, no snapping, clean training and source-only controls. | Readout alignment matters even when fitting without labels. |
| Mgrow | 24 | Growth with replay versus finetuning, replay, protection, growth alone, water filling, random and gated growth. Track drift and acquisition. | Eight identified tasks with preallocated masked width. |
| Malloc | 24 | Pareto allocation versus addition, doubling, fixed capacity, no shift, no replay, facts-first and uniform budgets. | 32 tasks across eight domains under simulated demand. |
| Mthink | 21 | Adaptive candidate verification versus direct, verifier, confidence, lower bound, bridge and revision rules. | Byte text with controlled shifts and costs. |
| Mpolicy | 24 | Pooled purchase decisions versus window, lower bound, plug-in, neural, myopic, blind and oracle rules. Measure utility and regret separately from decision accuracy. | Two-hop fees, stationary and drifting histories, calibration sizes 6, 16 and 64. Oracle is a bound. |
| My8 | 12 | Tombstone versus recency, disabled erase and shuffled inputs on multi-hop mutable graphs. | Uses the Y8B IndependentHeads step inside a smaller trained reader. |
| Mx7 | 12 | X7B CDCE versus parent, sham and dense after a shared 256-step warm-up. Verify parent hashes and test prompt edits. | Fresh parent and synthetic prompts. No converged owner checkpoint or full owner battery. |

The retained [GREEN methods](README.md) cover acquisition, E01–E06, reverse transfer, larger decisions, X6 and G7. Numerical certificates and historical replays remain separate in GREEN_REFERENCES.json. In the exported summary, read MAGNETO.md for results by seed, MAGNETO.json for the jobs required by each theorem and missing receipts, and MAGNETO_SLICES.json for errors by condition. Compare arms within a task. Avoid averaging unrelated primary scores or counting repeated views as independent replications.

## Compact CPU pilot

Twelve isolated Mcore fits completed 1,024 updates each. [Replay code](pilot.py) loaded every final weight file and checked 18,432 records including both inputs, binding predictions, purchases and recomputed targets. Values below are equal-weight means over three seeds. Both correct requires the original and edited answers to be correct. Changed only restricts that test to edits that change the target.

| Variant | Accuracy | Both correct | Changed only | Utility |
|---|---:|---:|---:|---:|
| Joint | 68.32% | 60.18% | 56.23% | 0.6374 |
| Additive | 55.14% | 46.98% | 32.90% | 0.5320 |
| Fixed | 68.40% | 60.03% | 54.71% | 0.6488 |
| No whitening | 68.42% | 60.70% | 56.74% | 0.6439 |

Joint beat additive by 13.41, 12.50 and 13.61 percentage points by seed. The mean gain was 13.17 points using unrounded values. With the joint weights, wrong keys reduced accuracy to 47.37%, scrambled operators to 32.38% and disabling purchase to 62.04%. These controls support a contribution from overwrite and the learned route in this task. Fixed capacity and skipping whitening matched or exceeded joint accuracy. Keep both controls at larger scales before spending more on growth or conditioning.

The largest weakness is domain dependence. Joint accuracy was 90.02%, 45.92%, 46.44% and 90.89% in domains 0 through 3. Inspect domain-specific operator mapping and replay first. Clean and noisy views share worlds and noise changes with condition, so this comparison cannot isolate shear. These isolated CPU jobs have no campaign Stage 2 or sealed confirmation. Eleven additional seed-7 full-length CPU checks exercised transfer, stack, lifting, growth, allocation, thinking, purchase and Y8 paths. They are engineering checks only.

## Release verification

The GitHub checkout and notebook code ran locally with the working path redirected and MODE changed to SMOKE. The [verified ZIP receipt](magneto_smoke.json) records 432 completed jobs, 121 contrasts, 114,120 case rows, 1,680 optimizer updates and 351 matched Stage 2 calls. Both archives and their sidecars passed verification. The independent checker now scopes the fixed myopic rule to E06 and E06-large because Mpolicy trains its own estimator. The historical 204-job archive also verified.

| Gauntlet | PASS | FAIL | NOT_APPLICABLE | ADAPTER_ERROR |
|---|---:|---:|---:|---:|
| Stage 0 | 567 | 0 | 3,633 | 0 |
| Stage 1 | 1,680 | 0 | 4,200 | 0 |
| Stage 2 | 643 | 5 | 756 | 0 |

G02 flagged pooled purchase versus the oracle on all three seeds and E01 true prefix versus bijective and terminal-only on seed 19. Retain all five flags. The oracle has privileged information. For the full run inspect regret versus attainable controls and repeat the E01 comparisons at full depth before interpreting the differences. The reduced suite measures execution and cannot determine full-training rankings.

**GAUNTLET_NO_COGNITIVE_BENCHMARKS_MEASURED** applies. The specialist numeric interfaces do not support C01–C07. No sealed confirmation ran. Interrupted CPU checks reproduced 21 selected runs. CUDA admission, interruption parity on GPU and completion within one Kaggle session remain unverified.
