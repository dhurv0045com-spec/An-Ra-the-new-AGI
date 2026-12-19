# Gauntlet v4 | V9.4 BILLION final weights

20 December 2026 Â· Exploratory CPU audit after the Kaggle campaign Â· [Native results](../../V9.4/BILLION.md) Â· [Metrics by test](../../V9.4/BILLION_METRICS.json)

## Extended audit · all three stages

**Bypassing transformer block 3 (zero-based) erased all 93 correct MuonV3 traces in a 96-program sample.** AdamW retained 64 of its 92. Both lost every modular solution. The table shows exact 12-state programs from the first 96 fresh cases, 24 per family.

| Model and intervention | Modular | Bitwise | Memory | Routing | Total |
|---|---:|---:|---:|---:|---:|
| AdamW intact | 21 | 23 | 24 | 24 | 92 |
| AdamW bypass | 0 | 17 | 23 | 24 | 64 |
| AdamW norm control | 13 | 23 | 23 | 24 | 83 |
| MuonV3 intact | 21 | 24 | 24 | 24 | 93 |
| MuonV3 bypass | 0 | 0 | 0 | 0 | 0 |
| MuonV3 norm control | 18 | 23 | 24 | 24 | 89 |

Bypass returns the block input. The control keeps the output direction and rescales each token to the input norm. Scale alone cannot account for the losses. This is evidence of dependence on that block in these checkpoints. It does not localize a unique algorithm, explain the length collapse or establish an optimizer effect. Test all blocks with the same controls across seeds before redesigning the core.

Gauntlet A03 used the same interventions on eight information acquisition cases. AdamW passed with 3 intact, 2 bypassed and 3 control successes. MuonV3 failed with 2 in each condition even though every choice changed under bypass. This one-case AdamW effect is weak evidence. The native panel exposes a dependence the decision panel misses.

### Updated coverage_summary

| Scope | PASS | FAIL | NOT_APPLICABLE | ADAPTER_ERROR |
|---|---:|---:|---:|---:|
| AdamW Stage 0 | 7 | 1 | 2 | 0 |
| MuonV3 Stage 0 | 7 | 1 | 2 | 0 |
| AdamW Stage 1 including A03 | 5 | 8 | 1 | 0 |
| MuonV3 Stage 1 including A03 | 4 | 9 | 1 | 0 |
| Shared Stage 2 | 2 | 1 | 1 | 0 |
| Total | 25 | 20 | 7 | 0 |

All 28 tester IDs were invoked. The totals count two models and one shared campaign. They are not an accuracy score. The original Stage 1 receipts were reused with A03 replaced by live measurements.

**Stage 0** ran retrospectively. Sampled 4,096 generated training records and 384 original plus 384 edited evaluation rows. No sampled prompt or instruction-parent overlap. Edited labels and edit type came from the same solver, so D03 checks consistency only. D04 failed for both because each optimizer has one seed. The causal prefix probe showed zero leakage and all 79 trainable tensors received gradients. A 16-record batch versus two batches of eight gave maximum gradient differences of 4.47e−8 and 5.07e−7, respectively. No optimizer step occurred. L01 had no compatible four-variable loss callback, L02 had no weighted objective and A04 had no adaptive stopping interface.

**Stage 2** accepted equal recorded exposure at 122,071 updates of 128 records each, with zero replay microbatches. The comparison uses retained updates and cannot count unrecorded attempts before interruptions. Both solved 32/160 shared Gauntlet cases. Seven successes overlapped and each had 25 unique successes. G02 returned p = 1 and suppressed seed intervals. G03 flagged compositional reasoning, down from 5/24 to 1/24 with MuonV3 as candidate. This is a threshold flag, not a significance test. G04 had no sealed confirmation. Neither model qualifies for promotion.

Reproduce after the [original CPU audit](../../V9.4/BILLION.md) with `python -m tools.v94_final "$FULL" audit extend` and `python -m tools.v94_judge audit`. The latter writes stage2.json and GAUNTLET_GPU_SCORECARD.md and .json locally. The filenames follow Gauntlet conventions. All measurements here used CPU.

## Original Stage 1 evidence

Both final S50 models passed the separate H01 handshake on CPU. The initial audit completed Stage 1 per model with **4 PASS / 8 FAIL / 2 NOT_APPLICABLE / 0 ADAPTER_ERROR**. Neither qualifies for promotion.

**coverage_summary** â€” 14/14 Stage 1 testers attempted per model, 12 scored, all seven capability panels covered. I01, I03, E01 and E02 passed. I02 and C01â€“C07 failed. A03 needs an ablation interface and A04 needs adaptive stopping telemetry. The extension below supersedes this initial coverage.

| Measure | AdamW | HexCoreMuonV3 |
|---|---:|---:|
| Native exact traces | 370/384 | 358/384 |
| C01 composition | 5/24 | 1/24 |
| C02 relational reasoning | 4/16 | 3/16 |
| C03 memory revision | 4/16 | 8/16 |
| C04 information acquisition | 6/24 | 6/24 |
| C04 mean regret in cents | 86.859 | 118.979 |
| C05 all four views correct | 0/8 | 0/8 |
| C06 clean four-shot accuracy | 0% | 50% |
| C07 unseen renderer | 0/16 | 1/16 |

**Warnings** â€” GPU_RUNTIME_UNMEASURED_ON_CPU_HOST. A live choice scorer ranks candidate strings by mean conditional log probability per byte. There is no trained mapping between this renderer and the native instruction language. These small screens measure usability through that interface. Low scores cannot separate unfamiliar encoding from weak reasoning. The native RAM score does not imply reliable revision in a different language.

I02 requires exact agreement of score dictionaries. An early adapter memoized scores across calls, making this check uninformative. We discarded that run and repeated both models with independent calls. Three of four dictionaries matched exactly on each. A separate replay found the same four winning choices in each mode, with largest absolute differences 0.00000477 and 0.00000191. The strict failure stands. Report numerical and decision agreement separately in future. Weight digests matched before and after inference.

Instrument checks included Gauntlet selfcheck and 28/28 calibration checks. Palantiri doctor, shield and scientific-shield also passed. These controls check the tools. They add no model capability credit.
