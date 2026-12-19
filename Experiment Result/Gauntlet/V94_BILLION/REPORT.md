# Gauntlet v4 | V9.4 BILLION final weights

20 December 2026 · Exploratory CPU audit after the Kaggle campaign · [Native results](../../V9.4/BILLION.md) · [Metrics by test](../../V9.4/BILLION_METRICS.json)

Both final S50 models passed the separate H01 handshake on CPU. Each completed Stage 1 with **4 PASS / 8 FAIL / 2 NOT_APPLICABLE / 0 ADAPTER_ERROR**. Neither qualifies for promotion.

**coverage_summary** — 14/14 Stage 1 testers attempted per model, 12 scored, all seven capability panels covered. I01, I03, E01 and E02 passed. I02 and C01–C07 failed. A03 needs an ablation interface and A04 needs adaptive stopping telemetry. No other Stage 0 tests or Stage 2 campaign ran against these checkpoints.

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

**Warnings** — GPU_RUNTIME_UNMEASURED_ON_CPU_HOST. A live choice scorer ranks candidate strings by mean conditional log probability per byte. There is no trained mapping between this renderer and the native instruction language. These small screens measure usability through that interface. Low scores cannot separate unfamiliar encoding from weak reasoning. The native RAM score does not imply reliable revision in a different language.

I02 requires exact agreement of score dictionaries. An early adapter memoized scores across calls, making this check uninformative. We discarded that run and repeated both models with independent calls. Three of four dictionaries matched exactly on each. A separate replay found the same four winning choices in each mode, with largest absolute differences 0.00000477 and 0.00000191. The strict failure stands. Report numerical and decision agreement separately in future. Weight digests matched before and after inference.

Instrument checks included Gauntlet selfcheck and 28/28 calibration checks. Palantiri doctor, shield and scientific-shield also passed. These controls check the tools. They add no model capability credit.
