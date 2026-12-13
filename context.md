# ELENDRIL | Start here

Updated 13 December 2026 · Branch `Elendril` · Latest owner evidence **V9.1**

## Decision to carry forward

The owner asks whether a single neural learner can accumulate useful operations, ground decisions in evidence, retain skills and improve transfer per resource spent. The current experiment tests one prerequisite, deciding when information is worth buying. The registered V9.1 study is complete. **No promotion.** The failure of the gate is a research result. Do not restart the campaign by default.

Read the [owner report](Experiment%20Result/V9.1/REPORT.md), [metrics](Experiment%20Result/V9.1/metrics.json), [registered protocol](research/v91/PROGRAM.md) and [V9 predecessor](Experiment%20Result/V9/COMBINED_RESULTS.md) in that order. The earlier [kernel](docs/COGNITIVE_KERNEL.md), [historical handoff](docs/HANDOFF.md) and [evidence notes](docs/EVIDENCE_AND_PROVENANCE.md) preserve the design lineage. Use version-specific owner reports for subsequent decisions.

| What we know | Consequence |
|---|---|
| Value beat matched Numeric 57.79% to 50.99% joint on five frozen seeds. Crossed 95% interval for the gain was +2.24 to +11.07 points. | Retain the utility objective for controlled follow-up. Only 2/5 seeds cleared both registered targets. |
| ABSTAIN recall fell from 90.89% to 60.78%. Expected loss rose from 3.658¢ to 4.543¢. | About 78% of excess regret is attributable arithmetically to the chosen fallback when skipping. The internal cause remains unresolved. |
| Byte_value reached 57.81% joint and 3.468¢ regret. Muting the fitted numeric branch impaired Value. | Reliance within a fitted model and benefit over a retrained alternative are distinct. |
| Raw led core validation at 66.25% and 1.96¢. The paired margin beat both training controls. Neither had frozen evaluation. | Include raw in the next preregistration. Keep exploratory rankings separate. |
| Longer Rep1 validation favored Value by 10.73 points after 8,192 updates. Both purchase-crossing families still fell below 50% for Value. | The long horizon needs fresh confirmation. No evidence yet for persistent skills, novel symbol learning or self-improvement. |

## Execution and evidence map

- [Repository instructions](AGENTS.md), [orchestration](orchestrator_agent.md), [execution](execution_agent.md), [Palantiri](agent.md) and [Gauntlet](gauntlet/AGENT.md) define the working interfaces. Use isolated CPU checks locally. The owner launches substantial training and authorizes new private evaluation or promotion.
- [Registry](experiments/v91/plan.py) fixes arms and seeds. [Data](experiments/v91/data.py) builds paired worlds. [Model](experiments/v91/model.py) implements the heads and losses. [Training](experiments/v91/train.py) pairs decision and language exposure. [Evaluation](experiments/v91/evaluation.py) and [analysis](experiments/v91/analysis.py) define metrics and gates.
- [Campaign](experiments/v91/campaign.py), [worker](experiments/v91/worker.py) and [delivery](experiments/v91/delivery.py) cover scheduling, custody and recovery. [Kaggle instructions](research/v91/LAUNCH.md) refer to the original notebook pin `048e551d718e991de0567a2ac63cc8bfba9f9e36`. Preserve this pin and historical scores.
- The FULL archive has 92 completed fits, 80 required plus 12 optional, and 25 frozen evaluations. Of 18 optional fits left, two have resumable slots for seed 2251. Their state files match the index. No local checkpoint restore was attempted. Keep the owner ZIP outside Git. Completed weights alone cannot resume the optimizer. Never pool incomplete blocks or reuse frozen results to choose new winners.
- Two access log records carry the same confirmation digest. Treat them as a single evidence set. V9.1 source predates [Gauntlet scorer 2.1](Experiment%20Result/Gauntlet/V2_1_PUBLIC/REPORT.md). Its public selfcheck measures instrumentation. It supplies no trained-model score.
- To reproduce, use Python 3.11 with repository dependencies. Run `python -m tools.v91_owner_review /path/to/ELENDRIL_V91_FULL.zip /tmp/review.json` and compare parsed JSON with the published metrics. The tool requires the exact supplied archive. It reconstructs scores from recorded outputs without loading the weights. The report lists all hashes. Do not upload owner archives or raw predictions.

## Next decision

Before training, isolate the fallback under dominated fees, then vary outside reward and rescale stakes at fixed normalized margins. Record pre-fee scores and expected loss by error type. Compare a split fallback and purchase head against the shared head, retaining Raw, Byte_value, Numeric and Value under matched streams. Use new worlds, new seeds and an independent confirmation set. Keep the original gates visible. The [report’s final section](Experiment%20Result/V9.1/REPORT.md#7-next-decisive-study) describes the falsifier. This is proposed work. No new campaign has been authorized or launched.

For subsequent releases update this file, the README entry and the dated [progress register](progress.md). Preserve negative results and the original protocol.
