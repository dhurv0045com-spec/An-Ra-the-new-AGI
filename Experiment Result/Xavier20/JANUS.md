# Xavier 20 | Testing whether Janus is seeing a real rule

**Development result.** On DIA-78's 64-input noise worlds the original test accepted 63/72 spurious patterns. Independent confirmation followed by one optional new evidence request accepted 2/72. The stronger filter also rejected 16 of 72 structured worlds. This costs additional evidence and does not solve unknown distributions in general.

## Why test again?

Janus chooses 16 informative inputs, fits its Bayesian model and evaluates evidence on the same labeled examples. Feature selection on noise can inflate apparent support. Matching random labels on an untouched block is much harder.

The [DIA-78 plan](../../docs/BALAH/DIA78_PLAN.md) requires a lower paired confidence bound of at least −1.5 points for self-distillation. The [metrics](../BALAH/DIA78.json) give −2.908, so the [report](../../docs/BALAH/DIA78.md) has been corrected on Hexcore. The HOLD decision remains valid. The baseline here uses G0 at width 32 and G1 at width 64, matching the original passive and fair-noise arms. It does not switch to the best active model.

## Paired reanalysis

Using the existing local Janus checkpoints, rebuild all 144 structured worlds and their paired noise controls. Keep each world’s test queries out of confirmation. Hold the original comparison constant at the published null-weight threshold of 0.50. For the first test, fit on 64 of the 96 observations, freeze the prediction and require at least 22 of 32 untouched responses to agree. If this fails, the exploratory second policy refits on 96 and asks once for 64 new, disjoint observations. Require 40 of 64 to agree. Both policies use the original 96-observation predictor for final answers after accepting, otherwise assign probability 0.5. No new replies enter that predictor. The structured oracle only simulates environment replies, with independent 15% label noise.

| Width and type | Original accepted | First test | With second chance | Original Brier | First test Brier | With second chance |
|---|---:|---:|---:|---:|---:|---:|
| 32 real | 60/72 | 25/72 | 58/72 | .1420 | .2056 | .1430 |
| 32 noise | 35/72 | 0/72 | 2/72 | .2813 | .2500 | .2502 |
| 64 real | 69/72 | 25/72 | 56/72 | .1578 | .1960 | .1564 |
| 64 noise | 63/72 | 0/72 | 2/72 | .2906 | .2500 | .2510 |

Brier is mean squared probability error, lower is better. Original Brier uses the original unmodified predictions. Acceptance is a decision to act, never an assertion that every response was correct. At width 64, coverage on real worlds is 77.78% with a 95% Wilson interval of 66.91–85.83%. Noise acceptance is 2.78% with a 0.77–9.57% interval at either width. In the balanced mixture each width averaged 148.89 labels per world versus 96 originally. Pure abstention on fair noise attains .25 Brier. Crediting the improvement to learning better rules would be misleading.

Under independent fair binary labels and frozen predictions, the exact upper tails are 2.505% and 2.997%. The union bound for any false acceptance is 5.502%. This argument requires fresh independent labels, forbids adapting the threshold to the validation replies, and does not extend to correlated or adversarial sources. The second test was added after observing the first test's coverage loss. The local data are exploratory. Confirm on the notebook's separate seeds and compare an equal-budget always-160-label model before promotion.

## Reproduce

Run [recheck.py](../../research/green/xavier_campaigns/Xavier20/recheck.py) with the local Nova78-20261231 directory and an output JSON path. It reads the archived DIA-78 A and B rows and both saved scouts, uses CPU inference for confirmation, and records the checkpoint hashes. [Per-world receipts](JANUS_CONFIRMATION.json) preserve the observed results. Raw training directories and weights remain outside Git. The Kaggle notebook trains its own scout offline and needs neither file. Its balanced 16-input training corpus differs from the earlier G1 recipe, so compare within that run.
