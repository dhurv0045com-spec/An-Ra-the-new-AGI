# Native acquisition, factorial design and optimization

The main campaign trained one initialization and one presentation order in these comparisons (7 and 1007). Accuracy counts an answer separately for each renderer. The conjunction requires both renderings of the same world and case to be right. With 16 valid state symbols, uniform single-answer guessing gives 6.25%. The two views share a target and often a prediction, so squaring 6.25% would give a misleading reference for the conjunction.

## Blind automata and adaptation

Each fit received 1,024 acquisition updates and 500 adaptation updates. The acquisition reference was ≥90% retrieval and ≥85% composition at long depths. The adaptation target required old skills to survive while each new skill reached ≥90%. The 85% parent-competence gate matters here. An unchanged score near the guessing level provides little information about retention.

| Arm | Old before → after (%) | L2 / L16 / L32 composition accuracy (%) after | L32 both (%) | L32 retrieval (%) | New A / B, L32 (%) | L32 most frequent prediction (%) |
|---|---:|---:|---:|---:|---:|---:|
| full | 6.16 → 6.09 | 5.71 / 4.69 / 6.79 | 5.57 | 5.18 | 7.13 / 6.05 | 91.11 |
| gru | 6.15 → 6.40 | 6.35 / 6.40 / 7.23 | 6.64 | 4.44 | 6.01 / 6.54 | 40.77 |
| qios | 6.54 → 5.81 | 6.45 / 6.15 / 6.35 | 6.35 | 4.10 | 5.27 / 6.84 | 100.00 |
| residual | 6.54 → 5.81 | 6.45 / 6.15 / 6.35 | 6.35 | 4.10 | 5.27 / 6.84 | 100.00 |
| rope | 6.69 → 5.73 | 6.98 / 5.42 / 6.54 | 5.96 | 4.49 | 6.59 / 5.08 | 61.82 |
| scratchpad | 6.03 → 5.54 | 6.98 / 5.76 / 5.57 | 5.37 | 4.69 | 4.79 / 7.03 | 78.96 |

QIOS and residual each chose a single state on the entire post-adaptation L32 composition panel. The full system concentrated 91.11% of its predictions on one state and had perplexity 16.91. Every G arm was already below 7% old-skill competence at acquisition. The archived norm-matched shams used five worlds and two cases per world. Their old-task scores range from 7.5% to 10%, on a smaller panel than the primary evaluation. These comparisons cannot establish protective forgetting or calibrated noise advantages.

## Factorial contrasts

The eight F arms crossed mandatory transport, twin querying and structural initialization at S3 on the register family. The largest L32 renderer conjunction was 6.54%, shared by several arms. All seven development contrasts are below. A main effect averages over the other switches. An interaction is a difference of differences, averaged over any remaining switch. Positive magnitudes indicate the direction under 0→1 coding.

| Contrast | L32 conjunction difference (percentage points) |
|---|---:|
| mandatory transport | +0.24 |
| twin query | -1.22 |
| structural init | +0.59 |
| mandatory transport x twin query | +0.59 |
| mandatory transport x structural init | -0.68 |
| twin query x structural init | +1.07 |
| mandatory transport x twin query x structural init | -1.56 |

The observed main effect of transport was +0.24 points. Querying had a negative marginal effect in this panel. Each effect comes from a single training seed, and all eight arms have low absolute accuracy. Use the frozen interventions and public verifier controls before increasing factorial compute.

## Optimizer comparison

The three register-task arms each selected a peak learning rate of 0.001 and completed 1,024 applied updates. The original worker ranked optimizer jobs by retrieval at L32. The table also shows the intended long-composition endpoint.

| Optimizer | L32 composition, both (%) | L32 retrieval in receipt (%) | Perplexity | Median / max preclip norm | Summed update seconds |
|---|---:|---:|---:|---:|---:|
| adamw | 6.84 | 5.42 | 5.34 | 1.81 / 131.38 | 1399 |
| certified | 4.59 | 5.57 | 6.26 | 2.80 / 123.87 | 1654 |
| muon | 5.66 | 5.42 | 6.21 | 2.93 / 130.86 | 1430 |

AdamW had the best composition conjunction and perplexity in this comparison. The certified arm took about 18% more update time than AdamW. Its synthetic non-normal witness probe reported a 16-step norm of 1,149.34. That diagnostic concerns an example operator. It does not measure trained-network stability or establish downstream superiority.

## Execution and reuse

Across 23 native main-campaign training journals, the summed update time was 50,766 seconds (14.10 device-hours), with zero recorded skipped updates. This excludes evaluation, historical workers and scheduler overhead. The two device qualification records both reported successful restoration, a nonzero task gradient (~0.05784) and an answer-output change (~0.05853). The exact checks include a squared amplification of 2 for the simplex merge example, a legacy guard eigenvalue of 10, equal-norm wrong attractors and the even-depth equivalence example. They qualify specific implementation behaviors. Scientific interpretation still depends on the task panels.

The old-skill floor suggests a smaller acquisition diagnostic should precede any retention change. In the shared task generator and the answer path, measure public-oracle feasibility, answer and language losses separately, output concentration, and whether a controlled evidence change changes the predicted answer. Require successful acquisition on unfamiliar worlds before comparing retention algorithms.

[All native endpoints](native_endpoints.csv) · [Training and stability measurements](training_health.csv) · [All 259 registered rows](campaign_ledger.csv) · [Signed factorial contrasts](factorial.csv)
