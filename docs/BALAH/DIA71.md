# Janus Nova | Which relationships are worth checking?

**DIA-71 through 71E · 31 December 2026 · Development study · HOLD**

Janus examined **305 of 2,516 possible groups on average** and predicted 80.74% of answers correctly on 288 fresh worlds. Exhaustive Bayesian search reached 81.59%. The sparse route saved 87.9% of full group evaluations. Its advantage in elapsed time appeared when processing histories in batches. Single cases took slightly longer.

The learned shortlist beat an untrained copy by 1.43 percentage points. Its lead over a simple fixed selector was only 0.42 points [−0.01, 0.89]. The strongest result came from giving the search a second chance to include an input that looked weak on its own. Keep the sparse routes available for research. Leave the Janus default unchanged.

**Coverage limit.** Gauntlet measured zero cognitive benchmarks. C01–C07 were inapplicable to the numeric adapter. All figures below concern synthetic binary observations. The original serial versus batch failure and its repair are recorded below.

[Plan and dated sequence](DIA71_PLAN.md) · [Audited measurements](../../Experiment%20Result/BALAH/DIA71.json) · [Network](../../experiments/nova/scout.py) · [Search](../../experiments/nova/routes.py) · [DIA-70](DIA70.md)

| Independent comparison | Direct accuracy | True group visited | Full groups | CPU ms per case |
|---|---:|---:|---:|---:|
| Learned shortlist alone | 71.79% | 40.43% | 262 | 1.43 |
| Random shortlist + index | 77.60% | 38.12% | 305.5 | 1.91 |
| Fixed energy + index | 80.32% | 69.44% | 305.2 | 2.16 |
| **Indexed Pair, primary** | **80.74%** | **71.14%** | **305.4** | **2.36** |
| Mixed, expanded shortlist | 81.07% | 79.94% | 360.2 | 2.40 |
| Exhaustive Bayes, optimized | **81.59%** | 100% | 2,516 | 2.25 |
| Exhaustive Bayes, DIA-70 implementation | 81.59% | 100% | 2,516 | 4.78 |
| DIA-70 Mirror4 | 80.97% | 100% | 2,516 | 8.56 |
| DIA-70 Static4 | 81.25% | 100% | 2,516 | 8.38 |
| DIA-70 W4 | 78.69% | 100% | 2,516 | 3.73 |
| Archived Moments20 | 71.85% | — | Different encoder | 30.38 |
| Archived Grown50 | 71.89% | — | Different encoder | 75.11 |

A visit means scoring the exact set of generating columns, before deciding which variables matter. The denominator is 216 worlds where the true set has at most four members. Exhaustive encoders visit every eligible set by construction. Accuracy includes 72 six-input worlds too. Times are medians for one history and 64 queries with one CPU thread, including selection and prediction, excluding model loading and tensor setup. Archived models had different training budgets.

![Paired accuracy gains over six controls](DIA71_EFFECTS.svg)

## A case the network almost threw away

On the included demo the first model picked columns 11, 13, 15, 7, 2, 12, 5 and 0. Only one of the four useful columns was in that list. Even perfect reasoning within those eight would have missed the complete relationship.

A separate index proposed the quartet 1, 6, 9, 13. After inspecting 299 distinct groups, Janus ranked those four inputs highest and got 16/16 demo answers correct. The example is illustrative and excluded from all screens.

## What is learned

The [Scout network](../../experiments/nova/scout.py) sees raw examples and noisy binary answers. We supply a transformation. Map every input to ±1, center the answers, and compute the absolute association of each single column and each pair product with the answer. Scale by the square root of sample size. These statistics cost 16 singles and 120 pairs.

For each ordered pair, a shared network receives three values, the two marginal strengths and their joint strength. It can learn that a strong pair means something different when its other member already has strong evidence. Six channels of messages are pooled by maximum and mean for each input. A Nova block exchanges information across all columns and produces one score per input. We retain the eight best.

- **Pair** learns from the original relevance and prediction losses. Ground-truth input masks are training targets only.
- **Cover** starts from the same weights. It also penalizes a relevant input falling below the distractor that would exclude it from the shortlist. On narrow training tasks the shortlist is at least as large as the true set. Its loss weight is 0.35.
- **Energy** ranks each input by the sum of its squared marginal strength and squared strongest pair strength. This fixed rule is the crucial competing explanation.

The selector has 5,383 trainable parameters. The learner chooses where to look through its ranking. The group templates, index, Bayesian verifier and prediction formula are supplied. It receives no world ID, arity, noise level, truth table or query when selecting.

## Two ways into the search

**The shortlist.** Visit the 56 triples and 70 quadruples among the eight selected columns. Include the original singles and pairs for a total of 262. The sparse code constructs combinations of eight indices. It never scores a list of all possible triples or quadruples to decide which ones to keep.

**The index.** Suppose two pairwise differences are identical after one is flipped wherever the answer is 1. Their four columns together can explain that answer by parity. We can find such a match by looking up a short binary string.

1. Pick ten predetermined subsets of ten rows each. For every singleton and pair form its ten binary values or pairwise differences. A string and its complement share a bucket. A collision keeps one deterministic representative, the largest input bit mask.
2. Flip each string by the observed answers and probe the corresponding bucket. Retain disjoint matches with three or four distinct inputs. This can propose a relationship even if every member individually looked useless.
3. Order new proposals by match count, with input mask breaking ties. Add at most 64 beyond the shortlist. The largest possible primary search is **326 groups**.

A match uses ten rows. A full evaluation uses all 48. This distinction matters for cost. Each case takes 1,360 bucket writes and 1,360 probes. On the independent panel 251.5 matches on average collapsed to 45.9 distinct partial proposals before removing overlap with the core. Total full groups ranged from 290 to 325. The index depends on row order, receives no useful chronology in these tests and can miss a noisy pattern. Its tie rules can favor particular column positions.

**Verification.** We reuse the [DIA-70 Bayesian control](../../tools/prism_transfer.py). For each group address integrate the answer frequency under a Beta(½,½) prior. Sum log evidence over addresses. Use the original equal prior on orders and uniform prior within an order, renormalized over visited groups. Summing posterior mass over groups containing an input gives its weight for the common Nova distance-based predictor. This is a truncated approximation. Selection and verification use the same observations, so its weights should not be treated as calibrated probabilities of discovering the cause.

## How the design changed

The first four screens reused 96 development worlds. Every change was logged in the [plan](DIA71_PLAN.md) before running that version. We kept the failed designs.

| Pair design | Groups | True group visited | Accuracy |
|---|---:|---:|---:|
| Eight-column shortlist | 262 | 31.48% | 70.68% |
| Add ten-slice index | 306.0 | 64.81% | 79.14% |
| Leave one slot open + index | 369.6 | 74.07% | 78.57% |
| Mix the core with open slots + index | 360.7 | 74.07% | 78.90% |
| Exhaustive Bayes | 2,516 | 100% | 80.16% |

The first design missed every true parity group. The index addressed this failure. On unfamiliar maps the third and fourth relevant inputs ranked 6.3 and 10.6 on average. We tried letting any column fill one slot, using two of the best four for triples and three of the best five for quadruples. It found more true groups but lost accuracy. Mixed kept the full eight-column core and added 56 extensions, combining each outsider with two of the top three or three of the top four. We froze indexed Pair as primary based on its development accuracy.

## Independent results

Each of two independent blocks contained 144 worlds, nine per family and noise cell, with twice that count for new asymmetric truth tables. Half the histories had clean labels and half had 15% independent flips. Each world had 48 examples of width 16 and 64 distinct clean test queries disjoint from training observations. Some templates, including three-input parity, can be familiar. Fresh asymmetric rules require all four inputs and exclude symmetric functions and the four-input training formula under input complements and permutations.

| Family | Shortlist | Indexed Pair | Mixed | Energy + index | Dense Bayes | Mirror4 |
|---|---:|---:|---:|---:|---:|---:|
| Three-way parity | 51.07 | 86.39 | 87.05 | 86.41 | 89.15 | 90.42 |
| Four-way parity | 52.13 | 84.55 | 84.06 | 84.11 | 83.68 | 82.12 |
| Repeated input | 90.49 | 90.73 | 91.87 | 90.45 | 91.71 | 90.89 |
| Cascade | 72.63 | 72.40 | 72.03 | 72.70 | 74.09 | 71.72 |
| Majority of differences | 67.69 | 67.93 | 68.48 | 67.97 | 66.06 | 68.24 |
| Asymmetric fork | 80.87 | 82.34 | 82.06 | 81.55 | 83.16 | 83.13 |
| New asymmetric tables | 79.70 | 80.80 | 81.52 | 79.69 | 82.42 | 80.63 |

**What training bought.** Pair scored 79.73% and 81.75% in the two blocks. The three training seeds reached 80.67%, 80.79% and 80.76%, each ahead of its random counterpart. The pooled gain over random was +3.14 points [2.13, 4.22]. Replacing the trained weights with their initial values lowered accuracy to 79.31% and true group visits to 59.26%. Training improved these by +1.43 [0.88, 2.01] and +11.88 [8.33, 15.43]. Cover changed accuracy by less than 0.01 points.

**What a simple rule bought.** Fixed marginal ranking reached 78.72%, the strongest single or pair response reached 80.06%, and Energy reached 80.32%. Against Energy, Pair gained 1.70 points in true visits [−1.39, 4.78]. Both that interval and the accuracy interval include zero. The registered learned advantage criterion failed.

**What the index bought.** Removing it cost 8.95 points [6.94, 11.09]. Outside parity the gain was +0.65 [0.14, 1.26]. The index alone with singles and pairs scored 77.43% using 181.9 groups. Adding the learned shortlist improved accuracy by 3.31 [2.21, 4.46] at additional cost. Its contribution overlaps with the index, so these effects cannot be added.

**What remains missing.** Pair trailed optimized Bayes by 0.85 points [−1.66, −0.05] and Mirror4 by 0.23 [−1.15, 0.68]. Both lower bounds fell outside the registered one-point tolerance. Pair got every query right on 26.16% of fit–world cases versus Bayes 26.39%. Its Brier error was .1344 versus .1288. Exact recovery by ranking the true number of inputs was 45.25% versus 51.74%. Only the judge knew that number.

Pair accuracy fell from 90.38% clean to 71.10% noisy. Its true visit rate fell from 88.58% to 53.70%. Mixed raised overall visits by 8.80 points [5.40, 12.65] at a cost of about 55 more groups. Its accuracy gain was uncertain at +0.33 [−0.12, 0.82].

### When does less search actually save time?

Single-case Pair took 2.36 ms versus 2.25 ms for optimized Bayes. The primary latency criterion failed. Dense operations are regular, while sparse selection requires a network call, bookkeeping and deduplication.

The [batched implementation](../../experiments/nova/scout_batch.py) isolates each history's buckets using separate index ranges. It packs variable-length groups into one likelihood calculation, with empty lanes carrying zero posterior mass. The dense control caches every input-independent address code. Both include prediction. A post hoc replay of the same 288 histories at batch size 16 measured **0.99 ms per history for Pair and 3.01 ms for dense**, about 3.0× the throughput. No groups changed and no binary decision changed. Maximum probability difference from single-case replay was 5.37 × 10⁻⁷.

Each of 18 batches ran three timed calls per model after warm-up in randomized model order. Take the median repeat, average the three Pair seeds within a batch, then report medians across batches. Mean paired saving was 2.07 ms per history [1.91, 2.22]. These are machine-specific throughput numbers. The dense batched implementation was itself slower per case than single-case dense. There was no GPU measurement.

## DIA-71E | Let the first search guide the next

The eight best columns sometimes contain three useful inputs and a convincing distractor. Which triples deserve a fourth partner? Adaptive first evaluates the 56 triples in the core. It chooses the seven best by integrated evidence, then tries every outside input with each one. That is 56 extensions, as in Mixed. The implementation recomputes the 56 core triple scores in the final verifier. We count that extra work separately. The same retrieval index remains active.

On **160 additional unfamiliar rules**, each paired across clean and noisy conditions, the learned Adaptive route visited the true group in **80.42%** of cases. Mixed found it in 66.35%. The difference was +14.06 points [10.63, 17.71]. Accuracy improved by +0.63 [0.13, 1.18].

| Selector and expansion | Full groups | True group visited | Exact input ranking | Accuracy | ms |
|---|---:|---:|---:|---:|---:|
| Random Mixed | 360.3 | 13.44 | 23.23 | 77.88 | 1.86 |
| Indexed Pair | 305.2 | 48.54 | 38.65 | 81.67 | 2.38 |
| Learned Mixed | 360.0 | 66.35 | 48.85 | 83.21 | 2.35 |
| Fixed Energy Mixed | 360.0 | 63.75 | 48.44 | 83.15 | 2.32 |
| **Learned Adaptive** | 360.0 | 80.42 | 51.67 | 83.85 | 2.60 |
| Fixed Energy Adaptive | 360.1 | 80.00 | 51.56 | 83.91 | 2.39 |
| Exhaustive Bayes | 2,516 | 100 | 55.63 | 84.88 | 2.28 |

For Adaptive, add 56 repeated triple evaluations to the distinct group count. Its cap is 382 distinct groups. Learned minus fixed Adaptive accuracy was −0.06 [−0.49, 0.36] and the visit difference was +0.42 [−1.98, 2.81]. This fails the joint criterion. The evidence favors **using the observed consistency of partial explanations to choose extensions**. The learned initial ranking has no established advantage here.

![Adaptive search visits and exact ranking under clean and noisy evidence](DIA71_VISITS.svg)

Each condition contains 160 rules evaluated with three fitted selectors. These 480 outcomes share examples within each rule.

- Clean labels yielded 42 misses where fewer than three true inputs entered the shortlist. Once visited, 384 of 438 true groups also had all their members ranked above the distractors.
- Noisy labels yielded 105 misses with too few shortlisted inputs and another 41 where a possible extension was missed. In **229 of 334 visits**, the final ranking still got at least one input wrong. That is the largest observed failure category. This count is conditional on a visit. A set of top-ranked inputs can also be assembled from multiple groups.

The next test should hold the actual proposals fixed and compare the current inclusion-based readout against averaging predictions from complete candidate tables with shared noise estimation. Separately give both verifiers the true group among distractors as a diagnostic. That distinguishes a ranking or readout issue from genuinely insufficient labels. The present data do not resolve those explanations.


## Reliability and limits

This is an internal development study. Intervals are percentile 95% bootstraps with 5,000 paired resamples of independent worlds. Seed outcomes are averaged within worlds. DIA-71E averages both noise conditions within rule as well. The intervals are conditional on the fitted models, with no adjustment for testing multiple comparisons. Model choices changed after development. No independent sealed confirmation, retention assessment, paid questioning study or verified completion bundle was run. The method assumes binary columns and labels. The public demo and batch API support 48 observations of width 16. Scaling to larger widths remains unmeasured.

**Training.** We used one CPU thread, Torch 2.11.0 and NumPy 2.4.6. The six completed corrected fits used 35.45 summed training-loop seconds excluding checks, the initial partial run and evaluation. Seeds 7001, 7013 and 7027 each saw 600 AdamW steps of 16 histories, learning rate .002, weight decay .01. Each pair had identical initial parameter hashes and identical data hashes. The stream was exactly the [DIA-70 generator](../../tools/train_prism.py), with widths 6–12, alternating Nova enriched examples and symmetric maps excluding four-input parity. Training received relevance supervision. The two losses differ, so compare within-objective trajectories. First to final 100-update means fell from .68–.70 to .56–.58 for Pair, and .80–.84 to .69–.72 for Cover. Norm clipping at 1 fired on 355–440 updates per fit. Convergence is unresolved.

**Qualification.** All 12 platform boot commands succeeded. The separate causal test ran before every fit. A first float32 run stopped after Cover 7013 failed I02 with 3/4 exact serial versus batch matches. The identical input gave a 2.98 × 10⁻⁸ difference in a numeric output. We retained the failure, changed inference to double accumulation with float32 output, then repeated all six fits. The four overlapping final training weight digests matched exactly. No benchmark or threshold changed.

| Gauntlet scope | PASS | FAIL | NOT_APPLICABLE | ADAPTER_ERROR |
|---|---:|---:|---:|---:|
| Original Cover 7013 Stage 1 | 3 | 1 | 10 | 0 |
| Corrected Stage 0, each fit | 8 | 0 | 2 | 0 |
| Corrected Stage 1, each fit | 4 | 0 | 10 | 0 |
| Stage 2, each screen | 2 | 0 | 2 | 0 |

Stage 0 lacked A01 token logits and the L02 weighted-loss hook. Stage 1 passed I01, I02, E01 and E02. I03, A03, A04 and C01–C07 were inapplicable. The numeric adapter measures the selector. Stage 2 used matched Pair and Cover perfect-world outcomes for the four development screens, both independent blocks and transfer. It excludes the historical checkpoints and other policy variants. In transfer the stage comparison concerns the original indexed Pair and Cover policies only. Each Stage 2 coverage summary recorded 2 measured, 2 passes, 0 failures, 2 inapplicable, 0 adapter errors, 0 cognitive measured and 0 cognitive inapplicable at that stage, with empty warnings. Platform feedback for future work includes separate counts for partial probes and repeated groups, and support for cognitive assessments through the numeric interface.

**Replay.** Every fit restored its optimizer and weights at the midpoint and reproduced the next update and state signature. This checks one restoration point. Cold outputs and serial versus batch results were checked separately. Two implementation errors were caught before completing their first development rows, one in singleton address indexing and one in broadcast bucket updates. Explicit indices and flattened writes corrected them. The cold audit reconstructs the index with a scalar dictionary, checks group memberships, disjoint queries, scores and budgets, and verifies the first Pair seed with an alternate likelihood implementation and weighted Hamming calculation on the main screens. Original and optimized dense probabilities differed by at most 1.67 × 10⁻⁶. The packed neural route was checked against Torch on every main independent case. The 44 focused tests include guards against exhaustive construction in sparse mode.

## Use the trained selector

From the repository root with the evidence folder alongside it, run the first seed. Add `--groups` for the complete roster, `--route adaptive` or `--route mixed` for the extensions and `--input request.json` for custom observations. The request contains `examples` (48 × 16), `labels` (48) and `queries` (one or more 16-bit rows). Column numbers start at zero.

```powershell
$python = '../.venv-cuda/Scripts/python.exe'
& $python -m tools.scout_predict ../Nova71-20261231/models/pair-7001
& $python -m tools.audit_scout ../Nova71-20261231 --dest ../Nova71-20261231/verified.json
```

The [CLI](../../tools/scout_predict.py) needs only a fit folder and the source checkout. The research [batch API](../../experiments/nova/scout_batch.py) accepts CPU float32 tensors for examples, labels and queries plus a restored Scout. Passing `None` runs the exhaustive control. Raw checkpoints, gzipped rows, probe receipts, platform logs and historical failures are outside Git under `../Nova71-20261231`.

### Retrain and rerun

Keep the DIA-70 evidence at `../Nova70-20261231` and the historical models in `../../NOVA_RESUME.zip` for comparison. The following PowerShell sequence uses a new output directory. A new run will have different timing, source hashes and no historical failed fit. Use [the chart script](../../tools/scout_figures.py) to regenerate the two SVGs from the committed JSON.

```powershell
$python = '../.venv-cuda/Scripts/python.exe'
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$out = '../Nova71-replay'
New-Item -ItemType Directory -Path $out -ErrorAction Stop
& $python -c "import sys; from pathlib import Path; from tools.nova_offline import boot; boot(Path(sys.argv[1]) / 'platform')" $out
if ($LASTEXITCODE) { throw 'Platform checks failed' }
& $python -m tools.train_scout "$out/models"
if ($LASTEXITCODE) { throw 'Training failed' }
foreach ($phase in 'dev','index','open','mixed','test1','test2') {
    & $python -m tools.study_scout $out $phase
    if ($LASTEXITCODE) { throw $phase }
}
foreach ($module in 'bench_scout','scout_transfer') {
    & $python -m "tools.$module" $out
    if ($LASTEXITCODE) { throw $module }
}
& $python -m tools.audit_scout $out --dest "$out/summary.json"
if ($LASTEXITCODE) { throw 'Audit failed' }
& '../.venv/Scripts/python.exe' -m pytest -q tests/test_nova.py tests/test_nova69.py tests/test_prism.py tests/test_scout.py
```
