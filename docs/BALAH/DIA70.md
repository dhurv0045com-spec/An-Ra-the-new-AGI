# Janus Nova | Learning which observations belong together

**DIA-70 through 70C · 31 December 2026 · Development result · HOLD**

A learned feature can be useful with either sign. In one run, both channels learned to give *lower* scores to consistent observations. Our code kept only the highest scores and the average. On new worlds that model found every relevant input in just 30 of 288 cases. Keeping the lowest scores as well as the highest, with the same starting weights and training histories, raised that to **135 of 288**. It also helped both other seeds on bit accuracy.

[Registration and amendments](DIA70_PLAN.md) · [Measurements](../../Experiment%20Result/BALAH/DIA70.json) · [Model](../../experiments/nova/prism.py) · [DIA-69](NOVA69.md)

**Decision.** Keep Mirror as the raw observation research model and Mirror4 as the hybrid. Mirror4 reached **81.15% direct accuracy** on the second independent panel. The simpler fixed cell encoder with the same trained trunk reached 81.14%. A separate Bayesian calculation reached 81.69% retrospectively. The new representation addresses the old blind spot, but learning the cell scores has no established advantage over those controls. Keep the current default. The numeric Gauntlet adapter measured zero cognitive benchmarks. C01–C07 were inapplicable. One retained model regressed under G02. No sealed confirmation or claim of general intelligence.

![The matched change from maximum and mean to both extremes](DIA70_SEEDS.svg)

## What the learner sees

Each example is a row of binary switches and one observed answer. The neural model must rank the switches. The same Nova readout then predicts a new answer by weighting nearby examples. The symbolic investigator can instead use the ranking to select variables for an executable table. We changed the encoder while keeping the readout, search, loss and question budget fixed.

DIA-69 found a pair of different four-input rules with identical first-, second- and third-order evidence. A deeper network receiving those statistics cannot distinguish their supports. Here we delay compression until the model has considered **which input values occurred in the same row**.

### First attempt · Prism

For every unordered group S of one to four columns, count how many members are on in a row. Embed that count with six learned filters. Sum the embeddings weighted by centered labels and take the absolute value. Pass the largest response among groups containing each variable to the original equivariant trunk. The implementation groups rows by count before multiplying by the filter bank, an algebraically equivalent shortcut. The filters are shared across orders and normalized within each order.

Prism learns from public rows and labels. The programmer supplies the group construction and maximum order. For example, `1000` and `0100` get the same embedding within a particular group. This symmetry can hide an asymmetric rule. The fixed W4 control uses an alternating sign by count, equivalent up to normalization and centering to a signed product. Frozen holds the initial filters constant while training the rest of Prism.

### Second attempt · Keep the local patterns

Cells assigns each distinct bit pattern in a group its own address. For an address with n observations and m minority labels, a shared network with a 16-unit hidden layer produces two numbers from log(1+n), log(1+m), and m/(n+1). Its contribution to the group is weighted by n/N, with N the number of rows. Empty cells contribute zero. A small differentiable lookup table evaluates the network once per possible count pair. There is no supplied operation list or hidden rule identifier.

This retains distinctions between patterns when grouping the evidence. Summing the cell scores is deliberately invariant to address names and to swapping the two labels within any one cell. A learner with this representation sees consistency, not the full function. It still needs the original observations to know which answer to give.

| Model | Evidence sent to the per-variable trunk | Trainable weights |
|---|---|---:|
| M3 | Nova's 14 statistics and third moments | 10,081 |
| W4 | Fixed order 1–4 signed responses | 9,817 |
| Frozen | Six random count filters, fixed | 10,297 |
| Prism | Same filters, learned | 10,327 |
| Cells | Learned cell scores, maximum and mean | 10,203 |
| Lattice | Cells plus W4 | 10,299 |
| Mirror | Learned cell scores, maximum and minimum | 10,203 |
| Mirror4 | Mirror plus W4 | 10,299 |
| Static4 | Fixed cell purity and squared purity, both extremes, plus W4 | 10,201 |

The group-based models also receive label imbalance and inverse square roots of sample count and width. Static4 uses purity 1−2m/n on occupied cells. Its downstream trunk **is trained**. Mirror uses no explicit fourth-order parity filter. The design draws on shared functions over sets in [Deep Sets](https://arxiv.org/abs/1703.06114) and learned relationships in [Relation Networks](https://arxiv.org/abs/1706.01427). The grouping, cell statistics and experiment are specific to this study.

### Third attempt · Preserve both signs

In development, Cells seeds 7001, 7013 and 7027 exactly ranked the generating inputs in 63, 66 and 13 of 144 worlds. For cells containing four observations, the learned scores for unanimity minus a two-against-two split were (+.449, −.213), (+.439, +.269), and (−.319, −.392) respectively. A maximum can lose the strongest signal when consistency lies at the low end.

Mirror replaces the mean with a minimum. If the sign flips, the two extremes simply exchange roles with a sign reversal. The next layer can still use both. The intervention changed the pooling operation during training and evaluation. It cannot isolate how much came from the gradients versus the final readout. We retained the failed seed. All three matched pairs began with identical weights within each pair.

## Experiments in order

Each local fit received 600 AdamW updates of 16 histories at learning rate .002, with global norm clipping at 1. Each arm had three training seeds. All arms within a seed saw the same examples. Half the batches used Nova's enriched training generator and half used nonconstant symmetric maps of up to four inputs. The latter excluded four-way parity and its complement. Inputs had 6–12 columns in training. Training includes supervision of relevance and a prediction loss. No support, arity, family or noise rate is given to the learner at test time.

The main panels use 16 columns, 48 starting observations, 64 distinct clean queries, and independent label flips at 0% or 15%. Six families have equal weight. A trained model can see familiar three-way parity during training. The fork is a conditional choice between a two-input difference and a conjunction with one shared input. Cascade and majority of differences require six relevant variables, beyond any single view. Archived Moments20 and Grown50 use both prior seeds 6401 and 6413. Their training curricula and much longer exposures differ. Use M3 for the matched comparison.

### DIA-70 · First independent panel

The same 144 development worlds served both early screens. Direct accuracy was 72.07% M3, 74.13% Frozen, 75.71% Prism, 76.75% W4, 73.28% Cells and 77.02% Lattice. These scores motivated the second design. We locked Lattice before the next 288 worlds.

| First independent panel | Direct accuracy |
|---|---:|
| Lattice | 79.31% |
| W4 | 79.28% |
| Prism | 78.10% |
| Frozen | 76.22% |
| Cells | 75.27% |
| M3 | 74.22% |
| Moments20 / Grown50 | 71.98% / 71.86% |
| Marginal covariance / untrained Lattice | 61.19% / 59.23% |

Lattice beat M3 by 5.09 points [3.41, 6.83] and Moments20 by 7.33 [5.56, 9.11]. The gap to W4 was only +0.03 [−0.52, 0.57]. Outside the two parity families, the M3 gap fell to +0.28 [−0.50, 1.05]. The stronger attribution criterion failed. Cells 7027 again regressed. This motivated the registered pooling intervention on fresh blocks.

### DIA-70B · Second independent panel

Two blocks of 144 worlds each. All percentages average training seeds within each world. The support score asks whether the k highest logits name the true input set. Only the judge knows k. Perfect counts require all 64 queries correct and are given per training seed. Brier measures mean squared probability error. Timing is mean CPU milliseconds per single-world direct forward including the readout, excluding loading and tensor setup.

| Model | Overall | Clean | 15% flips | Exact support | Perfect /288 | Brier ↓ | ms |
|---|---:|---:|---:|---:|---|---:|---:|
| Mirror4 | **81.15** | 90.21 | 72.09 | 48.50 | 78, 74, 75 | .1337 | 3.85 |
| Static4 | 81.14 | 90.27 | 72.01 | 48.26 | 73, 72, 76 | .1360 | 3.72 |
| Mirror | 80.51 | 90.21 | 70.81 | 46.76 | 74, 74, 72 | .1386 | 2.78 |
| Lattice | 79.33 | 87.85 | 70.82 | 39.00 | 54, 74, 52 | .1421 | 3.79 |
| W4 | 79.11 | 87.08 | 71.15 | 36.92 | 52, 52, 55 | .1453 | 1.71 |
| Cells | 75.47 | 83.07 | 67.86 | 34.03 | 68, 68, 13 | .1665 | 2.70 |
| M3 | 74.30 | 79.42 | 69.18 | 25.35 | 44, 40, 40 | .1780 | 1.26 |
| Moments20 | 71.49 | 77.58 | 65.40 | 16.67 | 29, 21 | .1970 | 17.23 |
| Grown50 | 71.42 | 77.54 | 65.31 | 15.97 | 30, 20 | .1971 | 42.56 |

The two blocks gave Mirror4 80.86% and 81.44%. Mirror4 cleared the prespecified direct comparisons with Lattice (+1.82 points [1.29, 2.37]) and W4 (+2.04 [1.21, 2.87]). Even outside parity, its gain over W4 was +3.95 [2.98, 4.92]. Its difference from Static4 was **+0.011 [−0.327, 0.347]**. A later Bayesian baseline on these same observations reached 81.69% and recovered 51.04% of supports. Mirror4 minus Bayes was −0.54 [−1.16, 0.07]. This comparison was exploratory.

| Family, 48 worlds each | M3 | W4 | Mirror | Mirror4 | Static4 | Moments20 |
|---|---:|---:|---:|---:|---:|---:|
| Three-way parity | 92.33 | 92.50 | 90.32 | 92.88 | 92.95 | 77.08 |
| Four-way parity | 50.74 | **82.23** | 74.69 | 78.27 | 78.10 | 50.39 |
| Repeated input | 87.79 | 87.11 | **92.59** | 92.09 | 91.94 | 87.45 |
| Cascade | 66.18 | 65.95 | **71.40** | 70.50 | 70.28 | 67.51 |
| Majority of differences | 67.91 | 66.64 | 67.34 | 67.22 | 67.55 | **68.68** |
| Asymmetric fork | 80.85 | 80.24 | **86.73** | 85.95 | 86.02 | 77.82 |

On the full six-bit cube, parity of the first four versus last four inputs produced exactly identical M3 logits for all seeds. Mirror's maximum logit differences were 5.82, 7.87 and 6.98. Frozen also broke the collision. Separation alone proves availability of information, not a benefit from training. W4 remains strongest on four-way parity. Outside parity Mirror4 actually trailed Mirror by 0.58 points [−0.92, −0.25].

The matched Cells → Mirror gains were +0.54, +0.33 and +14.25 points in training seed order. Mirror4 beat Lattice in two seeds and lost by 0.20 points in 7013. The large rescue matters. The two small gains alone would give much weaker grounds for recommending a change.

### Did the new representation buy better experiments?

Two separate screens used 72 fresh worlds each. Each policy started with 48 labels. Active policies chose 12 questions, then used 12 independent audit labels to accept a repair only if it saved at least two errors. Passive policies received 24 random examples. Every policy faced the same 64 clean queries, excluding the union of all purchases. We also refitted the selected table on all 72 labels, either after the audit vote or taking the repair unconditionally. These latter analyses are secondary.

On the first screen active Lattice reached 80.66%, ahead of symbolic by 8.81 points [5.27, 12.70]. Its advantage over active Moments20 was uncertain at +1.99 [−0.39, 4.34]. Passive Lattice reached 84.02%. The active criterion failed.

| Second screen | Initial program | Active | Refit after vote | Repair then refit | Passive |
|---|---:|---:|---:|---:|---:|
| Mirror4 | 77.23 | 80.90 | 81.82 | 83.91 | 83.61 |
| Static4 | 77.70 | 80.95 | 81.89 | 84.86 | 84.17 |
| Lattice | 76.48 | 81.60 | 82.38 | 84.62 | 82.54 |
| W4 | 76.22 | 80.45 | 81.35 | 83.77 | 82.40 |
| Moments20 | 70.66 | 79.24 | 79.06 | 81.39 | 75.64 |
| Symbolic | 62.17 | 75.69 | 77.02 | 80.03 | 69.57 |

Active Mirror4 gained 5.21 points [2.26, 8.50] over symbolic and 1.66 [−0.89, 4.40] over Moments20. **It lost 2.71 points [−5.57, −0.26] to its own passive control.** Most of the deficit occurred under noise (71.72% versus 76.48%, compared with 90.09% versus 90.74% clean). Proposal and repair took 65.6 ms per world for Mirror4, 200.7 for Moments20 and 15.6 for symbolic.

Changing Lattice to Mirror4 changed 102 of 216 question sequences and 98 final tables. That establishes a route from the representation to behavior. It did not establish better questions. The gains from using all available labels make the handling of feedback a plausible bottleneck. The screen compares complete policies and cannot attribute the gap entirely to acquisition.

### Out of template · Give the learner a new truth table

We drew 48 fresh four-input functions with every input essential, rejecting symmetric maps and the training formula under input flips and permutations. Each world kept the same function and queries across conditions. In the switch condition, the first 24 noisy labels came from four entirely different columns. The recent-only diagnostic knew to drop those 24.

The new Bayesian control visits the same groups. It starts with equal probability for orders one through four and equal mass per group within an order. It integrates a separate Bernoulli probability with a Beta(½,½) prior for each local pattern. Summing posterior mass over groups containing a column gives its inclusion probability for the common prediction rule. This control requires no gradient training.

| Model | Clean | 15% flips | Switch and flips | Last 24 only |
|---|---:|---:|---:|---:|
| Mirror4 | 92.14 | 75.27 | 60.74 | 61.30 |
| Mirror | 93.36 | 75.39 | 60.80 | 60.98 |
| Static4 | 93.45 | 75.23 | 60.51 | 61.86 |
| W4 | 84.89 | 70.19 | 60.37 | 62.07 |
| Moments20 | 81.87 | 70.98 | 59.47 | 62.30 |
| Bayes | 94.99 | 74.02 | 61.33 | 62.66 |

Mirror4 trailed Bayes on clean data by 2.84 points [−4.38, −1.39]. The noisy gap was +1.25 [−0.24, 2.70]. Mirror4 recovered the full set of inputs 79.17% of the time clean, 13.19% with noise and **zero times after the switch**. A predictor can get most answers right while still identifying the wrong cause.

### Are 24 recent rows simply too few?

On another 48 worlds we held 24 old rows fixed and varied the length of the new segment. All labels had 15% flip probability. The all-current control had the same total number of rows, all labeled under the final rule. The known-boundary control discarded 24 observations. All three shared the recent rows and queries.

| Mirror4 | 24 recent | 48 recent | 96 recent |
|---|---:|---:|---:|
| Include old rows | 57.88 | 63.99 | 79.60 |
| All-current control | 72.44 | 81.04 | 91.48 |
| Known boundary | 61.87 | 73.10 | 87.55 |

With 48 new rows, discarding old evidence gained 9.11 points. Another 24 valid rows were worth a further 7.94. Stale evidence and limited sample size both mattered. This suggested a test where the learner has to decide whether to discard anything.

### DIA-70C · Can Janus tell when to forget?

![Mirror4 accuracy on paired histories with and without an unmarked change](DIA70_BOUNDARY.svg)

We paired stable and changed histories on 72 new worlds. Each had 96 observations, 15% flips and 64 clean queries. Changes at row counts 24, 40 and 56 were equally frequent. The detector received only ordered examples. We gave no change and one change equal prior mass, distributing the latter across nine possible splits, 16 through 80 by eights. We compared whole-history evidence to the average product of the two segment evidences. When the split model won, the most probable split determined the suffix passed to frozen Mirror4.

The detector flagged **64/72 changes**, located 28 exactly and raised **5/72 false alarms**. Detection cost about 44 ms per history. The changed-world gain over full history was +9.44 points [6.77, 12.03]. Stable performance fell 0.44 points [−1.47, 0.21]. Averaging the two conditions within each world, automatic selection beat full history by 4.50 points [2.97, 5.98] and fixed recent 48 by 8.15 [6.05, 10.17]. It cleared the registered boundary criteria.

The detector is a supplied Bayesian calculation. With the same automatic cut, the Bayesian predictor reached 91.91% stable and 77.82% changed, beating Mirror4 by 2.26 points overall [1.35, 3.18]. The evidence supports selecting relevant history. It gives no reason to credit a neural network for discovering the change. Each change was abrupt, occurred once and was on the candidate grid.

## How much to trust this

Intervals are paired percentile 95% task bootstraps with 5,000 resamples. Seed outcomes were averaged within each world before resampling. The intervals describe variation across these worlds conditional on the fitted models. They do not capture training-seed uncertainty or correct for multiple comparisons. Development blocks were reused during design. New blocks were opened after the corresponding decisions in the local plan. These screens remain exploratory.

The experiment ran on CPU with one Torch thread, PyTorch 2.11.0, 27 fits and 145.66 seconds summed training-loop time, excluding platform checks and evaluation. Every fit saw 9,600 histories. Clipping was frequent (392–540 of 600 updates per fit). Learning rate and convergence remain open questions. At width 16 the encoder examines 2,516 groups per history, or 120,768 row-group assignments in a 48-row pass. Mirror4 computes an additional count pass. The design grows as the fourth power of width. Cells and its variants support 1–128 rows and 1–16 columns. The task is synthetic, binary and supervised on generating variables during training.

### Checks and failures retained

- All 12 platform commands exited successfully. The first Prism attempt stopped before optimization when A02 could not use cached inference tensors in autograd. The failed directory remains under `failed-prism-7001`. Creating index caches outside inference mode fixed the adapter. Per-fit source hashes preserve the versions used across the iterations.
- Each successful fit passed the causal check. Stage 0 recorded 8 passes and 2 inapplicable tests (A01, L02). Stage 1 recorded 4 passes (I01, I02, E01, E02) and 10 inapplicable tests (I03, A03, A04, C01–C07). No failures or adapter errors remained in these two stages. The numeric interface lacks the hooks for cognitive coverage. CPU timings cannot answer GPU throughput questions.
- Stage 2 covered matched local direct comparisons. The first development screen passed both applicable tests. The next development and both independent screens passed G01 and failed G02. Cells 7027 lost 14.6 points in perfect-world rate against Cells 7001 in development, then 9.4 and 10.8 points against M3 7001. G03 and G04 lacked common cognitive scores and sealed data. No benchmark definitions changed. The G02 failure is retained in the campaign decision.
- Each fit checked equality of the second update after restoring weights and optimizer, including the loss, norm and state signature. This tests that specific restart point. Cold prediction and serial versus batch agreement were checked separately. The audit checked fit digests, matched initializations, saved predictions, independent weighted Hamming readout within 1e−5, paid labels, audit votes, program execution, held-out queries and paired transfer scores. Repeating the audit produced identical summary bytes. The focused suite passed 36 tests.
- For future runs, Palantiri should record identical task streams alongside the existing exposure counts. Gauntlet would benefit from a numeric example adapter for the cognitive tasks. Until then report coverage separately. No sealed evaluation or verified completion bundle exists for this study.

## Run it locally

From the repository root, with the local evidence folder alongside the checkout, run the [prediction command](../../tools/prism_predict.py). It uses the first Mirror4 training seed. On the included clean four-input demonstration, direct prediction and the induced table each got 16/16. This illustration is excluded from the study.

```powershell
$python = '../.venv-cuda/Scripts/python.exe'
& $python -m tools.prism_predict ../Nova70-20261231/fits/mirror4-7001
```

Add `--input example.json` for your own binary matrices `examples` and `queries` and a vector `labels`. Output includes ranked zero-based column indices, probabilities, direct answers and program predictions. Add `--auto` only for a time-ordered 96 × 16 history. The model does not need the original ZIP for prediction.

### Reproduce the study

Keep `../../NOVA_RESUME.zip` available for the archived baselines. The original run kept checkpoints, platform logs, compressed trials and the failed preflight outside Git in `../Nova70-20261231`. To recompute the audit alone, use `& $python -m tools.audit_prism ../Nova70-20261231 --dest ../Nova70-20261231/verified.json`. For a new run use a new output directory. Times and source digests can differ from the historical run.

```powershell
$python = '../.venv-cuda/Scripts/python.exe'
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$out = '../Nova70-replay'
New-Item -ItemType Directory -Path $out -ErrorAction Stop
& $python -c "import sys; from pathlib import Path; from tools.nova_offline import boot; boot(Path(sys.argv[1]) / 'platform')" $out
if ($LASTEXITCODE) { throw 'Platform checks failed' }
& $python -m tools.train_prism "$out/fits" --arms m3 w4 frozen prism cells lattice mirror mirror4 static4
if ($LASTEXITCODE) { throw 'Training failed' }
foreach ($phase in 'dev','dev2','test','active','mirror','paid') {
    & $python -m tools.study_prism $out $phase
    if ($LASTEXITCODE) { throw $phase }
}
foreach ($module in 'prism_transfer','prism_history','prism_boundary') {
    & $python -m "tools.$module" $out
    if ($LASTEXITCODE) { throw $module }
}
& $python -m tools.audit_prism $out --dest "$out/summary.json"
if ($LASTEXITCODE) { throw 'Audit failed' }
```

[Figures](../../tools/prism_figures.py) regenerate from the curated JSON via `& $python -m tools.prism_figures`. The [audit](../../tools/audit_prism.py) and [tests](../../tests/test_prism.py) describe the checks.

## Next decision

Keep the default unchanged. Before spending more on depth, test whether a learned model can select a small fraction of the 2,516 groups under a fixed time budget. Require it to compete with exhaustive Bayes, fixed purity and random group selection on fresh asymmetric rules, including gradual and off-grid changes. Measure how often the selected groups even contain the right inputs. That separates failure to look in the right place from failure to interpret the observations once found.
