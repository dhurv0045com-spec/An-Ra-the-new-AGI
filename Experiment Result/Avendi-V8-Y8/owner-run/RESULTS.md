# Avendi V8-Y8 owner results

**Keep the small categorical executor as the structured reasoning reference.** With 25,232 trainable parameters it solved 192/192 confirmation families across three seeds. Its 19.31M counterpart solved 6/192 under the same fresh-data, answer-supervision and 512-update recipe. A frozen-weight probe found errors at the first edge, even with the correct starting entity. Separately, fresh procedural training rescued the small continuous executor, and the two-channel information policy earned positive net value at every seed. Unseen grammar and general program execution remain unresolved.

## What this run changes

| Decision | Evidence | Boundary |
|---|---|---|
| Use the small categorical executor as the reference for downstream work. | Across 192 matched confirmation families it succeeded on 186 where the large version failed; the reverse happened zero times. | Inputs were structured rows with a supplied step count. Autonomous halting and reading public bytes are separate capabilities. |
| Test the addressing rule before spending another full 20M training allocation. | With the large weights frozen, length-normalizing queries and keys repaired 916 incorrect edge rankings and broke 80 correct ones on the transfer panel. | This is a post-run probe at correct intermediate states. End-to-end recovery and the training-time cause remain open. |
| Continue information acquisition; redesign the program benchmark. | The paid policy had low expected regret at all three seeds. A parity rule that ignores every instruction beat the paired program learner at every seed. | Acquisition used known channel statistics. A passing program result needs parity-preserving interventions and fresh confirmation. |
| Preserve the completed scale cohort and resume the donor-dependent work separately. | 60 scale confirmations finished. The 63 pending jobs all name a missing archive. | Another allocation with the same inputs would leave those dependencies unresolved. |

## Run accounting and evidence

The owner ran the production notebook pinned to `8fcfd9c3788a4ea6398c7e666ff69bf0ff3579fd`. Of 327 registered job IDs, **240 completed, 24 were excluded by the locked ranking, and 63 remain pending**. The scale cohort completed all **60 locked confirmation evaluations** on paired panels. The campaign recorded zero worker errors and no clock or disk stop. This archive contains scientific results for the completed cohorts and cannot establish outcomes for the missing cohorts.

The intake verified the size and SHA-256 of all 1,445 manifest-listed members, unique ZIP membership, and all 240 completion records against the archived source, protocol and member digests. The selection references 42 development receipts. The unlocked scale cohort references 60 training receipts. Each confirmed prediction set names the corresponding frozen checkpoint digest. For the screen, factorial and scale confirmation, we independently walked each public graph to its supplied depth, checked its target, and regrouped eight distinct observations per family. The checkpoint probe below is an additional retrospective analysis on saved cases. The audit did not retrain a model. [Curated counts, archive digest and provenance](METRICS.json)

## Confirmed scaling result

Each table cell is complete families out of 192 across seeds 7, 19 and 41, with 64 families per seed. Every member of an eight-case family must be correct. All candidates received structured public rows and a step budget. Development ranked categorical and multihead first and second (both 1.0 on the behavioral screen), followed by hybrid, continuous, Transformer and dense. Dense was excluded before scaling confirmation. The selected recipe was fresh graphs plus endpoint supervision. Its development factorial score tied fresh graphs plus intermediate supervision.

| Architecture | Small, equal exposure | ~20M, equal exposure | Small, equal training time | ~20M, equal training time |
|---|---:|---:|---:|---:|
| Categorical | 192 | 6 | 192 | 9 |
| Multihead categorical | 192 | 8 | 192 | 6 |
| Continuous recurrent | 192 | 0 | 65 | 0 |
| Hybrid | 191 | 0 | 23 | 0 |
| Transformer | 0 | 0 | 0 | 0 |

Equal exposure means 512 updates of 16 presentations. The time arm used a 6.26-second synchronized **training** budget derived from the small Transformer screen. Generation, scoring and export were outside that clock. The large categorical completed 158–163 updates in the time arm. Its poor equal-exposure result establishes that fewer timed updates alone cannot explain the regression. A second audit matched the actual query, directed rows, target and depth of every small/large case. All ten equal-exposure jobs within each seed also have the same rolling digest of ordered training presentations and targets. The scale regression therefore persists after matching both the training stream and the evaluation cases. The 192 families are three seed-specific sets of 64; the eight variants within a family are dependent. The 60 evaluations reuse paired panels across conditions.

Across the equal-exposure comparisons, small-only versus large-only family successes were categorical **186 vs 0**, multihead **184 vs 0**, continuous **192 vs 0**, hybrid **191 vs 0**, and Transformer **0 vs 0**. The Transformer tie is a shared floor. The finding concerns these configurations and optimizer settings on supplied-depth graphs. The experiment does not estimate a universal capacity limit.

### Where the large categorical model fails

We loaded all six equal-exposure categorical checkpoints on CPU, computed the saved query/key dot products with the implemented square-root-width scaling, and scored the correct outgoing key among the actual visible rows. We supplied the true current entity independently at every hop to remove upstream trajectory errors.

| Checkpoint | Correct first edges, out of 512 | Correct true-state edges, out of 3,056 | Mean mass on correct edge | Mean mass on most likely edge |
|---|---:|---:|---:|---:|
| Small, seeds 7 / 19 / 41 | 512 / 512 / 512 | 3,056 / 3,056 / 3,056 | .994 / .994 / .993 | .994 / .994 / .993 |
| Large, seeds 7 / 19 / 41 | 396 / 348 / 348 | 2,256 / 2,256 / 2,000 | .738 / .738 / .656 | .999 / .999 / .998 |

The large models frequently put nearly all probability on an incorrect edge. Correct-state injection therefore cannot explain away their errors. The experiment leaves the cause of the sharper scores open. A useful next comparison would hold examples and initial seeds fixed, log correct-edge margins and gradient norms throughout training, and cross width with normalized query/key scores and a lower learning rate. The multihead implementation averages scores before a single softmax; its success does not demonstrate independent routing by multiple heads.

### A frozen intervention separates key magnitude from key direction

We used the archived **transfer** panel for this follow-up. For each correct current entity we ranked the same visible keys twice, first by the trained dot product, then by cosine similarity of the same projected vectors. No weight update, case selection or temperature sweep was involved. Dividing all logits for one query by a positive temperature preserves its top-ranked key. Cosine scoring can change the ranking because it also removes differences in length between candidate keys.

| Large-model seed | Correct edges, native | Correct edges, cosine | Incorrect → correct | Correct → incorrect |
|---|---:|---:|---:|---:|
| 7 | 2,252 / 3,056 | 2,544 / 3,056 | 312 | 20 |
| 19 | 2,200 / 3,056 | 2,360 / 3,056 | 188 | 28 |
| 41 | 1,940 / 3,056 | 2,324 / 3,056 | 416 | 32 |

Removing key-length differences raised pooled correct-state edge accuracy from **69.7% to 78.8%**. The small model scored **9,168/9,168** either way. This locates a specific scoring contribution at large width. Cosine still missed 1,940 large-model edges. The records reuse edges across family variants, and this intervention measures local key ranking only. It does not establish that cosine-trained models will pass full-family evaluation. [Follow-up measurements by seed](FOLLOWUP.json)

## Data, perception and learning

**Fresh data changed the small continuous model's outcome.** In the development factorial, fixed graphs plus endpoint loss yielded 0/192 families, and fresh graphs plus endpoint loss yielded 192/192. Intermediate-state supervision lifted the fixed-data score to 34/192 (23, 6, 5) and also reached 192/192 with fresh data. Categorical solved all 192 in each of the four data/objective cells. The selected recipe subsequently reached 192/192 in the small continuous scale confirmation. The four-way causal comparison itself is development evidence.

**Reader improvement is conditional on syntax and size.** The direct mention-to-mention reader recovered the required directed edges, query and answer on 125, 128 and 73 of 128 short familiar families. The shuffled-link control solved zero at every seed. On long familiar graphs the direct reader fell to 2, 62 and 6. Supplying correct links among recovered role mentions lifted those counts to 126, 128 and 12; supplying correct roles alone gave 2, 62 and 63. The bottleneck varied by seed. The learned reader solved **0/384 families on short unseen syntax and 0/384 on long unseen syntax**. It uses a public entity-name lexer, so this comparison tests mention roles and binding. Conventional byte answering also yielded zero complete families on both unseen panels under both objectives. The standalone delayed byte baseline solved zero complete twin families across seeds.

**Paired programs changed behavior, but a shortcut still beat the trained model.** On register copy/swap/conditional programs the paired arm solved 35, 31 and 41 of 128 opposite-answer families (107/384). Each of the other six data recipes solved zero families and got exactly half the individual answers right. We independently recomputed targets by backward slicing. As a post-hoc control, returning the queried register's *initial* value solved 44, 34 and 52 families (130/384). Even ignoring the instructions and returning parity of the initial register bits solved 193/384. Every twin flips one input bit and its answer, so parity always changes its prediction. A stronger test should include irrelevant single-bit edits that preserve the answer, and relevant two-bit edits that change it at constant parity.

**Paid information remains promising.** On 128 realized two-channel decisions per seed the learned policy earned mean net rewards .677, .651 and .683 versus .656, .539 and .641 for direct answering. We reconstructed each realized reward from the recorded hidden state, final choice and prices paid. Reported expected regret versus exact DP was .0154, .0059 and .0150, below the preregistered .05 threshold at all seeds. On the 79, 92 and 65 positive-value cells respectively, expected net gain over direct answering was .139, .142 and .142. A paired episode bootstrap gives realized reward improvements over direct answering of **+.021** (95% interval −.057 to +.100), **+.112** (+.030 to +.194), and **+.043** (−.028 to +.112). Each interval resamples the 128 scenarios within one seed, preserving both policies’ outcomes on each scenario; it does not measure variation across training seeds. The data support low *expected* regret more clearly than a reproducible gain in *realized* reward. This is development evidence for learning when to query with public channel statistics, a supplied Bayesian update and a MAP readout.

**Memory and control.** The isolated learned retrieval worker reported 100% on its 256 held-out four-slot bindings at each seed. The frozen-executor memory and controller crossovers did not run. The independent auxiliary stopping jobs provide training telemetry; they do not resolve Y7's stopping failure. No integrated-system or continual-retention conclusion follows from this bundle.

## Next decisive tests

1. **Scaling.** Compare 96-wide and 3,091-wide categorical models with standard versus normalized query/key scoring, and cross each with the original learning rate and one lower rate fixed in advance. Retain the same training stream within each seed. Record correct-edge rank and margins by update alongside free-running exact-family accuracy. If normalization improves edge rank alone, investigate state propagation next. If a lower rate repairs ordinary scoring, optimization becomes the leading explanation. Use untouched confirmation families after choosing the recipe on development.
2. **Reader.** On each unseen-syntax family record the first lost role or reversed link and pair it with a familiar rendering of the same graph. The two single-component oracle substitutions already show that the dominant failure differs by seed. Promote a repair only if it raises learned whole-family scores on unseen syntax across seeds.
3. **Programs.** Cross whether the output changes with whether input parity changes. Balance target orientation in all four cells. Run the pure parity and queried-register baselines before training, then compare paired versus ordinary sampling on the same families. This makes it possible to distinguish learning the operation from detecting a flipped bit.

## Reproducing the follow-up

From the repository root, run `python -m research.avendi.y8_owner_followup <path-to-AVENDI_Y8_FULL.zip>`. The script checks the owner archive digest, compares the ordered training-stream hashes, reconstructs small/large confirmation discordances, reruns the frozen edge-ranking probe and computes the paired utility intervals. It reads the archive without extracting or modifying the checkpoints. The original counts and receipt identities are in METRICS.json. The follow-up JSON lists paired cells in the order small only, large only, both, neither. [Audit script](../../../research/avendi/y8_owner_followup.py) · [Expected output](FOLLOWUP.json)

## Exact continuation

Use the original pinned Y8 notebook and attach the supplied `AVENDI_Y8_FULL.zip` as the resume archive. Also attach `AVENDI_Y7_Y4_Y5_FULL.zip` under that exact filename. This supplies the prerequisite for 57 pending IDs, including three foundation replays and their dependent confirmation, controller, memory, retention and integration jobs. Downstream development gates can still exclude a dependent experiment. The separate `AVENDI_Y4_FULL.zip` enables three optional historical byte studies; `AVENDI_Y6_FULL.zip` enables the other three historical reader studies. Y5 FULL is unnecessary. The original scale confirmations are already complete and should be reused. Freeze a new protocol and new confirmation cases for any width/optimizer repair informed by these results.
