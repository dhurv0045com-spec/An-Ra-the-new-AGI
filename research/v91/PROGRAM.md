# V9.1 · Can the learner price information?

**Decision before launch, 12 December 2026.** The [V9 report](../../Experiment%20Result/V9/COMBINED_RESULTS.md) found 27.66% versus 23.13% joint confirmation accuracy. A cheap rule got 45.31%. The structured model bought only 476 of 1,920 beneficial observations. Random starting slopes and repeated contexts made it hard to explain the difference. No mechanism is promoted. **CAUSE UNRESOLVED.**

We want to distinguish three operations. Can the model choose an answer or abstention without seeing the fee? Can it estimate how much observing is worth? Can it change its purchase when the price crosses that value, without changing its belief?

For example, when P(A) is .60, correct and wrong pay ±$1 and abstention pays $0.10, answering A is worth $0.20. Perfect information is worth $1 before payment. QUERY should win at 79¢ and lose at 81¢. Getting the expensive half right by always answering earns zero joint credit. No target, analytic threshold or solver output is supplied at inference.

## Frozen design

[Machine registry](../../experiments/v91/plan.py) · [Data](../../experiments/v91/data.py) · [Readout](../../experiments/v91/model.py) · [Analysis](../../experiments/v91/analysis.py)

| Cohort | Scale | Fits | Updates per fit | Role |
|---|---|---:|---:|---|
| Bridge | S9 | 20 | 1,536 | Preserve the V9 S1 training generator and isolate initialization |
| Core | S20 | 60 | 2,560 | Twelve treatments on the same rich stream |
| Frozen evaluation | S20 | 25 reloads | 0 | Five fixed treatments, five seeds each |
| Additional replications | S20 | 3 × 10 | 8,192 | Fresh paired seeds, independent of core scores, as time and disk allow |

Five first-stage seeds are 223, 251, 277, 307 and 347. Add 1,000 times the replication block number for each new block. All fits start fresh. No V9 weights, old confirmation rows, or exposed winners become V9.1 nominees. The bridge isolates the legacy schedule. S20 is the main experiment regardless of S9 rank. Different schedules preclude a size-only comparison. This deliberately replaces adaptive winner selection with a fixed S20 question and separate replication budget.

Two microbatches each contain four decision and four language examples. AdamW uses 0.0001 learning rate, .01 decay, gradient norm clipping at one, FP16 AMP on CUDA and retry on overflow. Equal successful updates and exposure hashes are required within a seed and cohort. There are 184,320 required updates (2,949,120 presentations) and up to 430,080 overall (6,881,280 presentations). Repeated matched exposures are not unique examples. Save validation at 96, 192, 384, 768, 1,536, 2,560, 4,096, 6,144 and 8,192 where reached. Compare curves and training seconds separately. Holdout access occurs only after all 80 required receipts.

### Competing mechanisms

* **Bridge** compares four free price coefficients with random initialization, the same coefficients initialized to [−ln 2, 0, 0, 0], a fixed vector at those values and a single trainable negative QUERY slope. Inspect changes in all four slopes. If matching closes the gap, discount the constraint story. A remaining advantage needs replication against optimizer and regularization alternatives.
* **S20 pricing controls** are raw byte input, matched free, full constrained, deliberately broken fractional cents and fixed. The structured heads mask the rendered fee from the byte core. The numeric residual separately receives canonical P(A), reward magnitude and outside reward from a public parser. It is a two-hidden-layer SiLU network with a zero-initialized final projection. No arithmetic value feature enters the model. Masking, parsing and applying the fixed fee are engineered.
* **Margin controls** compare full CE to CE plus a .25 hinge against the paired answer on crossing examples, a detached multiplier with the same scalar loss at identical logits, and a cycled non-gold competitor. A gain over plain CE alone is insufficient. Loss matching does not ensure gradient norm matching.
* **Value supervision** compares the fixed byte head and the numeric head with and without supervised values for all four decisions before fees. In training only, the target in dollars is [reward, outside, (2p−1)reward, −(2p−1)reward]. Add four times Smooth L1 with beta .2 on pre-fee scores divided by ln 2. The sham rolls value targets by two rows, swapping the two pairs while keeping CE labels intact. The primary comparison is **value minus numeric**, identical architecture and starting function. The sham tests misalignment, which can itself hurt performance. The byte-value comparison tests whether explicit numeric access adds anything. Muting the residual at inference tests reliance, with distribution shift as a caveat.

### Independent measurement

Training distances from .50 in basis points have residues 0, 1 or 2 modulo five. Validation uses 3 and confirmation 4. Complement and symbol renaming cannot cross the primary split. V9 S1 bridge priors are multiples of 100 basis points. The richer training stream uses prizes of 80, 120, 180 and 250 cents, and outside payments independently sampled from 6–48 cents. Evaluation adds 65, 145, 210 and 320 cents. Report seen and novel stakes separately. Families are balanced by construction, so deployment prevalence cannot be estimated here.

Each panel has four strata, QUERY/answer, answer/abstain, QUERY/abstain and two dominated fees. Purchase-crossing offers mix random and near-boundary fees. Ties are excluded. A distinct generator computes integer labels, then the [GAUNTLET Bellman solver adapter](../../experiments/v9/scoring.py) independently solves public prompts. There are 48 pairs per family on validation and 192 on confirmation. Each world counts only once per panel. A pair passes only if both decisions are correct.

* Retain all four logits. Report purchase accuracy, zero-fee best fallback, joint correctness, action recall, expected regret in cents and family scores. Replace just the purchase or just the fallback with its exact counterpart in analysis. Treat the resulting scores as diagnostic ceilings. The price grid has 16 worlds × 25 fees. A missing or nonmonotone switch incurs the entire span. Compare surrounding margins, price-unit changes, A/B relabeling with output remapping, decimal padding and equivalent complements.
* Keep the fee-below-prize then majority, always-majority and always-abstain references. The engineered Bellman policy provides a correctness ceiling. These tests evaluate an initial decision under assumed perfect continuation. They cannot establish learned observation incorporation or adaptive stopping.
* The rich stream also includes three Mod13 tasks of depths 1–5 and one randomly coded parity demonstration task per microbatch. Use the historical greedy 64-case composition panel as a regression guard. It is a shared validation panel. It cannot establish continual retention. Probe 64 unseen three-digit queries under both symbol maps with 0, 4 and 8 examples. A matched shuffle corrupts half of each class. Require clean gains over shuffle and zero context under both codes. Separate familiar and unseen output letters. The metric is unrestricted next-byte accuracy. A parity rule is supplied by the task family. This measures local code adaptation, not arbitrary rule discovery.

### Evidence rule

Use the paired 10,000-draw crossed bootstrap over seeds and family-stratified parents. Preserve gains, losses, per-seed and family performance, and leave-one-seed-out effects. Only the primary is confirmatory. Other contrasts are diagnostics without a multiple-testing claim. Replication contrasts appear only for complete five-seed blocks. Long-run curves use validation only. Do not pool unequal horizons.

For review eligibility require ≥60% joint and ≥10 percentage points over numeric in at least four of five seeds, no pooled family below 50%, positive lower joint 95% bounds against numeric, sham and fee heuristic, lower regret than numeric and heuristic, no more than two points of composition or ABSTAIN recall loss versus numeric, and better joint results than the muted model. No automatic promotion. If value and numeric tie but both beat byte controls, test representation next. If oracle purchase substitution rescues the bulk of errors, investigate calibration. If the alternative action is wrong even without price, investigate contextual inference. If all fail, inspect raw margins and learning curves before scaling. Five seeds and a public procedural holdout leave substantial uncertainty. Independent custody, new task families and external reproduction remain necessary.
