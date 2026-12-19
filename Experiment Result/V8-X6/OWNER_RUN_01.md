# ELENDRIL V8-X6 | Owner run 01 | 29 November 2026

**91 of 91 jobs completed. Keep the broad-coverage training recipe as the next baseline. Hold promotion of the graft and pair-margin objective.** A saved-model intervention and a gradient test identified two concrete implementation defects. Neither requires another Kaggle campaign to reproduce.

## What actually ran

The 6,855,626,681-byte FULL archive came from source `e21481ee1e11e1d2c4c97f2efe246efa8c5dee93`. Its SHA-256 is `bc692c499af804c20a1f6b04f95af939df02a00457b432422775b93bdda03571`. All 194 manifest entries matched their sizes and streamed digests. All 91 per-job receipts matched the aggregate, specification hashes, planned step counts and archived leaf digests. Recomputing the mean of each job's binary group outcomes recovered its development joint score. All 31 recorded inheritance links matched the named parent's custody digest. Exactly 11 registered models received sealed scores.

| Stage | Executed | What the evidence covers |
|---|---:|---|
| S0 | 0 X5 donors | The archive records SKIPPED_NO_X5_ARCHIVE. All observed inheritance came from X6. |
| S1 | 14 | Coverage by freshness, three seeds, two additional device-swap runs |
| S2 | 21 | Four horizon continuations, five twin-edit arms, six B2 fits and six B3 fits |
| S3 | 45 | Three seeds each for three C0 references, five C1 arms and seven C2 arms |
| S4 | 11 | Three matched-seed D1 arms and two active-only D2 continuations |

There were 95,196 successful optimizer updates and 36 AMP skips across 95,232 attempted steps. The receipts total 8.27 worker-hours, with 47 jobs on cuda:0 and 44 on cuda:1. This sum excludes orchestration overhead and is not elapsed session time. The ZIP preserves 91 inference leaves. Optimizer and scaler state are stripped from those files. They support frozen replay and weight initialization. Exact interrupted-training recovery from this ZIP alone remains unavailable.

## B1 and the X5 repairs

The primary development unit is a parent world plus a semantic edit. Success requires a correct first action on both worlds under each of two renderings. Each fit scored 352 parents, 16 per family. X5 scored four per family. The X6 qualification receipt reports zero oracle disagreements on its 352 cases and zero observed prompt or structural overlaps on its split audit samples. The mean S1 renderer gap was -0.14 percentage points. These are bounded checks on these panels. The X5 and X6 score levels come from different instruments.

| Broad minus narrow joint success, averaged over sampling regimes | Seed 7 | Seed 19 | Seed 41 | Mean |
|---|---:|---:|---:|---:|
| Percentage points | +18.89 | +20.74 | +21.02 | **+20.22** |

Fresh sampling's mean main effect was +1.66 points. The seed-7 broad-fresh versus narrow-repeated comparison flipped 77 parents to joint success and lost four. The archive's McNemar p-value refers to that one seed's paired parent outcomes. It does not quantify uncertainty across training seeds. Broad-fresh still scored zero joint successes across all three seeds on eight of the ten C families, including novel operator induction, rule composition and hierarchical ListOps. Success concentrated on the X families and the C graph and memory families. Coverage improved performance on the tested distribution while leaving major capabilities unacquired.

## What the downstream stages taught us

* **B1-MH.** At 1,024 / 2,048 / 4,096 cumulative attempted updates, seed-7 broad-fresh joint success was 42.9 / 52.6 / 55.1%. Broad-repeated went 43.5 / 38.9 / 36.1%. This is the strongest reason to test fresh sampling over longer horizons. Seeds 19 and 41 have yet to replicate the divergence.
* **B-TWINS.** A through E scored 35.8 / 42.3 / 24.7 / 36.4 / 47.2% at seed 7. D and E train on five families, A through C on 22. Between-set differences mix edit type and family exposure.
* **B2 and B3.** ExactCF and ECCO averaged 44.0% and 47.7%. ECCO beat ExactCF on only one of three seeds. PairMargin scored 54.5% on seed 7. Its numerical lead cannot establish its proposed mechanism given the gradient defect below. GrammarCE returns the same loss as PureCE. StepUtility upweights tool/abstain rows by two, without a per-action Bellman utility target. PersistMem scored 0% joint in S2 and C-MEM averaged 2.2% in S3. Its schedule places related cases consecutively while its loss carries state from the first half of the batch to the second. Episode-aligned correction and retention need a separate test.
* **C0 / C1 / C2.** Base / P-Ref / R-Ref averaged 39.8 / 49.4 / 44.9% development joint success. R-Ref used a different objective. REL and its sham were virtually tied (48.8 / 48.7%). OP and its dense control scored 48.5 / 46.6%. CE trailed its sham (44.3 / 48.7%). These are discovery comparisons. No sealed replication of those individual contrasts was exported.
* **D1 and D2.** See the sealed results below. The two D2 fits use different child seeds but share the exact seed-7 C-TRANSPORT parent. Neither has a matched new-seed sham or equal-cost arm. The mode-1 induction probe scored zero for all 11 fits and comprises only two cases. The five-mode field actually contains four measurements. The transport diagnostic changes the public input and compares decoded text without intervening on an internal representation.

| S4 arm | Seeds | Sealed joint | OOD joint |
|---|---|---:|---:|
| D1 graft | 7, 19, 41 | 36.93% | 16.10% |
| D1 sham | 7, 19, 41 | 36.65% | 7.10% |
| D1 equal-cost reference | 7, 19, 41 | 36.08% | 14.87% |
| D2 graft | 101 | 19.03% | 11.93% |
| D2 graft | 202 | 25.00% | 33.52% |

D1 graft beat sham on OOD at all three seeds, but its mean advantage over the equal-cost reference was 1.23 points and reversed sign at seed 41. Confirmation uses renderer pair (2,2) and OOD uses (3,3). Each sealed joint score therefore checks both worlds in one renderer. The development endpoint additionally requires agreement across two distinct renderers.

## Two direct implementation tests

1. **Graft output path.** Loaded the archived S20 D1 active seed-7 leaf on CPU in evaluation mode. On the first four cases from `build_x6_split(split="dev", per_family=1)`, encoded each prompt with suffix `ANSWER:1`, used identical tokens and masks in both passes, zeroed only `donor_proj.weight` and restored it between cases. Maximum absolute action-logit changes were 0.00542 to 0.00549. Maximum absolute changes to the entire unified byte log-probability tensor were exactly zero on all four. In `experiments/x6/models.py`, the graft adjusts action_logits after the backbone constructs log_p_unified. The byte losses and inherited X4 generator read the latter. This establishes a disconnected output path. The cause of the measured between-fit OOD difference remains **UNRESOLVED**.
2. **Counterfactual loss.** On a tiny R-Ref at seed 7, passed two prompts VALUE=A and VALUE=B with respective targets ANSWER:A and ANSWER:B through the production packer and B3.1 loss. One counterfactual pair was recognized. Both packed spans were (9,18). The auxiliary loss was 0.10000000149 and the maximum absolute gradient from that term over all participating parameters was zero. In `objectives.py`, _seq_ll uses the partner's span coordinates but takes token IDs from the original row. For aligned equal-length spans, self and swapped scores are identical by construction. For different spans it may score unrelated positions. This defect affects the shared pair-margin term across several objectives. Ordinary byte CE can still train those models.

## Decision and next execution

1. **First repair the byte path and the swapped-target scorer.** Route the graft contribution into the normalized next-byte distribution used in both training and generation. Teacher-force each full candidate on each prompt using its own prefix and mask. Add regression fixtures for equal and unequal lengths, gradient to the intended weights, sign reversal when labels swap, and an exact zero-effect disabled-path control. Run the same interventions on an archived leaf before training. Keep the original evaluation and weight identities versioned.
2. **Separate the treatment from the training recipe.** Hold parent digest, prompt sequence, renderer balance, optimizer policy and update count fixed across active, sham and equal-cost arms within seed. Run a new-seed matched comparison only after the repaired terms pass. Add both sham and reference on the D2 seeds. Report paired effects per seed, per family and on fresh confirmation parents with two distinct renderings. Retain failures and terminal tool trajectories.
3. **Use the low-risk scientific result now.** Test broad-fresh versus broad-repeated through 4,096 steps on seeds 19 and 41 from their S1 parents. Exact continuation requires recovery of the original optimizer-bearing custody checkpoints. If only leaves survive, label a new matched optimizer-restart comparison explicitly. Prioritize novel-rule and compositional families and distinguish initial action from successful terminal resolution.
4. **Repair progression and custody before a full relaunch.** S2 accepts a nonempty set of finite S1 receipts, S3 and S4 accept any finite preceding receipt, and the S3 selection records PairMargin while the S3 job specifications retain fixed objectives. Require the registered comparator cohort, validate mechanism-specific gates, and bind the chosen recipe into each dependent spec and digest. Preserve independently eligible jobs. Package resumable parent state and verify a restore with one subsequent update. Archive per-world public predictions so an independent scorer can regenerate the scientific results. This run's aggregate score reconstruction and small frozen probe do not constitute a replay of all 91 models.

[Curated per-job scores, lineage and probe measurements](OWNER_RUN_01_METRICS.json) · [Pinned X6 implementation](https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI/tree/e21481ee1e11e1d2c4c97f2efe246efa8c5dee93/experiments/x6) · [Previous X5 owner audit](../V8-X5/OWNER_RUN_01.md)
