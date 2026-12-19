# Hexcore Kaggle results and branch handoff

[Follow-up public execution audit and Magneto plan](../../../magneto-validation/README.md)

**Decision.** Keep the public verifier as an experimental component and advance the X6 graft to matched-seed replication. The evidence does not support adopting native QIOS as a long-composition improvement, attributing retained skills to DSR, or promoting any candidate as confirmed. A historical evaluation defect also changes the interpretation of the X2 zero scores.

The full campaign ended **PARTIAL**. The follow-up reached a valid **NO_NOMINATED_CANDIDATE** decision. These are different outcomes. The first left planned comparisons outstanding. In the second, all three scaling gates failed and the common retention parent never acquired sufficient competence to enter adaptation. An empty confirmation cohort was the expected consequence.

## Findings by experiment

| Question | Observed evidence | Decision for downstream branches |
|---|---|---|
| Can the native system learn long blind composition? | After adaptation, all six native automata arms scored 5.37–6.64% on the two-renderer L32 conjunction. QIOS and residual returned one answer throughout this panel. All six acquisition parents scored below 7% on the old-skill measure. | Fix acquisition and test whether public evidence changes the answer before interpreting forgetting, transfer or scale. [Native results](native.md) |
| Does increasing scale help QIOS? | Three-seed mean QIOS minus RoPE conjunction gains were +1.23, +0.37 and +1.55 percentage points at S3, S9 and S20. The registered primary margin was +3 points. No scale passed the sample-efficiency alternative or the full set of safeguards. | Preserve the three-seed curves and matched RoPE comparators. Do not select the favorable S20 seed-7 difference in isolation. [Scaling table](scaling.csv) · [Development review](development.md) |
| Does DSR preserve skills? | All eight original retention arms stopped at the parent gate. In the follow-up all nine DSR, finetune and fixed-null comparisons across three seeds stopped there. Parent old-skill competence was 5.99–6.54% against an 85% minimum. | Retention efficacy is unresolved. Keep the shared parent checkpoint and competence gate. A post-adaptation comparison needs a competent parent. [Retention evidence](retention.csv) |
| Which components affect native answers? | Public verification raised raw accuracy from 6.84% to 15.61%. A shifted-mask sham scored 5.68%. Uniformly random rankings using the same verifier have expected accuracy 14.82%. Disabling state transport changed zero of 6,144 QIOS top-answer predictions. | Retain the sham and analytic random-ranking control. Measure output-logit changes as well as top answers before claiming a transport effect. [Paired mechanism review](mechanisms.md) |
| Does alignment improve reasoning? | The auxiliary alignment loss raised the QIOS representation margin by about 0.29, with only +0.13 percentage points on renderer-conjoined accuracy. The architecture-by-alignment interaction was +0.26 points, with a paired bootstrap interval spanning zero. | Use similarity as a diagnostic. Base adoption on paired task accuracy and replication across training seeds. [Fit and intervention contrasts](mechanism_contrasts.csv) |
| Do native switches or optimizers improve L32? | The F factorial gave +0.24 points for mandatory transport, −1.22 for twin querying and +0.59 for structural initialization. AdamW had the best register-task L32 conjunction and lowest perplexity of three optimizers at seed 7. | Keep AdamW as a comparator. Treat factorial and optimizer differences as single-seed development estimates. [All seven factorial effects and optimizer results](native.md) |
| What happened on X2 and Point-7? | The X2 scorer silently defaulted an absent field to false. Replaying the saved actions gives P 30/40 and R 29/40 on the recoverable single-action panel. For Point-7, combined placement scored 50.00% at depth 10 versus 35.75% for fixed placement. The gain falls to +1.56 points when seed 4 is omitted. | Correct the X2 scorer and regenerate the missing registered panels. Use seed 4 to diagnose Point-7's sensitivity. [Historical analysis](historical.md) |
| Does the X6 graft warrant more work? | On one development seed, the graft solved 206/352 four-view groups, versus 189 parent, 160 sham and 162 dense. On supported terminal success the graft tied dense at 2/8. Graft regret was 0.6875 versus 0.625 for dense. | Replicate all four arms on fresh matched seeds and archive case-level predictions before merging the graft. [Arm, family and milestone review](historical.md) |

## What actually ran

| Main campaign group | Complete | Parent gated | Pending | Conditional |
|---|---:|---:|---:|---:|
| G — native acquisition/adaptation | 6 | 0 | 0 | 48 |
| S — native scale | 6 | 0 | 0 | 48 |
| F — factorial | 8 | 0 | 0 | 16 |
| R — retention | 0 | 8 | 0 | 64 |
| D — Point-7 | 4 | 0 | 0 | 0 |
| O — optimizer | 3 | 0 | 0 | 6 |
| E — X6 graft | 4 | 0 | 8 | 24 |
| B — X2 historical | 2 | 0 | 4 | 0 |
| **Total** | **33** | **8** | **12** | **206** |

The campaign ledger records 41 attempts. Completed receipts establish execution of the recorded instrument. For B in particular, the saved evaluator could complete while yielding invalid registered scores. The campaign had no locked fresh cohort. Its sealed report records insufficient evidence. The follow-up produced 12 mechanism fits and 30 development receipts covering three acquisition parents, 18 scaling fits and nine gated retention jobs. No fresh winner was eligible. The follow-up archive contains no prior-campaign sealed review. Neither archive establishes generalization beyond the evaluated synthetic families. [Registered job ledger](campaign_ledger.csv) · [Follow-up receipts](receipts.csv)

The main native final panel has 503,808 saved rows over 246 endpoints. Independent regrouping by job, family, task, depth, world, case and renderer matched every saved accuracy and conjunction. The native appendix also includes acquisition, norm-matched sham and retention gate panels. Cases, renderers and repeated views share worlds. Reusing a generator seed or the same model checkpoint does not add an independent training replication. The historical, native and verifier metrics use different experimental units and should not be pooled into a single accuracy.

## Cross-run reproducibility

The main archive identifies implementation `405191f9`. The follow-up's embedded manifest identifies `755320b6`. The former report also cites `591d3c5a` as its underlying Hexcore research revision. The run's implementation commit and the original research revision serve different provenance purposes. The pinned historical Elendril baseline is `07a3a189`.

Six of the seven overlapping seed-7 completed native jobs had byte-identical final prediction files across these archives. Those were G-QIOS, all three S-QIOS scales, and S-RoPE at S9 and S20. S-RoPE at S3 differed, including a change from 4.10% to 4.56% in the average L32 conjunction. Keep metrics attached to the run that produced them. The Kaggle mechanism result also reproduces all 6,144 **pairs** of raw renderer predictions from the earlier local three-seed run. The largest case-level alignment-margin discrepancy was below 0.0000005. This is execution reproducibility on the same seeds and cases.

## Work to hand to other branches

| Priority and owner area | Where to work | Acceptance evidence |
|---|---|---|
| 1. Historical evaluation correctness | Pinned Elendril `experiments/x2/lineage_runner.py` and `experiments/x2/tasks.py`. Use the replay script in this directory and the campaign's [historical worker](../../historical_worker.py). | Consume the actual verification field, fail on schema mismatch, and add a fixture that includes both a correct and an incorrect action. Reproduce all 80 saved actions, then export every six-view and five-hop decision with its gold answer and terminal state. |
| 2. Native acquisition and answer collapse | [Public task generator](../../public_machine.py), [training and evaluation](../../learner.py), [model answer path](../../models.py). Start with the last-token representation and the retention/readout layer used by the fitted arm. | Establish a public-oracle and constant-answer reference on matched worlds. Record task loss separately from LM loss, token-choice concentration and gradients reaching the answer and transport paths. Demonstrate correct changes on distinguishing witness pairs, then meet the registered old-skill gate before retention. |
| 3. Verifier and transport attribution | [Mechanism experiment](../../mechanism_followup.py) and [model interventions](../../models.py). | Preserve the raw, shifted-mask and random-ranking comparisons at the same candidate budget. Report coverage, top-four recall and errors on unresolved cases. Inspect logit margins and target ranks under transport-off, with a control intervention that demonstrably changes predictions. |
| 4. Graft replication | [Historical worker](../../historical_worker.py), [Elendril bridge](../../elendril_bridge.py) and [frozen review](../../causal_followup.py). | Match parent, dense, sham and graft by seed and data order. Persist per-group generated outputs, donor-off changes, retrieval, supported terminal outcomes, regret and perplexity. Apply the frozen decision to untouched splits after replication. |
| 5. Scaling and retention decisions | [Promotion analysis](../../promotion_followup.py), [scientific worker](../../scientific_worker.py) and [candidate lock](../../followup.py). | Preserve both renderer outcomes, per-skill noninferiority and signed paired effects. Log baseline competence and first threshold crossings. For retention, verify identical parent content hashes across arms. Keep an explicit gated status when training cannot test the hypothesis. |
| 6. Campaign execution and storage | [Scheduler](../../full_campaign.py), [registry](../../register.py) and [reporter](../../reporting.py). | Export attempted, eligible, gated, pending and conditional rows separately. Persist score components, clocks, environment versions and comparator IDs. Make reanalysis possible from prediction rows, and reserve checkpoints for replay and future training. |

## Evidence and reproduction

Both original ZIP files were fully extracted, including every checkpoint and the follow-up's notebook, source tree and execution outputs. The file inventory records the original path, uncompressed size and SHA-256 of all **984 files**. The campaign's internal manifest and checksum list matched all 461 and 460 declared members respectively. All 255 follow-up source objects matched their embedded SHA-256 values. The supplied files did not include a separately delivered campaign checksum sidecar. The computed archive fingerprints support repeatability and internal consistency, rather than external attestation. [Archive fingerprints](integrity.json) · [Full file inventory](file_inventory.csv)

The branch includes **574 byte-recoverable scientific evidence files**. These cover campaign non-weight files and follow-up results, including raw predictions, learning curves, trajectories, receipts, original reports, mechanism observations, sealed decisions and the embedded source manifest. Common prediction inputs are stored once and recombined with per-file answer streams. Verification reconstructs every scientific file against the original ZIP inventory. The remaining original files are checkpoint binaries, duplicate source or runtime material, or notebook presentation artifacts. Large weights remain in the supplied ZIPs. To recover a weight, use its exact member path and hash from the inventory. All 70 native latest/acquired pointers were resolved to their content-addressed objects. [Portable evidence index](evidence/index.json) · [Prediction reconstruction map](evidence/predictions/map.json) · [Native checkpoint lineage](checkpoint_lineage.csv)

From this directory, Python 3.11+ can validate and restore the portable evidence without training or loading checkpoint objects:

```sh
python restore_evidence.py
python restore_evidence.py --output ./restored
python native_analysis.py ./restored/campaign .
```

To reproduce the full original extraction separately, use `python extract_results.py HEXCORE_CAMPAIGN_FULL.zip hexcore_results.zip EXTRACTED REVIEW`. For the corrected historical replay use `review_historical.py --archive HEXCORE_CAMPAIGN_FULL.zip --source PINNED_ELENDRIL_ROOT --output REVIEW`. To reconstruct the follow-up development rescore, run `python rescore_development.py --archive hexcore_results.zip --output-dir CHECK` and compare the generated scaling and retention tables. The detailed appendices give group-level interpretations and links to case-, seed- and world-level tables. [Native](native.md) · [Scaling and retention](development.md) · [Mechanisms](mechanisms.md) · [Historical and graft](historical.md)
