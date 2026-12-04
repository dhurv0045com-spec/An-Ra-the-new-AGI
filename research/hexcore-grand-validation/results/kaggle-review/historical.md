# Historical and graft results

The X6 graft cleared the initial three-point development margin against each registered control. All four X6 arms share one training seed. The Point-7 combined intervention produced a depth-10 gain concentrated in one seed. The pinned X2 evaluator read an absent result field and assigned zero to every episode. Replaying its saved first actions recovered 30/40 for P and 29/40 for R.

## B · X2 pointer and relational architectures

Both architectures completed 2,368 updates with seed 7. The archive contains 40 development predictions per architecture, all in canonical fact and header styles. The panel comprises 16 selective-edit and 24 costly-decision episodes with depths one or two. Its coverage falls short of the registered 384 worlds with six linked presentations. The separate five-hop result retains aggregate counts only.

| Metric | P | R |
|---|---:|---:|
| Receipt accuracy, 40-row panel | 0/40 | 0/40 |
| First operation and argument match the oracle | 40/40 | 39/40 |
| Pinned verifier accepts the saved one-action sequence | 30/40 | 29/40 |
| Selective-edit, one-action verifier | 16/16 | 15/16 |
| Costly decisions, one-action verifier | 14/24 | 14/24 |

At pinned commit `07a3a189b6fb2a7f119aefe9e5d0c65cb37ce9fd`, `experiments/x2/lineage_runner.py:533` reads `res.get("exact", False)`. Both branches of `X2EnvironmentKernel.verify` return `correct` in `experiments/x2/tasks.py`. We regenerated the production development worlds with seed 7, matched all 80 archived observation IDs and oracle actions, and passed each saved action through the pinned verifier. A correct opening QUERY or RETRIEVE can still require another action before the episode succeeds. The ledger permits single-action rescoring only. [Per-episode evidence](b_x2_episode_rescore.csv)

The receipt’s five-hop 0/320 uses the same broken reader. Recover that endpoint by replaying the frozen checkpoints on the recorded five-hop generator with both predictions and verifier outputs saved. The P/R branch also needs its intended linked-view generator and subsequent registered seeds before comparison with the historical run-3 means of 62.02% and 61.65%.

## D · Point-7 intervention

All four arms reran the same five matched seeds. Each uses the derived historical recipe with the operator-inertia gradient penalty coefficient set to zero. The anchor condition replaces eight of 40 one-step rows with explicit identity examples. The varied condition relocates noise tokens while preserving operation order. Each arm ships its runnable JS recipe and numerical result.

| Intervention | Depth 2 accuracy | Depth 10 accuracy | Mean LM perplexity |
|---|---:|---:|---:|
| Fixed placement | 41.25% | 35.75% | 1.4184 |
| Varied placement | 37.81% | 35.75% | 1.4184 |
| Identity anchors | 53.13% | 35.75% | 1.4184 |
| Both | 47.19% | 50.00% | 1.4184 |

At depth 10 the combined intervention gained 14.25 percentage points over fixed placement. The five paired differences were +16.25, −2.50, −1.25, −6.25 and +65.00 points. Removing seed 4 reduces the mean difference to +1.56 points. Only seed 4 reached 100%, and the combined-arm mean missed the registered 80% target. Preserve the seed-4 recipe for diagnosis and replicate the interaction on new matched seeds before treating witness placement as a reliable cause of extrapolation. [Five-seed measurements](d_point7_per_seed.csv)

## E · X6 grounded generation

Each registered S20 arm ran 1,024 scheduled updates. The receipts record 1,022 successful updates per arm and the same realized exposure digest. Their native order seed is 2007, while the outer registry ID encodes 1007. The evaluated unit is a semantic group requiring exact generated answers on four linked presentations. Each final development panel has 352 groups across 22 families and 1,408 marginal predictions.

| Arm | Four-view groups correct | Marginal accuracy | Strict grammar | Supported episode successes | Bellman regret |
|---|---:|---:|---:|---:|---:|
| Parent | 189/352 (53.69%) | 62.43% | 100.00% | 1/8 | 0.8750 |
| Graft | 206/352 (58.52%) | 65.98% | 99.86% | 2/8 | 0.6875 |
| Sham | 160/352 (45.45%) | 58.95% | 100.00% | 1/8 | 0.8750 |
| Dense | 162/352 (46.02%) | 61.65% | 100.00% | 2/8 | 0.6250 |

The graft gained 17 groups over the parent (+4.83 points), 46 over sham (+13.07) and 44 over dense (+12.50). Graft and sham contain 20,446,741 parameters and dense contains 20,446,536. The parent receipt leaves parameter count empty. Graft’s largest parent-relative gains were X10 (+5/16) and X12 (+4/16). Eight of the ten C-family graft scores were 0/16. Supported terminal performance ties dense, which also achieved lower regret. Development receipt field `retrieval_score` aliases supported terminal accuracy, so the 2/8 figure cannot establish retrieval accuracy across all cases. [Arm metrics](e_x6_arms.csv) · [All 22 families](e_x6_family.csv)

Rankings changed during fitting. At 256 updates the graft’s joint score trailed the parent (42.33% versus 43.18%). At 512 updates it trailed sham (51.99% versus 53.98%). The shared exposure and matched sham strengthen the case for replication. Only independent training seeds can establish stability across initialization, and a frozen donor-off contrast is necessary to attribute success to the transferred computation. Prioritize the full quartet at seeds 19 and 41, then apply the locked confirm/transfer procedure if the development margin survives. Include distinct renderers on each split, actual retrieval cases and public-language perplexity. [Milestone curves](e_x6_milestones.csv)

## Archive evidence and scope

We read B, D and E members directly from `HEXCORE_CAMPAIGN_FULL.zip`. All ten archived arm directories in this review have a complete receipt, an empty worker log and no failure marker. B contains raw 40-row episode ledgers and checkpoint directories. D contains per-seed results and exact generated recipes. E contains native job receipts, custody checkpoints and inference leaves. Its member list lacks generated per-case predictions and sealed split results. The tabular evidence files identify the exact source members. No retraining was performed.
