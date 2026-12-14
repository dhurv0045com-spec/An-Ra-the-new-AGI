# V9.2 | Can a learned operation survive a change of task?

Design guide sections used here cover core, decisions, mechanism, training, transfer, measurement, confirmation and delivery. This is a public development study. The owner runs the GPU campaign. All 102 fits are required for a complete screen. No winner is promoted by this notebook.

## What the frozen models actually did

The five-seed V9.1 report found that Value gained 6.80 points of joint accuracy over Numeric while average regret rose from 3.658 to 4.543 cents. Keep that result closed. We reloaded the two S20 seed 223 checkpoints at 2,560 updates for a different question. The frozen CPU screen took 134.76 seconds with one thread. See [checkpoint and panel hashes](../../Experiment%20Result/Gauntlet/V92_FROZEN/seed223.json).

| Public instrument | Numeric | Value |
|---|---:|---:|
| Gauntlet v3 fresh pairs solved | 0/40 | 7/40 |
| Fresh mean regret | 29.05¢ | 11.15¢ |
| Action changes over 48 format variants | 34 | 12 |
| Mod13 greedy exact answers | 4/64 | 4/64 |
| Outputs equal to ANSWER:12 | 54/64 | 58/64 |

Only 3 targets were 12. The modal answer is a failure worth investigating. A better decision head can coexist with a nearly constant core decoder. This single pair cannot explain why. The eight-pair-per-stake Gauntlet fixture has only 31 distinct fresh pairs. The earlier four-pair fixture had 17. Neither serves as independent confirmation. We verified the saved action scores through GauntletBridge. To reproduce, call experiments.v92.history.screen(Path(archive), Path(output), limit=2) on the original V91 FULL. Limit 10 selects all five matched pairs.

## Decisions fixed before training

Registry and exact learning rates live in experiments/v92/plan.py. Seeds 421, 463 and 509 are paired within every comparison. FP32, two microbatches per update, gradient clipping at 1, weight decay 0.01, AdamW unless specified. Keep every seed. Report the three differences and their mean separately. Treat agreement as a reason to replicate. Do not infer generality from three seeds or count cases as model replicas.

| Track | Fits | Updates each | Evidence |
|---|---:|---:|---|
| Operators | 30 | 1,024 | All 16 inputs per word, probes at 512, 513, 640, 768 and final |
| Edit memory | 15 | 1,024 | 240 event histories per fit |
| Paid observation | 3 | 1,024 | Four policies on the same weights and 2,048 worlds |
| X9 decisions and composition S9 | 27 | 1,024 | Nine treatments, same seed panels |
| X9 decisions and composition S20 | 27 | 2,560 | Replicate directions at the larger scale and longer horizon |

Total 145,920 updates. Scale and duration change together across the last two rows. Compare treatments within each row. S9 and S20 split heads contain 8,960,520 and 19,878,344 parameters. The memory track uses S9 as a configuration name for a 48-wide reader with 18,974 parameters. Operators have 768 parameters and the observation controller has 435. These three instruments isolate computations. Their results do not establish that the X9 backbone implements them.

### 1. Separate missing information from failure to learn

Use left-to-right words. G is a permutation on 16 states. T and its rival disagree on 12 inputs, yet both square to the constant zero map. During A the hidden stream presents GG, GGG, TTT and TT. No method can distinguish the two T maps from those labels alone. Replacing TT with TG keeps length fixed. Compose the inverse of GG with GGG to obtain G, then undo G on TG to recover T. The executable certificate verifies the entire finite domain. This argument assumes deterministic maps and complete coverage.

The bound model composes row-normalized tables. The free alternative applies softmax after mixing latent logits. Both see 32 inputs per microbatch. Test the architecture by stream interaction on primitive T at update 512. Require positive interaction and better held-out ordering than free catalyst in each seed before extending the mechanism. If direct T supervision fails, inspect optimization first. If direct works and catalyst fails, sufficient information alone did not produce recovery. True prefix labels versus rolled labels test extra supervision. MuonV3 versus AdamW is a single rate comparison, not a tuned optimizer ranking.

B teaches UG, GU, UU and UGG. Measure new U at update 640 versus resetting weights and optimizer before B. Require higher U accuracy in every seed and no loss of more than one T input from 512 to 1,024. Inspect cross-task UT and TU separately in the raw predictions. A replay arm substitutes A for every fourth B microbatch, so report its 25% reduction in B examples. This design tests prior experience including optimizer state. A positive signal calls for a weights-only carryover control and fresh maps.

### 2. Decide whether to retain value supervision

Each decision microbatch contains four variable-stake offers and four composition cases. Within each seed use 192 unique parents per panel, two offers per parent, validation and confirmation grids crossed with seen and fresh stakes. The confirmation grid excludes training hundredths. Both grids are public. Score the Gauntlet v3 historical fixture separately. Compare Raw, byte-only Value with explicit fee, Numeric, Value, split CE and split Value. The split heads see the same numeric features and fixed price slope as Numeric. Buy at a nonnegative purchase logit. On decline take the best fallback. Split Value additionally regresses the net advantage and fallback utilities. It changes the target and loss weight, so isolate supervision within the split family first.

For each decline, separate loss from declining versus the best fallback and loss from choosing the wrong fallback. For purchases charge only the purchase error. Primary comparison is split Value minus Numeric on fresh confirmation. Advance only if mean regret falls by at least 0.25 cents, no seed gets worse, mean joint accuracy does not fall and mean composition drops by at most one case out of 64. Check both scales. If only purchase improves, target fallback learning next. Preserve the full cost breakdown even on failed runs.

### 3. Investigate the repeated answer

Cross ordinary versus residue-balanced training with unit versus sixfold target-digit loss under Numeric. Preserve prefix and EOS training. The balanced stream cycles through all 13 residues, rejection sampling only canonical train rows. This may change operation frequencies. Check the paired interaction on exact composition and the modal answer share. Require more correct answers and lower concentration on all seeds before testing fresh depth and symbol permutations. More diverse wrong answers alone fail. The 64 development prompts are reused deliberately for historical comparability.

### 4. Test interference and information use

The learned reader sees public key equality and age. Compare it to scrambled training keys, dense attention without equality, a fixed recency prior with equality, and uniform pooling without query. Train on 5–9 edits and seven keys, test up to 21 edits with twelve keys. Check unseen queries and irrelevant writes separately. Matching recency would support the engineered feature as a sufficient explanation. Require improvement over recency and dense on unseen queries without worse irrelevant-edit accuracy.

A separate controller estimates net gain before purchasing one noisy observation. Compare realized utility against never, always and a shuffled allocation with identical purchase count. Count corrected and spoiled decisions. Require improvement against all three in each seed. This tests allocation under known sensor reliability. It does not establish general deliberation or computational savings.

## Launch, recovery and review

1. Import notebooks/ELENDRIL_V92_KAGGLE_T4X2.ipynb into Kaggle. Enable Internet. Start without inputs. Run All disabled first. It checks the pinned source, Palantiri doctor, support and registry.
2. Owner selects T4 ×2 and sets OWNER_AUTHORIZED to True. Save Version and Run All. Each lane tests exact next-update recovery before a new arm. A failed canary blocks that lane. Stop for nonfinite updates, a mismatched runtime, worker error or insufficient disk. Budget is ten hours per invocation including 25 minutes reserved for export. Duration on T4 is unmeasured.
3. Download FINAL_STATUS.json and ELENDRIL_V92_ANALYSIS.zip. Retain ELENDRIL_V92_FULL.zip. PARTIAL requires attaching the saved FULL in a fresh session with the identical notebook. The worker alternates two local slots every 128 updates. FULL carries the latest verified active slot plus completed weights. A snapshot follows S9. Sudden loss of an unsaved Kaggle session can destroy work since the last durable export.
4. Compare hashes with FINAL_STATUS. Call experiments.v92.delivery.verify(Path(zip_path), source_sha) to replay the analysis. Start with REPORT.json paired results, then inspect receipts for each failing parent, changed action and training trajectory. Public prediction replay checks scoring. It does not regenerate predictions from weights. Replicate candidates with an independently held panel before promotion.

## Handoffs

- **Elendril** keeps the finite-map results separate from neural inheritance. Transfer a candidate into the backbone only after novel maps replicate. Legacy X7 S50 controls, full D21–D23 mechanisms and external replication remain open.
- **HEXCORE** should test whether new maps produce the same identifiability gap. A matched trajectory with optimizer state reset would separate weight transfer from momentum.
- **PALANTIRI_FEEDBACK** — gap_or_bug. The standard dispatch helper expects a different campaign interface. This runner uses IndependentWorkerScheduler, ScientificObligationLedger and real ZIP recovery. Keep tests/test_v92.py dispatch and corruption checks when adding a streaming adapter.
- **GAUNTLET_FEEDBACK** — gap_or_bug. Public parent IDs can repeat the same underlying world. Report distinct counts and retain the paired unique-world generator as a regression control. Build an independently held composition panel before drawing transfer conclusions.
