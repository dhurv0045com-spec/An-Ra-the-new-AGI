# V9.3 | Does a learned operation travel?

[Prior evidence](../../Experiment%20Result/V9.2/REPORT.md) · [Registry](../../experiments/v93/plan.py) · [Scoring](../../experiments/v93/analysis.py) · [Palantiri feedback](PALANTIRI_FEEDBACK.md)

V9.2 left two competing explanations. A finite operator model could compose because its wiring enforced state transitions. An S20 transformer might instead memorize whole sequences. The decisive case is a student that fits the examples, sees no direct U labels, and can use U with T in a combination it never practiced.

## 1. Run once, resume as needed

Use the released ELENDRIL_V93_KAGGLE_T4X2.ipynb with Internet on and a private Kaggle input. Attach either the original V9.2 saved output containing ELENDRIL_V92_FULL.zip or ELENDRIL_V93_PARENTS.zip. Expanded parents work if weights/ is preserved. Rebuild the smaller file with `python -m experiments.v93.parents ELENDRIL_V92_FULL.zip ELENDRIL_V93_PARENTS.zip`.

Run All with OWNER_AUTHORIZED false to check source, registry, panels and all 15 hashes. Then select T4 x2, set it true and Run All from the top. Only the owner starts training. No paid or local campaign. No duration guarantee. A session budgets 600 minutes including a 25-minute delivery reserve. Each worker checks exact next-update recovery per training variant before its first fit. Frozen jobs check prediction replay.

Keep V93/FINAL_STATUS.json and both ZIPs in saved output. For PARTIAL, attach the saved output with intact ELENDRIL_V93_FULL.zip alongside parents and rerun the identical notebook. Resolve failures listed in the receipt. An ANALYSIS archive alone cannot restore. Keep the same Torch, CUDA and device type. Working checkpoints are session-local until saved. A hard runtime eviction can lose work after the last retrieved archive.

## 2. Fixed scope

| Track | Jobs | Updates each | Source |
|---|---:|---:|---|
| Frozen price calibration | 12 | 0 | Four V9.2 S20 parents per seed |
| S20 operator transfer | 33 | 1,536 | V9.2 Value, two arms also use a frozen finite teacher |
| S20 mixed tasks | 24 | 2,560 | Four variants × two objectives, fresh |
| S50 mixed tasks | 18 | 2,560 | Three variants × two objectives, fresh |

87 jobs, 75 fits, 158,208 updates. Seeds 601, 617, 643 inherit 421, 463, 509 respectively. No optimizer is imported from V9.2. The two mixed-task scales start fresh to prevent a head start at S20. Keep all arms regardless of early scores. Two microbatches per update, FP32, AdamW 0.0001, decay 0.01, clip 1. Transfer uses 16 examples per microbatch. Mixed training uses four decisions and four compositions per microbatch.

## 3. Diagnose the missed purchases

Split Value bought information on only 27/288 optimal cases in V9.2. Freeze it alongside shared Value, Raw and Numeric. Choose one Split purchase cutoff minimizing calibration regret across four fee multipliers (0.5, 1, 1.5, 2) at 125 and 225 cents. Evaluate separately at 400 cents on 128 paired worlds per seed, same fee grid. Hold fallback logits fixed. Reject ties in the optimal action.

Read change_regret_cents at 1× first. Lower regret and higher query recall on all three seeds support a useful threshold repair. Check both directions of price shift and compare to unchanged Value. If purchase regret falls while fallback regret rises, inspect the fallback decisions before changing the purchase head. Calibration cannot establish why the logits arose.

## 4. Separate learning from memorization

Each S20 student sees a seed-specific relabeling of 16 states and uses a new 16-class head on the trainable Value core. Inputs contain only the starting state and operation symbols. Operations apply left to right. All states are probed. Novelty concerns operation sequences, not unseen states.

Phase A uses GG, GGG, TTT and a fourth word. Hidden adds TT, which leaves a rival T indistinguishable. Catalyst adds TG, which separates them. Direct adds T. At update 768 inspect shared training fit, G and accuracy on the 12 states where T differs from its rival. Direct is a supervised positive control. If even Direct fails, investigate fitting or encoding before interpreting transfer.

Phase B uses UG, GU, UU and UGG. Measure at updates 769, 960, 1152 and 1536. Check b_fit alongside U alone and unseen UT, TU, UGT and TGU. The two long words are extra stress tests. High b_fit with weak U suggests sequence-specific fitting. High U with weak cross_task isolates a composition gap. Overall accuracy mixes trained and new words and is descriptive only.

## 5. Eleven transfer conditions

- Compare weights_only with reset on early_U at 960 and its change since 768. Both clear Adam moments. Reset restores the original Value and initial head. Compare catalyst with weights_only to isolate optimizer carryover.
- Compare correct A prefix labels against rotated examples and batch label histograms. This controls extra supervision and label frequencies. Prefix T accuracy is directly supervised.
- Compare donor against shifted donor_sham, hard prefix and catalyst. Only A uses the V9.2 bound_prefix teacher's G/T distributions, aligned to displayed states. No teacher is queried at inference. A sham loss can actively hurt, so beating sham alone is insufficient.
- Replay replaces one in four B microbatches with A. Read retained_T and pre/post Gauntlet decision regret alongside U. Replay has fewer B examples under the same update budget.

Require consistent early gains across seeds and improvement on unseen cross-task sequences before requesting confirmation. Report final T and decision damage even when transfer succeeds. An improved student can still rely on a different internal mechanism from the teacher.

## 6. Which design benefits from scale?

Rank original V9.2 S20 decision designs by fresh regret. Value (15.04 cents) uses numerical features, explicit price subtraction and utility targets. Raw (16.11) sees unmasked bytes. Byte Value (18.46) uses utility targets and explicit price subtraction without the numeric residual. These are distinct interfaces on one transformer family. Numeric remains an S20 control. S50 has 49,772,232 parameters for Value and 49,767,556 for each other variant.

Cross ordinary training with balanced Mod13 answers plus sixfold target digit weight. Match operation sequences and decision inputs. Starting residues differ by design. The bundle tests portability of the V9.2 intervention. It cannot attribute a gain to either component individually.

## 7. Score the tradeoff

Use 192 new paired decisions per seed. For composition take all 11 and 45 available held-out cases at depths one and two after exclusions, then 128 each at depths three through five. The primary score averages five depth accuracies equally. Also inspect micro accuracy, valid answer syntax, predicted concentration and gold concentration. Short-depth cases recur across seeds. Keep the old public Gauntlet decision panel as a regression check.

Compare each combination to its own baseline and S50 against S20 with identical exposure. This is not compute matching. Prioritize a design for independent replication only if composition improves on every seed, average regret does not rise and joint accuracy does not fall. Show cost, conflicting endpoints and per-seed differences. No scale or architecture promotion follows from this screen.

## 8. Evidence and recovery

REPORT.json contains raw per-run scores and paired differences. Summaries require all three seeds and include leave-one-out means. Three seeds are insufficient for precision claims. Inspect receipts for prompts, logits or discrete predictions, training history and probes. Replay checks recorded outputs against regenerated targets. It does not regenerate neural inference. All panels are development evidence. CAUSE UNRESOLVED.

The worker alternates verified checkpoint slots every 128 updates and saves on a cooperative stop. Completed fits keep final inference weights. Active optimizer states over 256 MiB travel in ordered parts under the Palantiri member ceiling. Restore checks the reassembled digest. Export verifies both archives, replays the analysis and records pending IDs. The notebook checks both hashes again. Only 87 receipts with verified delivery and no current failures qualify as COMPLETE.

At the pinned source, set V93_PARENTS to a local parent pack for preflight. Run `python -m pytest -q tests/test_v93.py tests/test_v93_transfer.py tests/test_v93_mix.py tests/test_v93_calibration.py` for lightweight tests. Keep weights and raw exports out of Git.
