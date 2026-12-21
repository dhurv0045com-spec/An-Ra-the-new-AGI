# Elendril V9.5 | Can a learned operation travel?

> **VX9.5 · Briareus amendment:** See [`research/vx95/BRIAREUS_OWNER_MANUAL.md`](../vx95/BRIAREUS_OWNER_MANUAL.md), [`EVIDENCE_LEDGER.md`](../vx95/EVIDENCE_LEDGER.md), and [`OLD_TO_NEW_REGISTRY_MAP.json`](../vx95/OLD_TO_NEW_REGISTRY_MAP.json) for the upgraded Briareus campaign (protocol `ELENDIL-VX9.5-BRIAREUS-v1`). The original V9.5 specification, registry (`research/v95/registry.json`), and legacy launchers below remain preserved and reproducible unchanged.

**Decision — run Discovery as a hardware pilot. Hold promotion.** The question is whether two examples can define a temporary operation that survives renamed symbols, new arguments, repeated use and longer chains. The strongest outcome would be a learner that discovers the operation and routes it from syntax. Success with addresses supplied would locate a narrower ability.

[Registry](registry.json) · [Mechanism controls](X_LINEAGE.md) · [Platform feedback](PALANTIRI_FEEDBACK.md) · [Frozen audit](frozen.json) · [Code](../../experiments/v95)

## Why this experiment

[The two BILLION fits](../../Experiment%20Result/V9.4/BILLION.md) share a backbone. Fresh exact traces at length 12 reached 369/384 for AdamW and 365/384 for MuonV3. Lengths 8 and 16 collapsed. In a supplementary frozen CPU panel with eight cases per length, both models reproduced 8/8 exact teacher-forced traces at 12 and 0/8 at 4, 8, 16, 24 and 32. Even the first output was wrong in 37/40 off-length cases for AdamW and 33/40 for MuonV3. Later error accumulation alone cannot account for that. Changed positions, instruction count and unfamiliar contexts remain confounded. **Cause unresolved.** The long prompts splice valid instruction sequences. The original grammar has no verified inert padding. Use the new paired layout tests for that intervention.

Reproduce with `python -m experiments.v95.frozen FULL_PATH OUTPUT_DIR --cases 8` using the completed V9.4 BILLION archive. The script checks source, weights and parameter stability. Some first-instruction edits leave the gold state unchanged. Use the per-example flags before drawing causal conclusions.

## The mechanism

Imagine an unfamiliar symbol demonstrated by 1 → 5 and 3 → 4. The program requests its use on 6. Under the permitted affine rules modulo seven the answer is 6. How could the learner reuse the rule without updating weights?

1. **demo_center** receives the two observed differences modulo seven. A network predicts a 7 × 7 stochastic transition matrix in coordinates relative to the first observation. Cyclic row and column shifts return that matrix to the original coordinates. Translation is engineered. The displacement law is learned. There is no modular inverse or gold coefficient at inference.
2. **demo_pointer** reads a token stream with instruction terminators. A recurrent encoder predicts distributions over source, destination and operation. It reads a distribution from the register bank, applies the inferred matrix and writes back. The next instruction consumes that result. The episode ends with the entire register vector and a learned reject decision. No memory persists between episodes.
3. The strongest simpler rivals are a direct neural update, a matrix inferred from untransformed pairs, and a matrix with difference features but no translation. Matched shuffled or unpaired demonstrations, shifted routing, consistent symbol renaming, example reversal and inconsistent relabeling distinguish dependence on evidence from dependence on format. Renaming with supplied addresses is largely guaranteed by construction. The learned route is the harder test.

This extends the addressing question behind [Pointer Networks](https://arxiv.org/abs/1506.03134). Here the choice of register controls subsequent computation. The raw reader retains a positional prior and a supplied step count. No claim of learned halting follows. Arithmetic is deliberately finite. A learner can memorize a small difference table. A fresh algebra and hidden generator are required before claiming general rule learning.

## What survives from earlier experiments

| Evidence or source | V9.5 decision | What would change it |
|---|---|---|
| [X4](../../Experiment%20Result/V8-X4/OWNER_RUN_01.md) P1 OpBank had a competitive dense control | Run the actual pointer, muted pointer and dense control with the same X9 objective | Demand a removal cost and a win over dense on the same worlds |
| X9 N07-v5, Triplet and HexCore | Restore Triplet with its reference AdamW and test MuonV3 separately. Cross N07/sham with optimizer and presentation order | If only order matters, keep the data recipe. The fresh arm shuffles the same pool |
| Hitchhiker Y10, branch snapshot 2ee42f3744169725c7a7cc15c413cfc2e2841230 | Final-vector supervision motivates the register endpoint. Compare first-error and random-step supervision | Prefer the least supervision that preserves long traces |
| V9.1 through V9.4 decision and operator work | Reuse verified V9.3 Byte Value parents, decision tests and V9.4 local/shared interventions | Separate old-task retention from improvement on the new task |
| V9.4 BILLION | Reuse frozen weights and test fixed versus varied lengths | More legacy S50 training is unwarranted until length transfer improves |

The resolved historical identifiers are P1, X9 and Y10. I could not verify a separate I1 or X10 donor. Y10 is a design influence. The new program arms are original implementations. Source trees for X9, Gauntlet and Planthir are ae0b60a03628090d6834a8309864b9ee7194ab74, 5d29733002356757e81e81860f30d4b75da48511 and 28b18844c3899b485c203362ed027aaaf7dee9dc respectively.

## Launch manifest

Source commit `1173b012872c64d62b9dc614163573a7ca549503`. All six [notebooks](../../notebooks) use this pin. Every update uses two microbatches. Batch below is per microbatch.

| Volume | Fits | Size | Updates × batch per fit | Required initial input |
|---|---:|---|---|---|
| DISCOVERY | 69 | S9 | 2,048 × 16 | None |
| DONORS | 42 | S9 backbone | 384 × 8 | None |
| RETENTION | 54 | S20 | 2,048 × 8 | ELENDRIL_V93_FULL.zip or ELENDRIL_V94_PARENTS.zip |
| BYTE | 12 | S20 | 8,192 × 4 | None |
| REPLICATION | 75 | S20 | 2,048 × 16 | Complete ELENDRIL_V95_DISCOVERY_ANALYSIS.zip |
| SCALE | 12 | S50 | 2,048 × 16 | Complete ELENDRIL_V95_REPLICATION_ANALYSIS.zip and both effect gates |

The four independent volumes can proceed separately. Discovery and replication start with demo_pointer and demo_center at seed 701. Other pilots take their first two registered jobs. Seeds are 701, 727 and 751 plus 773 and 797 for replication. Donors use 7, 19 and 41. Retention uses 601, 617 and 643. The 264 fits include controls and gated work. Each volume can span multiple sessions.

1. Import the DISCOVERY ipynb into Kaggle with Internet and two T4s. The default disabled run checks the source and software. Only the owner should set `OWNER_AUTHORIZED = True`. Leave `PILOT_ONLY = True` for the first two real jobs. Run All. A successful pilot is PARTIAL with 2 completed and 67 pending.
2. Save output under `/kaggle/working/V95/discovery`. Keep FINAL_STATUS.json, FULL, ANALYSIS and SUMMARY. Verify the hashes. For a fresh session attach exactly one matching intact FULL ZIP with its original name plus any original prerequisite inputs. Set `PILOT_ONLY = False` and authorize. Do not attach only ANALYSIS to resume. Preserve previous outputs independently until the next delivery verifies.
3. The session budget defaults to 600 minutes including 25 minutes reserved for export. Use 45–600 minutes. Two independent lanes share no model state. A planned stop exports partial work. A hard VM loss can destroy unsaved work in /tmp. Checkpoints rotate at update 1, every 128, phase boundary, pause and final. Check free space for both working state and a new FULL copy, especially retention at roughly 9 GB of raw weights plus staging. Actual overhead and T4 throughput require a pilot.
4. For a cost estimate sum per-family measured seconds per update times remaining updates plus evaluation, cold reload and I/O. Use the slower lane for elapsed time and sum lanes for device time. At hypothetical 0.1–0.5 seconds per update the 544,512 updates alone would cost 15.1–75.6 GPU-hours. This is sensitivity arithmetic, not a runtime forecast.
5. At the pinned checkout run `python -m experiments.v95.importer ELENDRIL_V95_DISCOVERY_ANALYSIS.zip --source 1173b012872c64d62b9dc614163573a7ca549503 --volume discovery --output report.json`. Substitute the matching volume and filename. ANALYSIS replays recorded predictions. FULL retains the weights for independent inference. Keep raw artifacts out of Git.

## Decision rules and failure ledger

The primary endpoint is exact final vector on 96 shared length-eight worlds with held-out coefficient pairs. All registers must be correct. Train on lengths 4, 6, 10, 12 and 14 or fixed 12. Hold out pairs by (a + 2b) mod 3 equal to zero. Different volumes generate new public worlds within that same family. Each panel is reported separately. Do not pool lengths, tasks or token-level outcomes.

- Two prespecified comparisons are centered versus pair and raw content versus relative selection. Each must improve by at least five percentage points on average and avoid regression in four of five paired S20 seeds for S50 admission. These compare architectural packages. Use the intermediate kernel and sham to identify the responsible component. S50 tests those four arms only.
- The importer gives paired seed differences and 4,000 crossed seed/world resamples with 97.5% intervals for the two contrasts. This Bonferroni allocation is exploratory with few seeds and related rules. Other contrasts are descriptive. Report every seed. No adaptive tuning on replication.
- If final accuracy improves but the trace diverges, inspect the first three failed paths and overwritten writes. Compare clean, rotated and oracle-repaired midpoint states. Repair supplies privileged evidence and gets zero capability credit. Recovery implicates state propagation, while continuing errors warrant parser and transition probes. An embedding reset may itself shift the hidden-state distribution.
- If repeated examples trigger automatic refusal, compare correct abstentions with false refusals on identifiable outcomes in the ambiguous panel. A missing instruction can be irrelevant after an overwrite. Enumeration uses the full affine hypothesis space including constant functions. This is a conservative information contract.
- If six slots fail, raw residue IDs also move. Use the parsed and demo arms to separate vocabulary shift from addressing. The unstructured broadcast control has no destination. The shared cell sees the destination flag and must learn preservation.
- If the old task falls, compare AB/BA, true rehearsal, wrong labels and filler at the boundary, +2, +4, +8, +16, +32 and endpoint. Inspect component swaps. Decision loss and new-task learning must both be reported. This volume tests the historical backbone separately. It cannot establish retention in the new pointer learner.

## V10 decision

Start with the smallest centered bank that beats the direct and pair rivals. Retain learned routing only if the shifted-pointer control loses and the gap survives padding, aliases and longer programs. Require no more than two points degradation on matched layout and old-task accuracy, a positive independent replication interval and a measured cost advantage at equal quality before integration. These are future promotion criteria. The current gate only admits a scale test. If the bank wins with supplied addresses alone, freeze the bank for a matched parser intervention. If differences alone suffice, drop the translation component. If a direct model ties at lower cost, prefer it.

Gauntlet Stage 0 samples data and checks compatible contracts. Stage 1 covers the byte core where available. Structured models have two applicable checks and twelve unavailable text checks. Stage 2 uses paired native program outcomes. The native interpreter and cold replay carry the mechanism evidence. No private confirmation, new algebra, adaptive stopping, persistent cross-episode learner, equal-time optimizer trial, full legacy donor sweep or integrated retention claim is included. The S20 byte study uses a partial learning-rate grid. The earlier frozen S50 tests remain separate. Review omissions before extending the protocol.

## Release checks

The Discovery notebook cloned the pinned commit from GitHub in a new directory, ran with authorization disabled and passed software preflight including 28 Gauntlet calibration checks. All six files passed notebook schema validation, cell compilation and regeneration checks. The clean checkout passed 34 V9.5 tests, including interrupted versus uninterrupted CPU weight equality and corrupted FULL rejection. A separate [four-update CPU smoke](CPU_SMOKE.json) ran through the scheduler, cold process, archive checks, importer and final notebook hash cell. It uses one tiny hybrid job. The two-device launch, actual Kaggle storage limits, full-size kernels and GPU recovery remain unverified.
