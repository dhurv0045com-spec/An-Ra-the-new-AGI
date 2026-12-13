# V8-Y8B | Hitchhiker reconstruction

This is the active protocol. It supersedes the previous execution contract and local launcher variants. [The owner run completed all 465 jobs on 2026-12-13](../../Experiment%20Result/Avendi-V8-Y8B/owner-run/RESULTS.md). Engineering checks are listed in [qualification](Y8B_QUALIFICATION.md). See the [prior evidence audit](Y8B_LEGACY_AUDIT.md) and [branch inventory](Y8B_RECOVERY_INVENTORY.md).

## Run and recover

Import [the notebook](../../notebooks/AVENDI_V8_Y8B_T4X2.ipynb), enable Internet and T4 ×2, and use Run All. Keep the existing Y8 FULL dataset containing the two extracted folders. Their original ZIPs also work. A single AVENDI_Y8B_FOUNDATION.zip can replace them. No secret or code edit is needed for public Git checkout. Python, Git, GNU timeout, PyTorch, NumPy and SciPy are assumed present in the Kaggle image. Profiles and work files live under /kaggle/temp. Downloads are under /kaggle/working.

| Situation | Action |
| --- | --- |
| Existing Y8 FULL with both extracted folders | All 465 jobs are reachable if checks and parent jobs pass. No separate foundation upload is required. Y4 adds optional comparisons outside the 465. |
| No inputs | Automatically select the 393-job independent protocol. It generates procedural training examples and trains its own parent models. 297 jobs are initially eligible. The other 96 wait for their prerequisites. |
| Partial or corrupt historical inputs | Recognized historical folders select the historical protocol. Failed verification blocks affected jobs. The campaign never replaces a rejected checkpoint with a fresh model under the same protocol. |
| Continuing | Attach just the most recent AVENDI_Y8B_RUN_FULL.zip or its extracted output folder. It carries cumulative jobs, the donor subsets already admitted, optimizer checkpoints for interrupted scaling runs, diagnostics and lock state. Add missing donors if previously unavailable. |
| Reviewing | Start with RUN_SUMMARY and RUN_ANALYSIS. Use RUN_EVIDENCE for predictions and traces. SESSION.json lists completed, pending, gated, blocked and failed work. A successful Kaggle exit may represent a partial session. |
| Worker fails | Inspect failures/<id>.json and runtime wave logs in the export. A fresh allocation retries unfinished work. A source change requires requalification and a new cohort. Never mix pre-reconstruction shards. |
| GPU process killed without export | Recover the last successful export. A hard platform kill can lose work since that export. There is no external persistence service. |

The foundation pack is a selection of byte-verified inputs. The source-controlled historical.json pins sizes and SHA-256 values derived from the original whole-archive-verified downloads. It includes six categorical models and their result records, three retrieval models, Y7 X1/X2/X4/reader pointers, manifests, weights and parity records, and optional Y4 byte baselines when available. No optimizer continuation is inferred from these historical weights. The loader accepts only exact pinned subset membership. Folder intake hashes the required files, leaving unrelated files unused. Extracted continuation verifies the internal index and job receipts. These checks detect accidental corruption and do not authenticate an adversary who can rewrite all hashes. Only attach owner-controlled outputs.

### Independent mode

The no-input plan has digest ee2a6af59a8a00cc9ae50aa0d14690e95f137237d925c9c45566826f24bac633. It excludes 36 historical, 18 stopping-control and 18 continual-adaptation jobs that require original Y7 evidence. It trains three new retrieval models and uses 512-update, 8,192-presentation categorical ladder checkpoints for 81 expansion, drift, crossover and reader-integration jobs. These measure newly trained parents. They cannot establish historical replay parity. The plan is fixed before training and restored by protocol digest. SESSION.json identifies the mode. Never pool the two protocols as independent replications. Start in a clean Kaggle session to change modes. Older exports continue with their original pinned notebook.

## Findings that changed the design

The original active source at 945424ed contained 588 registered rows. It had no source for replay_pool in the positive replay arms. The registration test never executed those workers. The logged failure hit seeds 7 and 19 after 1,510 seconds. The earlier launch failures came from allocator telemetry before GPU warmup and a missing cuBLAS workspace setting. A fourth defect was in the strategy dispatcher. All algorithm rows entered the ordinary program worker, bypassing the strategy experiment. Merely connecting that function would have trained the same three controls three times per seed. The replacement schedules one matched comparison per seed.

Further code findings and corrections follow.

* The counterfactual objective applied argmax, then asked for the anchor's change label for every comparison. This cut off the gradient and made every target false. The new loss compares each sibling to its anchor using the differentiable probability of unequal binary predictions, 1 minus the dot product of the two class distributions. The corrective strategy now emphasizes errors instead of confident successes.
* A diagnostic searched the source-key list for the answer to the first hop. The correct key is the query. This error could erase terminal transitions from the denominator. A diagonal direct-address fixture now requires first-edge top-one accuracy of one.
* One combined treatment normalized only the query. The old normalized dot product also divided unit vectors by sqrt(width). This remains an explicit negative control. New matched cosine and cosine-plus-log arms separate normalization from gain and loss.
* The old dispatch demanded Y8 even for fresh training and stopped at one unsuccessful wave. Its restore required historical shards spanning prior allocations. The new dispatcher preserves healthy peers, records row-specific errors, checks actual output digests, and exports cumulative continuation. Only dependencies and scientific gates constrain later work. Finished scaling models are compact inference checkpoints. Interrupted scaling and typed-capacity jobs retain optimizer state. Other incomplete workers restart their own job.
* Elapsed-time tie-breaking changed the hypothesis when the machine changed. Stable deterministic identifiers now break ties. Previous single-run observations, evidence folders and source history remain intact.

## Registered experiment

The machine-readable inventory comes from `python -m experiments.avendi_y8b.campaign --inventory`. The plan has 465 rows, seeds 7, 19 and 41. The protocol digest is 5eb1ef13f0b82876ae2de71172a24313b46c56a09020e689c8d964dcf17b3c40. The optional Y4 comparisons sit outside this lock. No job is dropped to fit one session.

| Rows | Investigation and discriminating comparison |
| ---: | --- |
| 171 | Scaling from width 96 through 192, 384, 768 and 1536 to 3091. Equal exposure, synchronized time, fixed/fresh data, LR, schedule, projection rates, clipping, initialization, edge/intermediate/sham objectives, expansion and five matched architecture families. |
| 54 + 6 | Freeze the historical solution. Compare zero, native and width-aware one-step drift, then native, normalized, temperature-related and error-oracle routing on fresh development graphs. |
| 15 | Choose the steepest ladder drop and its geometric midpoint. Use seed 7 development evidence for the four address × rate combinations. Keep the other seeds visible. |
| 30 | Typed graph capacity and compulsory entity/relation routing. Include shuffled alignment and increasing semantic complexity. |
| 99 | Data, algorithms, byte parsing and executable programs. Fixed, fresh, replay, failure mining, adaptive curriculum, subroutine reuse, role binding, alternate grammars, instruction lesions and strategy choice. |
| 36 | Recover Y7 development parity, composition, twins, reset, edge memory, retrieval and six retention probes. Historical locked holdouts stay closed. |
| 18 + 18 | Continual adaptation and stopping under identity and wrong-state perturbations. |
| 12 + 6 | Reader/executor forks plus memory interventions and information acquisition against an exact finite-horizon dynamic program. |

### Scaling hypothesis

The historical 192/192 versus 6/192 result is a paired-exposure warning. It cannot determine a unique cause. For categorical state p and entity matrix E the pre-softmax operator is p(EWq)(EWk)ᵀ / √d, up to projection biases. With 64 entities the score matrix has rank at most 64 regardless of d. Enlarging the factorization alone cannot raise this bound. Adam's first update can move many coordinates together. The sum of their effects can grow even when the per-coordinate update looks benign. Measure relative functional change and gradients before blaming capacity.

For unit q,k the naive logit range is bounded by 2/√d. With m valid edges, top probability cannot exceed 1/(1+(m−1)exp(−2/√d)). The new gain √96 keeps the attainable range constant. It does not assure equal initialization variance. Log-domain destination aggregation uses logsumexp across all inbound edges, carries empty rows and avoids invalid all-minus-infinity gradients. Compare endpoint, log-only, cosine-only and combined arms at width 3091. A clamp-related repair predicts revived gradient coverage and family gains on the same examples. A gain only with teacher targets or shams weakens that explanation. Expansion embeds a learned core with query scaling √(D/d) and zero new query outputs, leaving nonzero new key coordinates to permit learning. The zero-step comparison must preserve the original scores and answers.

For the typed task, learned entity and operation similarities enter separate additive logits scaled by 1/√2. Exponentiation multiplies their evidence. Every step must transmit the chosen relation through the same recurrent state. This adapts Hexcore's mandatory routing hypothesis without importing its benchmarks. Roll the role evidence across shuffled edges as a destructive control. Compare matched widths before interpreting curriculum gains. The four training levels grow from 8 entities, 2 relations and depth 1 to 64, 8 and 6. All tiers are evaluated on matched families. The separate locked capacity gate uses the original joint scorer at widths 96 and 3091. A development tier needs 20–80% small-model success. Require a gain of at least ten points and a positive lower paired bootstrap limit on all three seeds. A missing qualifying tier is inconclusive. Factorized routing is exploratory.

For program learning, hash the ordered operator sequence into disjoint train, development and evaluation buckets, independent of register names and bit values. The separate subroutine arm tests one versus two blocks. Four siblings cross parity and answer changes. Forward interpretation must agree with backward dependency evaluation. The replay buffer only receives examples already drawn as fresh. A cumulative integer quota gives 0, 4480 or 6400 replay draws in 12,800 presentations after a fresh first batch. Compare performance on complete families and shortcut controls. Distinct syntax alone cannot prove distinct semantics.

### Evidence and stop conditions

The default scale treatment uses 512 updates of 16 examples. Time-matched runs use two synchronized GPU profiles and report real updates. This is a time comparison, not FLOP equality. FP32 is deliberate while testing gradient starvation and log probabilities. The owner preflight exercises the two CUDA allocators, tiny replay and strategy paths, model shape ladder, production forward/backward and scoring, plus the Palantiri cartridge. The replay of a CPU cartridge is separate from the scaling claim. The 660-minute clock includes checkout and preflight with a 30-minute export reserve. Work can span multiple allocations. Disk reserves and forecasts are estimates. No automatic downgrade to smaller science is permitted.

Select on development family accuracy by three-seed architecture cohort, lock the selected checkpoint digests and capacity tier, then cold-load and rescore 128 eight-sibling families per seed and split. Compare to native width 3091 by paired McNemar, bootstrap intervals and Holm adjustment. The confirmation and transfer panels use the generator's separate split law. Interpret seeds independently. Reject a broad repair claim if the intervention fails on transfer or lacks consistent direction across seeds. Successful locked scoring does not promote exploratory cognition tasks to confirmed science. A failed mechanism is evidence only when the control, denominators, numerical integrity and provenance hold.

The next capacity increase should add independently useful state or relation operators on problems whose latent dimension grows. Do not extrapolate a 64-entity score table to one billion parameters. Require a verified added-capacity gain, stable update and entropy traces, and matched compute evidence first. The present campaign does not train a billion-parameter system.
