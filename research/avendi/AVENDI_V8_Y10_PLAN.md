# Avendi V8-Y10 | Can a learned state survive a change of world?

**Proposed protocol for implementation.** No Y10 training, qualification or confirmation has run. Start from hitchhiker 6adb057c. Read the [Y9 evidence](../../Experiment%20Result/Avendi-V8-Y9/owner-run/RESULTS.md) first.

## 0. Execution directive

Build an input-free, pinned Kaggle 2xT4 campaign under experiments/avendi_y10. Generate all new training data locally. Keep Y9 recovery separate. The primary question is whether supervising each state transition teaches an executor that can run longer programs, survive renaming and react correctly to a changed intermediate fact. The strongest alternative is that it learns output correlations or benefits only from more labels.

The decisive test is to pause two executions at the same instruction, exchange one register, then ask both models to finish. A model that uses that register should follow the new causal path, yet ignore a swap in an irrelevant register. Test this without any oracle state injection in the ordinary accuracy track.

## 1. Why change the experiment?

- [Y9 program training](../../experiments/avendi_y9/programs.py) used trajectory[-1] for intermediate_sup. This supervised the final register vector. Y9 did not settle whether supervision at every instruction works.
- [Y9 branching](../../experiments/avendi_y9/capacity.py) branches on mem0 % 2. A new generator audit found 905/2,000 answer mismatches under renaming with branching and 0/2,000 without. These are generated label checks, not model errors. Parity is legitimate if numeric IDs have meaning. That makes arbitrary renaming a change of task. It cannot explain the entire growth failure because the nonbranching donor also scored zero.
- To reproduce, use NumPy default_rng(i) for i=0..999, branching_family(rng,48,12,5,require_branch=b) for both b values. Recover rename from a duplicate stream after 12 permutations of 48, two integers(12,size=5) draws and one integers(48) draw. For k in {0,2} assert rename[q[k]] == q[k+4], then count rename[answer[k]] != answer[k+4]. Reversal siblings are duplicates for this question.
- Y9 staged training won by 39.8 points with matched tier counts. Freeze actual batch contents before permutation. The 100% controller score measured restart selection. Score the post-restart answer and cost.

## 2. Worlds and truth

**Register world.** Use eight binary registers and Y9 copy, swap, if, not, xor, and, or. Generate programs backwards from the query with a live dependency chain. Reject constant answers and trivial tails via exhaustive enumeration of 256 initial states. Preserve simultaneous swap semantics. Cross-check forward interpreter and independent backward resolver at every prefix. Balance answer, operator, target position and intervention effect within each depth. Test simple last-op, initial-bit, bag-of-ops and position-only predictors.

**Graph world.** Use permutation tables with 16/32/64 entities, 2/4/8 relations, and an explicit Boolean tag on each entity. Write a visited entity to memory, branch on its tag, optionally read memory again. Transport tags with the permutation. Supply both relation alternatives and modes to every capable learner. Verify with a separate vectorized table solver. Test 128 entities and 12 relations outside training. Assert all IDs are in range. A paired tag flip with distinct destinations must change the answer when the branch is decisive. Irrelevant flips must preserve it. Keep ID parity as a labeled diagnostic only.

**Split unit.** Group by canonical SHA-256 multiset skeleton (`bucket(ops)`) before rendering, invariant to renaming and instruction reordering and balanced without opcode-parity distribution skew. Hash and deduplicate modulo renaming, edge order and register permutation across all splits. Generate distinct panels per seed, shared across arms. Train depths 2/4/6/8 in equal blocks. Dev uses 128 families per depth at 4/8/12. Sealed confirmation uses 512 per depth at 12/16. Transfer uses 512 per depth at 24/32 with unseen operator compositions or larger graphs. Reserve transfer before training. Disclose effective dependency depth separately from padded length.

Each family contains base, renamed, reordered independent operations or edges, irrelevant edit, decisive edit, and renamed decisive edit. Verify each transformation symbolically, resampling invalid families. Primary score is all six answers correct on a fully autonomous rollout. Report per-case, per-step, first divergence, full trace, final-state accuracy, paired intervention outcome and cost separately. Never give the model target states, effect flags or parent IDs as inputs.

## 3. Registered jobs

Use seeds 7, 19, 41, 59, 83, 101, 127, 149. Use job IDs Y10-{world}-{arm}-s{seed}. All arms are fixed before launch. No best-seed selection.

| Block | Arms per seed | Fits |
|---|---|---:|
| A register | endpoint, final-vector, dense, sham, dense-shuffled, final-vector-shuffled, GRU, bypass | 64 |
| B graph | endpoint, final-vector, dense, sham, dense-shuffled, final-vector-shuffled | 48 |
| C register recovery | dense with corrective training, dense with matched clean replay | 16 |
| D unfamiliar syntax transfer | transfer-adapt (frozen dense core + interface), transfer-scratch, transfer-random-core | 24 |
| Total | 19 per seed (13 register, 6 graph) | 152 |

Use one shared recurrent update per instruction and explicit addressable slots, conditionally allocating modules per `(world, arm)` so 100% of parameters are active with zero dead heads (`answer_head` removed; `write_gate` receives both `d` and `a` matches for simultaneous `SWAP`). Use a separate explicit memory slot for graph writes. Start at width 96. Parse structured instruction fields identically for every arm. Learn operation semantics and writes. Do not hardcode truth tables into learned transitions. Decode the answer from the queried slot. GRU uses the same inputs with active parameter count within 5%. Bypass adds a direct input-to-answer route with matched budget as a shortcut diagnostic. Block D (`transfer-adapt`) freezes the learned transition core + original interface and adapts only the unfamiliar-syntax surface interface (`alt_op_embed`, `alt_bit_embed`, `960` trainable params) on 64 families (`128` updates) against `transfer-scratch` and `transfer-random-core`. No raw program history available after the pause in the main slot model. Use the same full-state readout in all slot arms.

Use 1,024 successful AdamW updates per A/B fit (256 per C fit, 128 per D fit; 121,856 total), 32 examples per update, learning rate 0.0003, clip norm 1, FP32 loss, active-parameter & FP16 autocast validated on all 19 world/arm groups via `validate_model_and_gradients`. Match initial weights for compatible arms. Use endpoint cross entropy plus 0.5 times mean state cross entropy for supervised arms. Final-vector labels only the terminal state. Dense labels each executed step, with no teacher forcing. Sham permutes trajectories across examples within depth and operator strata and records accidental matches. Add a diagnostic comparing gradients on a fixed batch before clipping. Log every 128 updates using `write_typed_checkpoint_manifest`. For shuffled arms permute complete frozen batches, never regenerate by step. Audit identical content hashes, update counts and token counts. Record FLOPs, peak memory and time.

C forks the same dense register checkpoint twice (`strict=False` verifying only `verifier.*` added) with fresh matched optimizers, 256 updates each. Give both a budget of one restart from a saved earlier state and the same verifier network. Train one on balanced injected state errors and clean states, the other on clean replay, equalizing steps and examples. Supply the previous state, instruction and resulting state without a contradiction bit. Re-execute the suffix genuinely from the saved pre-fault slot state on restart. Test unseen fault positions, stale writes and wrong destinations across all 7 operators and rotated slots. Compare never restart, always restart, random matched-rate and oracle restart. Measure corrected final answers minus 0.05 per restart, clean false-restart rate and missed corrections. Report failed parents as blocked.

## 4. Causal tests and decisions

Freeze an intervention panel of 256 sibling pairs per sealed depth per world per seed. Swap the entire learned target slot between two valid runs with the same suffix and different slot values. Hold graph tables, tags and relation identities fixed within each graph swap pair. Match other symbolic state at the cut. Independently recompute the hybrid suffix. Require equal numbers of answer-changing and answer-preserving swaps. Include self-swap, unused-slot swap and same-value different-history swap. Compare forward and reverse exchanges. Record pre/post logits and source states. Report unconditional results and the subset with both originals correct, including denominators. If matching is impossible or sham damage exceeds 2 points, causal attribution is unresolved. No intervention may train on held-out labels.

| Decision | Required development-independent evidence |
|---|---|
| A primary | Dense exceeds both final-vector and sham by at least 15 percentage points on sealed complete families, reaches 75% absolute and loses at most 2 points on familiar depth 8 versus final-vector on a separate sealed panel of 512 families per seed. |
| A causal use | At least 80% correct changed answers after live swaps, 95% unchanged after irrelevant swaps, and at least 60% full-family accuracy at transfer depths. If only accuracy passes, claim prediction success alone. |
| B replication | Repeat A margins and swap requirements on graph world. Report each world separately. Independent training in B establishes replication across tasks, not zero-shot transfer. |
| Curriculum | Dense staged beats dense shuffled by 10 points. Report the same difference for final-vector and the difference of differences. If absent, remove the extra scheduling constraint. |
| C recovery | At least 10 points more net utility than clean replay and the strongest non-oracle policy on faults, at most 2 points clean accuracy loss and at most 5% unnecessary restarts. |
| D transfer | `transfer-adapt` exceeds both `transfer-scratch` and `transfer-random-core` by at least 15 percentage points on sealed unfamiliar-syntax families while retaining at least 98% of parent original-syntax accuracy. |

Test the two A primary paired seed differences with one-sided exact sign tests against the 15-point margin, ties count against success, Holm at 0.05. Report every seed, leave-one-out means and hierarchical paired bootstrap intervals resampling seeds then families. Treat B, C, curriculum and slice results as secondary estimates pending independent replication. A tie gives no preference. Missing evidence stays unresolved. Freeze all 128 fits before opening the lock. Evaluate every eligible checkpoint cold, including unsuccessful arms. Never use sealed outcomes to tune.

## 5. Palantiri integration, resources and acceptance

Selected EXPERIMENT_DESIGN sections are core, training, mechanism, decisions, transfer, measurement, confirmation and delivery. Follow orchestrator_agent.md and execution_agent.md. Use ExperimentModule and Palantiri for registration, obligations, trainer, scheduling, resume, paired statistics, lock and export. Use GauntletBridge for supported tests only and disclose coverage. Custom code is limited to generators, model transitions, state exchanges, independent truth and scoring adapters. Register obligations for each decision separately. Bind each to jobs, hashes, prediction rows and a cold replay receipt. No platform rewrites.

Budget 118,784 successful updates. At a hypothetical 0.2 seconds per update per GPU on two concurrent workers, training alone takes 3.30 hours. This is a planning scenario. Profile real T4 p95 by arm including longest evaluation first. Reserve 25% of session time for evaluation, verification and export, splitting into resumable sessions if needed. Cap models at 2M parameters per fit. FP32 weights at the cap use 8 MB per fit or 1.024 GB total before metadata. Budget about 32 MB per active training state for parameters, gradients and Adam moments plus activations, RNG and overhead. Measure actual disk and VRAM before admission. Keep compact analysis, compressed evidence and optional full checkpoints separate.

Before release run Palantiri doctor, calibration, scientific shield, Gauntlet selfcheck, focused pytest, fresh-process init/validate/run/verify-bundle/replay-bundle and planned-vs-resolved scope comparison. Test every arm on GPU with a real update and cold reload. Verify exact next-update resume, corrupt-latest fallback and timeout/requeue. Require 100% oracle agreement, detection of deliberately wrong labels, missing siblings and corrupted evidence, identity-swap invariance, zero cross-split collisions and no shortcut above 60% balanced binary case accuracy. Investigate any violation before full training. Export per-job predictions, split IDs, counts, code and protocol hashes, actual timings, pending jobs and failures. Only an independently replayed complete cohort can support promotion.

**Separate Y9 repair.** Fix the FP16 mask and relation bounds on a versioned adapter. Validate old checkpoint compatibility and custody before reusing any Y9 job. Its original sealed scorer covers S1 only. Never combine corrected Y9 with Y10 scores.

## 6. What comes after

If both worlds pass, freeze the transition core and train only a new reader for unfamiliar syntax. Compare against scratch and a frozen random core at 16, 64 and 256 labeled families. This tests whether a new language can access an existing skill. If ordinary accuracy passes but swaps fail, inspect state bypasses before scaling. If single-step accuracy fails, isolate each operator. If only long runs fail, measure error accumulation under gold-prefix resets as a diagnostic. Revisit growth only after a donor passes a competence gate.

**Builder prompt.** Read execution_agent.md and execute research/avendi/AVENDI_V8_Y10_PLAN.md. Deliver a tested input-free notebook pinned to reachable source, a machine-readable job and obligation ledger, calibration and recovery receipts, and a coverage report. Keep smoke and full evidence separate. Do not launch full training or open sealed panels during implementation.

## Implementation and limits

The release targets Kaggle T4 ×2. It embeds a SHA-256 checked source snapshot and runs one profile per GPU before scheduling full jobs. Use the 660-minute ceiling as a limit, not an ETA. A partial session retains a pending queue and checkpoints. To continue from a different session supply the intact matching Y10 FULL zip via the resume option. Do not attach older experiments. The fresh run needs no inputs.

The register generator uses packed 256-assignment truth tables, live-chain generation and a commuting distractor. Split assignment partitions whole opcode multisets, a conservative separation that also shifts the opcode mix. The graph permutation tables permit exact differentiable transport while the selection of the transition and memory write is learned. The graph swap control uses the preserving subset because there are only two slots. Interpret these structured tasks separately from free-form parsing. The GRU has no directly addressable symbolic trace. A restart reuses the deterministic clean trajectory as the result of replay from the previous intact state. Wall-clock speedups cannot be inferred from the fixed action cost. Numerical failure, a weak donor or a damaged sham must be reported alongside the decisions.

### PALANTIRI_FEEDBACK

- gap_or_bug — the default remote checkout needs Internet. The tasks also require matched frozen batches, slot exchanges and a training barrier before any scored holdout.
- rule_overridden — use the hybrid path and a self-contained notebook bootstrap.
- local_workaround — package the pinned source inside the notebook, run the Palantiri trainer in isolated grouped workers, bind checkpoint digests to the complete cohort, then cold score and verify archives. The CLI byte adapter exercises transport only. Gauntlet D06 is scoped to public samples.
- suggested_upstream_fix — support offline source manifests and paired structured intervention panels directly in the notebook and campaign builders.
