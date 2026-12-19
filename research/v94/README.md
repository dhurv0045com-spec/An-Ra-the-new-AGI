# V9.4 | Reconstruction

**Decision** — Start by testing whether an intermediate state can be used by a different suffix. V9.3 reproduced 2,112/2,112 practiced B cases and only 84/2,112 new combinations. U alone succeeded 13/528 times and imitated UU 359/528 times. The two orders returned identical predictions in 411/528 pairs and both were correct in zero pairs. A perfect training score is compatible with learning a table of whole words. CAUSE UNRESOLVED. [V9.3 evidence](../../Experiment%20Result/V9.3/REPORT.md)

## Owner procedure

Each file in notebooks/ is named ELENDRIL_V94_<VOLUME>_KAGGLE_T4X2.ipynb. Use a private Kaggle notebook, enable Internet and select two T4s. Attach the original private ELENDRIL_V93_FULL.zip or its expanded weights directory for CORE and RETENTION only. Do not upload checkpoints to Git. Use a fresh kernel for each volume.

1. Import the ipynb. Run All with OWNER_AUTHORIZED = False. Check the source SHA, protocol, volume, parent verification where needed and job total. No training occurs in this mode.
2. Only the owner should change OWNER_AUTHORIZED to True. Run All from the top. Worker canaries check next-update recovery or frozen replay before running the respective configuration. Watch for failure receipts and measured time per update. A CPU pass cannot certify CUDA or predict the duration.
3. A session budgets 600 minutes including a 25-minute delivery allowance. Save the output under V94/<volume>/, including FINAL_STATUS.json, ANALYSIS and FULL. Confirm hashes and keep a private copy. COMPLETE covers one volume. PARTIAL requires reviewing failures and pending IDs. Use the same notebook and original parents plus the latest matching intact FULL ZIP on a fresh session. Avoid two versions of the same FULL. ANALYSIS alone cannot resume. An abrupt loss of the VM before export can lose local work.
4. At the notebook source commit run `python -m experiments.v94.review SOURCE_SHA combined.json path/to/first_ANALYSIS.zip path/to/second_ANALYSIS.zip` and append further ANALYSIS paths as available. Supply one version per volume. The reviewer verifies and rescores observations, joins seed pairs and lists missing jobs. It does not regenerate predictions from weights.

| Volume | Jobs | Updates | Main question |
|---|---:|---:|---|
| CORE | 93 | 78,336 | What broke in 42 V9.3 parents, and can S20 learn a transferable state? |
| RETENTION | 75 | 109,056 | Does it survive subsequent learning, scale to S50 and support memory edits? |
| SCALE | 30 | 110,592 | Does the size penalty survive equal data, target coding and optimizer controls? |
| GEOMETRY | 12 | 61,440 | Does S50 respond to learning rate, attention gain or residual initialization? |
| BILLION | 2 | 244,142 | What changes with sustained dense byte prediction under two optimizers? |

[Registry and probes](../../experiments/v94/plan.py) · [Feedback](PALANTIRI_FEEDBACK.md). Three seeds 701/727/751 pair with 601/617/643 where inherited. BILLION is a single-seed pilot. Worker outputs include parameter counts, exposure, losses, timing, peak allocation and observations. Replay adds work. Compare cost as well as steps. A volume can take multiple sessions. The volumes are independent. Prioritize CORE, then RETENTION and SCALE. Compare GEOMETRY with SCALE. BILLION has a different task distribution.

## Failure register and decision rules

| Observation | Intervention and falsifier |
|---|---|
| Whole sequences succeed while U and order fail | Compare terminal, terminal with prefix supervision, shared transitions, dense shared transitions, reset sham, GRU and slots. Reverse order of practice, rotate targets and test aggregate label controls. If terminal_dense matches dense, supervision can explain the benefit. |
| Clean prefix assistance collapsed by B+192 | Measure at the A boundary and B+1/4/16/32/64/128/192/384/768. Report first sampled T loss over 10 points. Compare moments vs reset, primitive vs whole and mixed replay, head freeze and protected updates. Timing brackets the first observed decline. |
| Old decision regret rose across 33 continuations | Rescore old Gauntlet pairs from before A through B. Compare acquisition and retention on the same seed. Fast U learning with growing regret is a tradeoff. |
| S20 Byte Value combo beat S50 on composition | Audit frozen parents first. Cross balance and digit coding at 2,560 equal steps. Compare AdamW and HexCoreMuonV3 on combo there. Follow AdamW combo to 5,120 and 8,192. Measure decision regret, short and long depth, saturation and gradient interference separately. |
| A confidence cutoff can change regret | Keep the V9.3 Split calibration result separate. Apply shared cutoffs to frozen mixed models. A ranking reversal weakens the representation explanation. Original V9.2 Split donors are outside this input. |

### Mechanism and transfer

The student gets a parsed opcode sequence and a displayed state. The transformer contextualizes opcode prompts. Learned stochastic matrices move a 16-state distribution forward. The model is given a state interface and iteration, while transition values must be acquired. There is no oracle state feed at inference. Terminal prediction has a different interface, so the contrast measures the whole design. Dense prefix labels provide extra information. Compare shared without them and terminal with them before crediting architecture.

Use all 16 initial states. Six unseen cross words give 96 cases per seed. UT and TU have only 16 paired states. Inspect per-word imitations, long and repeat cases, both orders correct and identical predictions. Reverse, self, history-equivalent, noise and irrelevant-slot interventions test specificity. Transport a live intermediate across starting states and predict the donor's continuation. Report changed-target accuracy, eligible pairs and conditional success. A reset or wrong-map control that succeeds invalidates the inference. Restart is engineered recomputation. Charge its extra work and report the oracle bound separately.

Direct supervision, hidden primitives, reconstruction and deliberately incorrect maps distinguish identifiability from learning. With left-to-right word notation G = G³ composed with inverse(G²), T = inverse(G) composed with TG. These derived labels are engineered information. Renaming trains and tests another alphabet. It cannot establish zero-shot renaming. Staged and shuffled use the same indexed examples. Compare U gain at B+192 to scratch, frozen, random-frozen and reset before attributing acceleration to prior knowledge.

The automatic screen requires every seed to reach both T and U ≥90%, cross ≥80%, joint order ≥75%, changed transport ≥80%, old regret increase ≤2 cents and ≥10 points cross advantage over terminal_dense. REPLICATE requests a new independent test. Reject a mechanism claim if the sham works equally well, the correct-source subset is empty or the result depends on one label code. Report each seed. Worlds sharing a transition table are dependent. Never treat pooled rows as training replications.

### Scaling and cross-branch handoff

For S50, require a consistent gain over the matched S50 combo and S20 comparator on long depth with no more than 2 cents additional regret at the same horizon before commissioning confirmation. Compare exposure, GPU time and peak bytes. A narrower gap alone is partial recovery. At 8,192 only paired combo sizes qualify. SCALE tests 192 decision pairs and 728 disjoint Mod13 examples per seed. Depths 1 and 2 have only 11 and 45 held-out cases. Depths 3–5 have 128 each and 6/8/10 have 96 each. Do not manufacture independent support by repetition.

Hitchhiker fb62c975 suggests testing fixed attention gain and state routing. Its Y9 curriculum comparison has a generator confound and Y10 slots remain exploratory. Elendril already normalizes Q and K. GEOMETRY fixes effective cosine gain to sqrt(96), separately scales residual initialization by 1/sqrt(2L), or varies the learning rate from 1e-4 to 3e-5 or 3e-4. No imported donor success claim. For HexCore 4b7b0c95 compare real MuonV3 against AdamW on identical streams. Use attention entropy, saturation, rank, gradient alignment and reversible perturbations as diagnostics. A correlation is insufficient to identify a cause.

Memory compares attention, recency, absence handling and recurrence with explicit key matching. Credit only the learned part. The Gauntlet bridge verifies old decisions. Task-specific replay independently checks recorded responses. These are public development instruments. No sealed evaluation or promotion.

### S50 data budget

[Hoffmann et al.](https://arxiv.org/abs/2203.15556) trained Chinchilla with roughly 1.4 trillion tokens for 70 billion parameters. Applying that ratio to nominal 50M gives 1 billion. Their study started at 70M and used language modeling. This is an exposure reference, with no demonstrated optimality for procedural byte tokens.

BILLION runs AdamW and HexCoreMuonV3 independently on the same seed and pure next-byte CE. Each has 122,071 updates × 8,192 supervised targets = 1,000,005,632. Each of 15,625,088 records contributes 52 prompt bytes and 12 state bytes, yielding 187,501,056 state targets. Do not count the entire billion as reasoning labels or unique data. Split by hash of instruction sequence. Evaluate modular, bitwise, mutable memory and edge routing separately, 96 greedy cases each. Inspect 2,560/8,192/30,518/61,036/91,553 and final. A falling prompt loss with flat state accuracy does not establish computation. The separate mixed and operator trials do not receive this budget.

### Limits and next decision

The implementation uses fixed independent lanes, not adaptive winner selection. It does not include S20-to-S50 function-preserving growth, allocation sweeps, a persistent knowledge bank, A→B→C, or private confirmation. First identify a reproducible donor. Before expansion require equality of old predictions and near-equal logits at step zero, then compare growth to scratch at matched new data and total cost. For accumulation give C a new rule and compare learning curves to scratch and a matched unrelated history, retaining A and B throughout. An acceleration with forgotten prerequisites fails. Preserve failed runs. Cause remains unresolved until independent controlled replication.
