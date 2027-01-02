# Janus Nova 1 and 2 | Frozen checkpoint audit

**2 January 2027 · Development evidence · Hold architecture selection**

The ten trained snapshots are usable for choice scoring. The evidence supports a narrow skill in directional prediction and strong performance on a familiar planning template. The models often ignore a fact that should change the answer. The next experiment should reward reading the relevant fact across changes in order, names and distance before scaling further.

[Audit plan](NOVA12_AUDIT_PLAN.md) · [Metrics and case bootstrap intervals](../../Experiment%20Result/Gauntlet/NOVA12_V2/audit.json)

## What was reproduced

The 969,423,870-byte RESUME ZIP has digest `41ab92e1e88aee534044fa5135c757e18b9bca4dbde6aa7b6fcb1ecced492015`. Its 21 members contain status, ten DONE records and ten FP16 checkpoints. Each archived preflight records ten passes. Every checkpoint loaded strictly into its original FP32 model with tied embeddings, finite weights and matching parameter counts. The v4.0 replay at `d0c617b4` uses the model and judge code of training commit `95cca694`. The newer v4.1 judge has different tests.

All **1,600 saved correctness flags** matched. Each replay yielded the same 5 passes, 9 failures and zero adapter errors. Individual verdicts below are reconstructed locally because the ZIP stores counts. A saved flag is a keyed task result. It does not represent an independent trial across repeated fits or multiple renderings. No training, updates, new default, or model promotion.

### The nine Stage 1 failures

| Test | Replayed evidence across ten fits | Interpretation |
|---|---|---|
| I02 | 0/4 exact score dictionaries per fit. Largest absolute score drift 0.000003815. Zero of 40 top choices changed. | Exact hashes detect numerical differences. The strict failure stands. |
| A03 | All three action accuracies were 25%. | The adapter maps both requested modes `mute` and `sham` to `None`. This comparison cannot establish mechanism use. |
| C01 | 0–25% composition accuracy. Nine fits scored zero at depth six. | Even the strongest depth-six score was 25%. |
| C02 | 12.5–31.25% relational accuracy. | Every prompt lost its tail. Repeat with complete inputs before isolating relational ability. |
| C03 | 0–43.75% revision accuracy. | Some deletion probes succeeded. All full revision scores missed 70%, with every prompt visible. |
| C04 | Every fit always chose ABSTAIN, scoring 6/24. | No stake-sensitive action selection. All prompts also lost their tails. |
| C05 | Zero complete four-view groups out of eight per fit. | Individual successes never held across the required edits. Inputs fit. |
| C06 | Clean four-shot gain ranged from −50 to +50 points. | No fit met all three criteria for absolute accuracy, gain and superiority over corrupted examples. Clean four-shot accuracy has only two cases. |
| C07 | 0–25% accuracy in unseen prose. | Native performance was already weak. Every unseen rendering exceeded the input budget. |

The scorer reserves 32 positions for the candidate and one for BOS. The visible prompt is at most 223 UTF-8 bytes. The I03 pass covers eight composition examples. Looking across C01–C06 plus the 16 unseen C07 versions, clipping counts were 4, 16, 0, 24, 0, 6 and 16 respectively. None of the 66 clipped renders created two conflicting labels with the same visible prefix and option set within a panel. The options are still scored separately. Clipping alone cannot explain failure on fully visible C03 or C05.

A04 measures variation in stopping diagnostics. Both architectures mix depth at the final sequence position, and Nova 2 adds its predictive residual there too. The choice scorer discards that last logit when shifting targets. Those two final corrections cannot directly affect this choice score. Auxiliary training may still affect shared weights.

## Matched comparisons

| Scale and seed | Reported steps × batch | Nova 1 saved hits | Nova 2 saved hits | Difference out of 160 |
|---|---|---|---|---|
| S20 / 7 | 8,000 × 48 | 31 | 34 | +3 |
| S20 / 19 | 8,000 × 48 | 25 | 44 | +19 |
| S50 / 7 | 10,000 × 32 | 35 | 31 | −4 |
| S100 / 7 | 12,000 × 24 | 28 | 44 | +16 |

The original Stage 2 run reproduces G01 failure from mixing schedules. In each matched group G01 and G02 passed, while G03 and G04 lacked shared axis reports and sealed cases. The separate S50 seed 19 Nova 2 fit scored 40 with no matching Nova 1. The S50 seed 7 trained sham scored 30 and removes temporal carry from **both** SSM and KV. A 31 versus 30 comparison cannot assign a benefit to either mechanism. Counts are reported training exposure. The loop increments its counter even if AMP skips a step. Realized optimizer updates cannot be independently verified from these files.

## What the models did with one changed fact

Each fit saw the same 420 prompts across eleven tasks. These include familiar planning controls and newly constructed reasoning problems. They are development tests, with no guarantee of novelty for short strings from the training grammar. The three planning conditions enumerate six positions with two states each. Other paired rows use 24 base problems with opposite answers. Direction uses 48 independent draws. No example exceeds 223 bytes. Models receive only prompt and candidates. Counts below pool repeated fits for description. A pair earns credit only when **both answers are correct**.

| Task | Correct answers | Complete pairs | What changed |
|---|---:|---:|---|
| Adjacent key | 120/120 | 60/60 | Pick up or move right |
| Same facts in reverse order | 16/120 | 1/60 | Only field order changed relative to the preceding row |
| Key to the left | 120/120 | 60/60 | Same grammar with leftward movement |
| Latest target write, one later distractor | 159/480 | 38/240 | One target value |
| Same write, nine later distractors | 75/480 | 4/240 | Same irrelevant ending in each pair |
| Distant write with keys renamed | 89/480 | 3/240 | Prefix changed from k to v |
| Two table lookups | 105/480 | 3/240 | One entry in the first table |
| 64-bit parity | 243/480 | 3/240 | Flip a selected bit |
| Evidence or abstain | 240/480 | 0/240 | Add a verified label to a noise task |
| Positive and negative answer codes | 246/480 | 27/240 | Swap the meanings of A and B |
| Direction | 464/480 | — | New trajectories under the same generator |

**Shortcut controls.** Both training seeds' original T3 and T8 panels are solved 32/32 each by always abstaining on T3 and reading the intervention budget and sign on T8. All fits always abstained even with a verified label. This probes instruction following under conflicting template cues. On the new codebook test the two S20 hybrids got 32 and 35 of 48, yet neither got any of the 12 positive effects with reversed codes correct. Neither S50 nor S100 reproduced the S20 advantage. Giving the first lookup result without composing the second earned 14/48, matching the best fit. The independent test parser verifies all 48 labels. Parity decisions changed on just three of 240 relevant flips.

**A surviving skill.** Models scored 44–48/48 on fresh direction cases. Persisting the last rounded change earned 36, moving toward zero earned 40, and using the displayed sign including negative zero earned 42. Applying the generator equation to rounded numbers earned 45. The labels use full precision. The models exploit something beyond these simple direction heuristics on this sample. Transfer to different dynamics remains open.

**Uncertainty.** The JSON reports Nova 2 minus Nova 1 in percentage points and 95% percentile intervals from 4,000 resamples per task and comparison. Both sides of an edit travel together. These intervals describe sampled cases conditional on two fitted models, exclude training-seed uncertainty and have no correction for multiple comparisons. Distant recall differences were −8.33, 0, +8.33 and −2.08 points in the matched order above. No general winner follows from this evidence.

### What KV actually changed

On the five standard Nova 2 fits, disabling the whole KV branch changed scores by more than 0.00001 on every one of the 60 original T6 direction evaluations. It changed **zero** top choices there. T6 draws only 12 trajectories per training seed. Its zero accuracy delta misses behavior on memory questions.

| Intervention | Memory choices changed / 720 | Intact hits minus intervention hits, recent / distant / renamed | T6 choices changed / 60 |
|---|---:|---:|---:|
| Zero KV | 127 | +5 / −9 / +1 | 0 |
| Keep only current-token KV | 249 | +3 / −10 / −4 | 6 |
| Zero SSM | 520 | +25 / −23 / −24 | 30 |
| Zero attention | 583 | +24 / −22 / −20 | 29 |

The current-token probe runs the identical KV module on each position as a length-one sequence, preserving its local transform. Removing a branch at inference can shift the entire representation. These rows measure sensitivity and cannot recover the effect of retraining without that branch. Every intervention restored the weight digest and the final intact T6 rescore exactly.

With the target far back, models copied the deliberately wrong final write on 290/480 trials. The exponential KV factor alone halves every 4.60–5.02 byte positions across the standard hybrids. Content scores, gates, normalization, attention and other layers also matter. The measured decay suggests testing a longer write lifetime. It does not establish the cause of the errors.

## Limits and next decision

* All checkpoint causal probes gave zero future leakage. A separate full IVIL hook check on trained Nova 1 S20 seed 7 reported ALG07 with infinite gradient magnitude ratio. The diagnostic returns infinity when just one task gradient exceeds its threshold. The adapter rejects that value. This remains an instrumentation issue. The narrower replay gate and Stage 1 do not resolve it.
* The frozen Nova 2 S100 checkpoint triggered ALG06 at the probe's fixed 0.0003 learning rate with ηλ = 2.2953. Its training schedule peaked at 0.00015. This blocks reuse under that probe setting and does not establish that the original training diverged. No further training ran. The ZIP lacks optimizer state for exact continuation.
* The original archive failed `verify-campaign-bundle --require-confirmation` on missing synthesis, Gauntlet scorecard, obligation ledger and confirmation receipt. Local replay cannot supply the original missing evidence. Peak allocated GPU memory across both passes was 1,494 MiB. The highest temperature at recorded probe boundaries was 60°C. These are sampled readings on a laptop RTX 4050.
* **Next experiment** — keep S20, freeze the evaluation, and change one training factor at a time. Compare original examples against shuffled field order plus balanced distractors. Then compare ordinary KV with a longer decay and a trained local-only KV control while leaving SSM temporal. Use equal token exposure, multiple seeds, held-out key names and lengths, and both-sides-correct as the primary endpoint. Require an improvement on distant edits without a loss on familiar direction or planning. Repair the A03 contract and test score-path coverage separately before interpreting a new judge.

## Run locally

The app loads two checkpoints at a time on CPU. Launch `python -m tools.nova12_lab --open --archive PATH_TO_ZIP` from the repository. It listens on `127.0.0.1:8712`. Scores are length-normalized log probabilities including EOS. Select the next example to see the paired edit. Custom prompts are ungraded. The source ZIP remains external.

For historical reproduction use a clean separate worktree based at `d0c617b4`. Copy `janus_nova_two/archive.py` and `tools/nova12_*.py` from this audit into it. Use the original CUDA environment, limit CPU libraries to one thread, run the project preflight and native audit, and use a fresh external output directory. The runner checks v4.0 and reuses completed job files on interruption. Run from the worktree root.

```powershell
python -m tools.nova12_audit OUT --archive PATH_TO_ZIP --phase replay
python -m tools.nova12_audit OUT --archive PATH_TO_ZIP --phase panel
python -m tools.nova12_summary OUT OUT/audit.json --archive PATH_TO_ZIP
```

Replay reconstructs Stage 2 from saved outcomes and separately verifies those flags using the loaded models. The added panel never feeds back into the original leaderboard. Keep v4.1 results separate.
