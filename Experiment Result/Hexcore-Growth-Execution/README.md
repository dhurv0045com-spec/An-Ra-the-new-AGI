# Hexcore after Magneto | Growth, execution and error correction

22 December 2026 · Development evidence only · [Seed tables](TABLES.md) · [Prior Kaggle campaign](../Hexcore-Magneto-Full/README.md)

The next question is whether a learner can acquire an unfamiliar operation without losing earlier skills, then execute that operation repeatedly when one wrong state can spoil the remaining computation. The experiments below isolate three possible failure points. None measures general intelligence.

## Evidence imported from the other branches

- [Elendril VX9.5](https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI/blob/31b11050d4aa0443cdc65a074527c70959d4bffe/Experiment%20Result/VX9.5/WAVES123_REPORT.md) reports 163 of 198 fits. Relative post-processing reached 47.9% with a 15.6-point edge-permutation gap. Learned centering reached 16.7% versus 14.6% unpaired. The dense control edged the gated candidate 41.7% to 40.9%. Primitive replay was promising in A→B. Wave 3 had 34 fits outstanding, including reverse order. Preserve the unpaired, dense, direction and replay controls. Do not transfer the reported ranking to Hexcore without matching tasks.
- [Hitchhiker Y10 owner results](https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI/blob/f9b084554ba0080020fd5765c0ef3266a7a79f2c/Experiment%20Result/Avendi-V8-Y10/owner-run/RESULTS.md) give 62.76% family accuracy for final-vector supervision versus 62.04% for full traces and 28.08% for answer only. [Y11](https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI/blob/f9b084554ba0080020fd5765c0ef3266a7a79f2c/research/avendi/AVENDI_Y11_T4X2.md) supplies a direct versus discrete feedback design with oracle-prefix and changed-start controls. No Y11 owner report was found there. The operator pilot adapts that diagnostic to a four-state system.
- Hexcore base 5488d284 includes Magneto I–V and the repaired full campaign. Its completed GPU run supersedes the earlier CPU-only status in the V9.5 memo. The remote tool tips checked were Palantiri a0f99847 and Gauntlet f3a26b79. Retain their large-comparison stress tests and summary-first delivery for the next GPU release.

## Growth remains active

The [old growth code](../../research/green/growth.py) calls a deterministic early schedule random_growth. It opens channels at zero-based positions 1, 3, 5 and has no replay. Growth_replay opens them at 2, 4, 6 and replaces four of sixteen fresh examples after the first task with the same four bank entries per old task. The earlier 8.66-point gap jointly varied timing, active capacity and data. It cannot identify the effect of randomness.

The new [factorial](../../research/green/growth_factorial.py) trains 14 arms × two task orders × six seeds, 1,024 Adam updates each. Eight synthetic tasks have explicit IDs. Six share two input axes and two use novel axes. All models allocate eight trunk channels and protect the first two after task one. The fixed control uses two active channels throughout. Early has 3,968 active channel-steps versus 3,584 late. Matched samples a schedule with the same activation count and area as late. Area measures exposure to active capacity, not actual compute savings. The dense masked implementation evaluates all channels.

Fresh uses 16 current examples. Prefix and rotate use 12 current plus four old, differing in coverage of a 16-example bank. Residual initializes a new channel along the input-weighted prediction error on those 12 current examples. Sham permutes that error vector. The readout starts at zero. Forgetting is the average drop from immediately after learning to the final checkpoint for the first seven tasks, using the same shifted evaluation examples. The original seed and panel sizes differ, so these results are a new experiment.

**Timing helps, but the preferred schedule depends on which skills arrive first.** Early versus late with rotating replay gained 7.13 points forward and 7.47 reverse, positive on all six seeds per order. In forward order early improved shared accuracy by 14.52 points but lost 15.04 points on the two novel tasks. An area-matched random schedule beat late by 6.14 points forward and 3.04 reverse. Residual initialization trailed ordinary late growth in both orders. Retain the simple initializers.

After seeing these 168 fits, I added 12 exploratory controls with five channels active from the start and rotating replay. Early growth used 22.5% fewer active channel-steps and scored 89.65% versus 87.40% forward. Reverse order flipped the comparison to 84.54% versus 90.89%, losing in six of six seeds. These are two curricula, not twelve independent replicates. The next growth rule should detect unfamiliar inputs before locking the first two channels. Test that idea on unseen task permutations against both early and full-width controls.

## What can a better purchase policy recover?

[Saved-case analysis](ceiling.json) takes the correct answer after the fact and chooses between the stored paid and unpaid predictions. This is an unattainable upper bound on a policy change with both predictors held fixed. Utility subtracts the case price and is optimized separately.

| Joint arm | Actual accuracy | Best available answer | Actual utility | Best available utility |
|---|---:|---:|---:|---:|
| Compact | 68.36% | 75.46% | 0.6379 | 0.6817 |
| S20 | 53.91% | 61.39% | 0.5313 | 0.5590 |
| S50 | 32.14% | 38.06% | 0.3210 | 0.3504 |

Even perfect selection leaves S50 30.30 points behind compact. Hold policy capacity constant while isolating the operator bank. The old generator made every fourth example an erase and every second example reversible, nesting all erases inside the reversible stratum. Its noise also changed with shear. The new panel fully crosses both pairs. Hidden and visible examples share a latent start and program. Only the hidden view needs the paid observation.

## Can a small amount of supervision stabilize execution?

[Operator pilot](../../research/green/rollout_probe.py) trains 24 small neural dictionaries on lengths 2, 4 and 8, for 160 updates each. The model sees the initial state and domain-coded symbols. Terminal supervision is compared with one additional target at step one, a random step or the first predicted error. The latter uses a full trace to select the location and falls back to the last step. It costs more teacher information. Soft execution multiplies distributions. Hard execution feeds back the predicted state. Local accuracy supplies the true prefix. Survival requires every free step to be right.

At length 64 on reversible programs, step-one supervision reached **64.36% hard versus 24.77% soft**. Hard terminal-only reached 33.11%. The random-step and first-error alternatives reached 62.57% and 61.78%. Step-one supervision only sustained the entire correct path on 53.45%. The model can recover a correct answer after an intermediate error. This pilot has known starts, a tiny alphabet and no memory reader. The prior compact snap arm altered the transition bank, so this result cannot be treated as a replication of that comparison.

**A wrong-start test needs a changed target.** On programs containing a collapsing operator, shifting the start by one changed the true terminal state for 1,387, 648, 153, 6 and 0 of 3,072 worlds at lengths 8, 16, 32, 64 and 128. On reversible programs every target changed. Count the underlying worlds once across the four models. At long depths, report changed-target coverage and path survival. An empty changed set has no defined accuracy. Use reversible probes and separately stratified collapse times instead of inferring binding from terminal accuracy alone.

## Limits of redundant computation

Extending Magneto V to a binary absorbing-error model, let p be the per-step probability of corruption and c the probability a step draws one shared shock across three lanes. Other steps draw independently. Steps are independent in time. A stepwise majority refresh survives L steps with probability
`(1 − c p − (1 − c)(3p² − 2p³))^L`.
For terminal voting define `S_k = (c(1 − p) + (1 − c)(1 − p)^k)^L`. At least two lanes survive with probability `3 S_2 − 2 S_3` by inclusion-exclusion.

At p = 0.005 and L = 256, one lane survives 27.71%. Stepwise refresh survives 98.10% under independent errors, 52.18% at c = 0.5, and 27.71% under fully shared errors. These are analytical probabilities. Real learned systems can self-correct or make correlated semantic mistakes. Measure common failures before tripling inference cost.

## Next experiment and stopping decisions

The [proposed grid](plan_next.json) contains 48 compact fits and 96 conditional S20/S50 fits. The [panel generator](../../research/green/crossed_panel.py) passed 24,576 compact forward examples across six lengths, four domains and 16 cells. This is a compatibility check using an untrained model. The grid is a design artifact. No GPU training is authorized by the file.

1. Train the compact grid first. Keep binding and gain objectives fixed. In this grid terminal means no intermediate execution label. Cross the four supervision modes with staged versus fixed adapters. Use the same ordered training worlds within seed, AdamW, 1,024 updates and the existing kernel rates. Log the additional teacher work for first-error scheduling.
2. At evaluation freeze weights, run soft and hard feedback, true prefix, wrong start and post-training symbol permutation. Include a separate panel of unpaired symbol dictionaries. Use fresh world IDs shared across arms. Retain per-step predictions, branch choices, parent IDs, exact edit targets and failures. Keep this new balanced generator distinct from the original prevalence-weighted archive.
3. Primary contrast is step-one versus terminal in the joint arm at length 64 on reversible programs with hard feedback, measuring both original and changed-start answers correct. Predeclare a two-point minimum gain in at least five of six paired seeds with no mean loss of visible utility or increased mean forgetting above two points. Report every seed and all other contrasts as exploratory. Use separate held-out seeds for confirmation. Run conditional scales only after that gate and a measured storage and throughput check.
4. In parallel keep growing on mixed streams. Pair late, matched-random and residual schedules at equal active channel-steps with rotating replay. Keep the control with the same final width available from task one, charge all replay and compare both orders. Track old skill loss at every boundary. Replace explicit task IDs with a learned router and shuffled-router control only after the schedule comparison is stable.
5. For the integrated study, combine a learned graph pointer with the operator dictionary. Compare genuine and permuted edges, paired and unpaired codes, exact and predicted prefixes, and primitive versus whole-program replay in both directions. Keep dense, fixed and random controls. Require a win on unseen compositions at equal total examples and separately report wall time and memory. Preserve Gauntlet live admission, error receipts and independent score replay before any large launch.

## Reproduction

From the repository root with Python, NumPy and PyTorch, create a fresh output directory called run. Use the previously supplied full ZIP for the policy upper bound. Raw data and weights stay local.

```sh
python -B research/green/growth_factorial.py run/growth_results.json
python -B research/green/growth_factorial.py run/wide.json --wide
python -B research/green/rollout_probe.py run/rollout_final.json
python -B research/green/policy_ceiling.py GREEN_FULL.zip run/ceiling.json
python -B research/green/crossed_panel.py run/plan_next.json
python -B research/green/summarize_next.py run
```

These small CPU development probes are diagnostic work outside the GPU campaign. They have no sealed tests or independent Gauntlet qualification. The paired unit is a seed. Repeated steps, views and orders are correlated. The follow-up choices use observed results and require fresh confirmation.
