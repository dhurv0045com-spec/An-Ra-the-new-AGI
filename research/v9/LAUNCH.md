# ELENDRIL V9 | One notebook for all 110 fits

**Owner run completed 12 December 2026.** See the [combined results and checkpoint audit](../../Experiment%20Result/V9/COMBINED_RESULTS.md) for measured timings, failed qualification and next steps. The release checks below describe the pre-launch state.

[Open the combined Kaggle notebook](../../notebooks/ELENDRIL_V9_ALL_KAGGLE_T4X2.ipynb) • [Research design](PROGRAM.md)

Use this release for a new campaign. The four original notebooks below remain available for reproducing the earlier release. Their FULL archives use a different source pin and checkpoint format.

1. Import **ELENDRIL_V9_ALL_KAGGLE_T4X2.ipynb** into Kaggle. Turn Internet on. Start without inputs. The default `OWNER_AUTHORIZED = False` runs the pinned checkout, Palantiri doctor and public checks only.
2. Select **T4 ×2**, change `OWNER_AUTHORIZED = True`, then Save Version with Run All. Each stage checks both GPUs, reloads canary checkpoints, and admits work against the same 660-minute clock. The scheduler reserves the last 35 minutes for exports. A1 → A2 → B1 → B2 advances automatically after verification. The 11 hours are a planning budget. Actual throughput, disk availability and export duration can require another session.
3. Under Output → **V9**, check `FINAL_STATUS.json`. Require `delivery_verified`, `status = COMPLETE`, 110 completed IDs, zero pending confirmations and `study_complete = true`. A successful notebook exit can also indicate a valid PARTIAL delivery. In that case attach the previous saved output containing **ELENDRIL_V9_FULL.zip** to the same notebook in a fresh session. Set `RESUME_INPUT` to its exact path only if multiple archives match. No other input is required.
4. Keep the FULL and its checksum. Return **ELENDRIL_V9_ANALYSIS.zip** and **FINAL_STATUS.json** for review. Each stage replaces the prior verified pair of archives. The FULL carries final model weights and receipts for all completed fits, plus the latest exact training checkpoint for every interrupted fit. Completed optimizer states are retired after verification. The `progress/` directory holds individual new receipts. Receipts alone cannot restore training. Abrupt VM loss can lose work since the last saved FULL.
5. Source `66c9cfbea832cd97a3a7b433afb86075e39cbb10`. Notebook SHA-256 `2b0f96db673ff38a67927fd1097cdc58e68d925b09108cea21dea1f31d73e31c`. Rebuild and rescore from the source commit with

```bash
python -B -m experiments.v9.notebook 66c9cfbea832cd97a3a7b433afb86075e39cbb10 --combined
python -B -m experiments.v9.rescore ELENDRIL_V9_ANALYSIS.zip 66c9cfbea832cd97a3a7b433afb86075e39cbb10
```

The scientific registry, thresholds and five seeds are unchanged. Fifty CPU tests passed, including identical final weights after an interrupted tiny-model update and a simulated 110-fit campaign resumed twice. The exact combined notebook passed a fresh GitHub checkout and disabled-mode run. GPU qualification and research execution are pending.

---

# Earlier release | Four separate notebooks

**Owner decision, 12 December 2026** — Proceed to two-T4 qualification. All four notebooks default to public checks only. No GPU measurement or capability finding yet. The first authorized launch profiles the pending configurations, reloads a checkpoint on each lane and proceeds into training if admission succeeds.

[Scientific rationale](PROGRAM.md) · [Frozen baseline findings](../../Experiment%20Result/V9/RESULTS.md) · [Registry](../../experiments/v9/plan.py) · [Runtime](../../experiments/v9/campaign.py)

## Run in order

| Import into Kaggle | Input on first attempt | New fits | Required cumulative count |
|---|---|---:|---:|
| [A1](../../notebooks/ELENDRIL_V9A1_KAGGLE_T4X2.ipynb) | None, historical support generated in code | 35 S9 | 35 |
| [A2](../../notebooks/ELENDRIL_V9A2_KAGGLE_T4X2.ipynb) | A1 FULL | 35 S9 | 70 |
| [B1](../../notebooks/ELENDRIL_V9B1_KAGGLE_T4X2.ipynb) | A2 FULL | 20 S20 | 90 |
| [B2](../../notebooks/ELENDRIL_V9B2_KAGGLE_T4X2.ipynb) | B1 FULL | 20 S20 plus 10 frozen evaluations | 110 |

1. Import **A1** as an IPython notebook. Turn on Internet for the pinned Git fetch. The public dry run works without a GPU. Leave `OWNER_AUTHORIZED = False` and run all cells to check the source, Palantiri doctor, registry and public panel generation. Dry mode does not validate an attached FULL.
2. To authorize that part, select two T4s, change only `OWNER_AUTHORIZED = True`, then save a version with Run All. Use a fresh session for each saved version. The notebook verifies the pinned source and hardware. A live worker receives exactly one GPU. There is no CPU training fallback.
3. Open Output → `V9A1/` (or the current part). Retain `FINAL_STATUS.json`, both ZIPs and their SHA-256 sidecars. Check `delivery_verified`, `status` and the cumulative count. Launch the next part only after COMPLETE. Attach the preceding saved notebook output as a Kaggle input so its original `ELENDRIL_V9A1_FULL.zip` or equivalent remains intact. Input discovery traverses `/kaggle/input`. Set `RESUME_INPUT` to the exact FULL path if there are duplicates.
4. For PARTIAL, inspect `failures`, `pending` and the session logs. Start **the same part** with its newest FULL attached. Same-part recovery takes precedence. Reuse the same source, PyTorch/CUDA runtime and T4 model. Do not edit receipts, rename a different ZIP or advance from PARTIAL. After B2 require `study_complete = true`, even when the count already reads 110.
5. Return **B2 ANALYSIS + FINAL_STATUS.json** for the main review. Keep **all four FULL archives** for weight-level reproducibility. Each FULL contains cumulative receipts, the current part's latest validated optimizer slots and any locked nominee weights. Older parts' optimizer states remain in their respective FULL files. Save each output before releasing its session.

## Limits and recovery

The 600-minute clock starts in the first code cell. The worker deadline is 35 minutes earlier to leave time for validation and ZIP creation. The launch accepts 60–660 minutes. Four parts are a packaging choice. Hardware profiling, session interruptions or insufficient disk may require more than four sessions. Estimates use measured p90 update time and evaluation time, a 30% time margin, staged export space and a 2 GiB disk reserve. Inspect the session admission plan if zero jobs fit. Profiles are four-update probes in separate temporary storage. They never count toward the 110.

During a live session workers alternate two exact checkpoints every 32 successful updates, on a cooperative time stop and at the end. Recovery validates identity and hashes before loading weights, AdamW, scaler, Python and PyTorch RNG, overflow count, history and the deterministic microbatch cursor. A damaged newest live generation can fall back to an earlier valid one for unfinished work. Completed evidence cannot silently change its checkpoint. Keep the original FULL if a transfer fails. A modified or truncated archive should be rejected. Never feed an ANALYSIS archive or nominee-only weights to training.

Raw working state resides under `/tmp`. A live kernel can reuse that state. A terminated Kaggle VM can lose unpublished work. Only a retained, verified FULL provides cross-session recovery. A failed preflight or export with no verified status is a stop. Keep its traceback and any previous valid bundle. No automatic cross-session upload or guarantee against host termination is implied.

## What the 110 fits identify

The five seeds are 41, 73, 109, 151 and 197. Each fit starts fresh, uses 384 successful AdamW updates at 0.0001 with weight decay 0.01 and two microbatches of eight. The design totals 42,240 successful updates and 675,840 example presentations, excluding canaries and retries. Presentations include repeats. Each update contains eight price decisions and eight composition examples. Within each seed and schedule, stream hashes must agree across treatments.

- **A1 versus A2** compares the original support to paired interventions and high-price stability controls. The seven arms per seed are the original stopping objective, removal of its stopping term, detachment of its encoder gradient, raw text, free linear price effects, a constrained complete price and a cents-only shortcut. Treat schedule effects as bundled changes to sampling and rendering. Compare legacy objectives within their family. The legacy candidate decoder and the new action heads have different losses.
- **B1 versus B2** crosses fixed versus variable training stakes, free versus constrained price effects, and ordinary classification versus an additional crossing-pair margin. The S20 models train from scratch. They do not inherit S9 weights. Test unseen rewards, random prices, equivalent cent notation, dense cost grids, and ordered versus shuffled demonstration curves at 0, 1, 2, 4 and 8 examples under both answer conventions. A structured parser already knows the unit conversion. Invariance to notation alone cannot demonstrate learned arithmetic.
- **Primary question** asks whether restricting price to a negative contribution on QUERY adds value beyond a free price coefficient. The ten A2 free/full models are fixed by identity before training. B2 evaluates them after all 110 receipts. Each of four families has 192 paired parents on the confirmation panel. Four-decimal priors separate this test from earlier two-decimal support and also introduce a renderer shift. The panel is procedurally public. Independent external custody and neural replay remain outstanding.
- **Interpretation** separates improved joint accuracy from a forced trend. Inspect false switches, missed switches, regret, grid cutoffs, composition retention and the per-seed paired gains and losses. A controller trace or a change in the demonstration curve is exploratory. The future two-sensor and transfer program in section C of PROGRAM has no registered fit among these 110.

## Evidence and independent checks

`INDEX.json` contains the full registry. `COMPARISONS.json` contains job metrics, 37 single-factor comparisons when complete and paired full/free validation intervals. Each effect is intervention minus reference. Lower regret, false switches and cutoff error are better. `PRIMARY.json` is the locked contrast with 10,000 paired bootstrap draws for seed, parent and joint uncertainty, plus family, seed and leave-one-seed-out estimates. Require the preregistered joint accuracy and margin in four seeds, a positive joint lower bound, the family floor and at most two percentage points of composition loss before review. Five seeds give limited precision. A negative outcome still completes the study.

The cold scorer reopens the archive in a fresh process, regenerates cases, checks the independent GAUNTLET Bellman solution against generator labels and recomputes metrics from recorded actions. It does not regenerate logits or establish external replication. From a clean checkout of the pinned source, run

```bash
python -B -m experiments.v9.rescore ELENDRIL_V9B2_ANALYSIS.zip 2d677fc2d5d87b10bdabbaa0a18b51069156a366
```

## Release identity

- Source `2d677fc2d5d87b10bdabbaa0a18b51069156a366`
- Registry digest `3e1eb65eea332f7f2633e309350588197b952aeb3eaaf1e999a2c2f2b33a6dd9`
- Rebuild with `python -B -m experiments.v9.notebook 2d677fc2d5d87b10bdabbaa0a18b51069156a366`. Use the pinned source, even if Elendril advances.
- CPU validation included 45 targeted checks and two X9 regressions, real S9 and S20 inference, tiny-model exact continuation and corrupt-generation fallback. Synthetic receipts exercised four-stage recovery and rejection of missing confirmation. All four emitted notebooks also completed every disabled-mode cell in separate local Python processes against the GitHub source, with identical public panel hashes and Palantiri doctor green. No research fits ran locally.

| Notebook | SHA-256 |
|---|---|
| A1 | `94f02a87b093879f73c42a0391b5910680a2e7b3ea4f747b73ccdf099ee0f71c` |
| A2 | `7c43bf0e1434cc655d3af633bc377e5d1ff513be2ddaad2af6945d50a8a49236` |
| B1 | `1b694b30e4c44fda693a9c61a882147279e77ec95ac208a06e8d392440e4577a` |
| B2 | `ebc7e86e2b22252a5e98105864ec67d1c2e0a4416fe43f07cea073dff4afe87e` |
