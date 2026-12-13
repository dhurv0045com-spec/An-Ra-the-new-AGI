# Run V9.1 on Kaggle

[Notebook](../../notebooks/ELENDRIL_V91_KAGGLE_T4X2.ipynb) · [Study and decision rules](PROGRAM.md) · [Palantiri feedback](PALANTIRI_FEEDBACK.md)

**Owner run reviewed 13 December 2026.** [V9.1 results](../../Experiment%20Result/V9.1/REPORT.md) cover the completed required study and 12 optional fits. The commands below preserve the original launch and recovery procedure.

1. Import the .ipynb into a new Kaggle notebook. Enable Internet for the pinned GitHub checkout. The first run needs no dataset or previous weights. Do not attach V9 outputs.
2. Run All with `OWNER_AUTHORIZED = False`. Expect the Palantiri doctor, 110 registered fits, then `Preflight finished. Zero research jobs launched.` The flag is in the first code cell.
3. Select GPU T4 ×2. Set only `OWNER_AUTHORIZED = True`. Save Version with Run All. Leave 600 minutes unchanged. The script requires exactly two visible T4 devices, runs four isolated checkpoint probes and proceeds automatically on success. A worker sees only one physical GPU. Failed probes block training.
4. Watch `V91/RUN_STATE.json`, wave logs and `V91/progress/`. A rolling archive may describe an earlier snapshot while work continues. Use the final printed hashes after the last cell. Download `V91/ELENDRIL_V91_ANALYSIS.zip` and `V91/FINAL_STATUS.json` for analysis. Keep `V91/ELENDRIL_V91_FULL.zip` for recovery and model inspection. Preserve the SHA-256 sidecars.
5. For PARTIAL, check failures and the pending lists. In a fresh session attach the previous saved output containing the FULL file with its original name. Run this **same pinned notebook**. One FULL is discovered automatically. If several are attached, set `RESUME_INPUT` to the exact FULL file. A live session uses its existing state first. A different source, protocol, damaged evidence or incompatible active runtime fails closed. Never continue training from the analysis ZIP or final inference weights.

## Runtime and completion

The first cell starts the clock. Training and confirmation share 575 minutes, with 25 more budgeted for export and verification. This is a scheduling target. A slow final write may run over, or low disk space may end admission early. The [V9 timings](../../Experiment%20Result/V9/COMBINED_RESULTS.md) of .168 and approximately .217 seconds per successful S9 and S20 update imply about 5.35 ideal dual-GPU training hours for the required cohort and 2.47 more per optional block, before validation, checkpoints, ZIPs and setup. The entire queue at those rates exceeds 12 hours. V9.1 uses measured waves and time-limited exact continuations to spend the remaining budget. No idle padding, score-dependent stopping or automatic second session.

- **COMPLETE** requires the 80 required fits, 25 confirmations, obligation checks and delivery. The scientific decision in PRIMARY.json can still be negative. `optional_pending` lists unfinished extensions. Only `all_registered_complete` means all 110 finished.
- **PARTIAL** preserves verified results and any active training slots. A time slice that ends at update 1,000 of 8,192 is still pending. No cross-arm effect is calculated for an incomplete five-seed comparison.
- Writes use two live checkpoint generations every 128 successful updates and at cooperative stops. FULL includes the latest good active generation, completed inference weights and evidence. A hard VM loss can erase live progress since the last saved export. No cloud persistence outside Kaggle is implied. The coordinator targets snapshots at 20, 50 and 80 completed fits and at session exit. A resume or short wave may skip a count. Low disk is a legitimate stop condition.

## Verification record · 12 December 2026

Source `048e551d718e991de0567a2ac63cc8bfba9f9e36`

Protocol `38398682fa9d304a8ad531cbe22aba2efed61c77cc1f2ecc0d0e8eb7b20f3c04`

Notebook SHA-256 `cfc42838b5abee1714f057ebb25fccfb898f8047cc469df78cb9c40202ddb936`

59 targeted CPU regressions passed. The nine V9.1 tests passed again after hardening the disposable checkpoint probes. Interrupted tiny-weight identity, corruption fallback, partial and synthetic complete bundle round trips, coordinator ordering, pinning, simulated device checks, generated launch commands and negative evidence tests are covered. S9 matched (8,955,848 parameters) and S20 value (19,878,344) produced finite CPU inference outputs. A generator-only pass over one stream per block and seed checked 2,293,760 presentations, batch sizes, price support, prior partitions and parsing. The standard solver recovered all 16 designed crossover points in each diagnostic split. The notebook passed nbformat validation, deterministic byte regeneration and a real checkout with all cells executed in disabled mode. These checks establish no learning result.

From the pinned checkout, cold replay uses saved logits and outputs with regenerated evaluation tasks. It does not run the neural network.

```bash
python -B -m experiments.v91.rescore ELENDRIL_V91_ANALYSIS.zip 048e551d718e991de0567a2ac63cc8bfba9f9e36
python -B -m pytest -q tests/test_v91.py
```
