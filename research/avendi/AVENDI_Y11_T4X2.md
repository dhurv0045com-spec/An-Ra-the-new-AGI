# Avendi Y11 on two T4 GPUs

[Open the self-contained notebook](../../notebooks/AVENDI_Y11_T4X2.ipynb) · [Original hypotheses and thresholds](AVENDI_V8_Y11_PLAN.md)

## Run and recover

Select GPU T4 ×2 and Run All. A fresh run needs no dataset, credentials, Internet or TPU. The first code cell writes Y11_LAUNCH.json and prints the two GPU names. Check for GPU_CHECK_PASSED and later for job names with step counters. A saved version with conversion logs alone has no training evidence.

The notebook budgets 660 minutes, reserving the final 30 for export. Monitor actual tokens/s. Finishing within one session needs about 52,900 tokens/s per card throughout the available training window plus headroom for probes and I/O. Throughput is unmeasured. If status is PARTIAL, save AVENDI_Y11_T4X2_FULL.zip and attach it to a fresh run of this same notebook. The launcher accepts the original archive or the extracted AVENDI_Y11_T4X2_FULL folder. Only use your own trusted FULL archive. Exact optimizer recovery uses PyTorch serialization. TPU checkpoints and different versions are incompatible. Temporary files can be lost on abrupt VM termination before export.

SCREEN_VERIFIED in Y11_LAUNCH.json means the four-job screen and independent recomputation of its prediction metrics finished. Share AVENDI_Y11_T4X2_EVIDENCE.zip for analysis. Keep FULL for weights or recovery. SUMMARY contains stage2.json and both GAUNTLET scorecard formats. Partial runs label absent campaign results NOT_RUN. Scientific confirmation and promotion remain pending.

## Matched science

Four models each have 49,955,328 parameters. The decoder reuses the frozen Y11 PyTorch mirror with individual layer parameters to avoid stacked gradient allocations. Both arms share initialization and stream within each seed. GPU 0 runs plain-7 then induction-19. GPU 1 runs induction-7 then plain-19 on an uninterrupted run. Single-job continuations can use the first free lane. The accelerator change uses CUDA FP16 autocast, FP32 master weights and scaled AdamW updates. Eight microbatches of 64 sequences form one 512-sequence update. The same batch is retried if overflow skips an update. The learning rate follows the absolute update index. Snapshot files include optimizer, scaler, RNG, stream cursor and ownership.

Each fit consumes 15,246 successful updates × 512 × 128 = 999,161,856 targets. The total of 3,996,647,424 counts paired exposures. The roughly 20 tokens per parameter budget is a heuristic. No new claim of synthetic compute optimality is made. Compare arms within this GPU protocol, since numeric trajectories can differ from the TPU implementation. The original Y2 counterfactual cells and all seven Y11 views are retained. Native headline metrics use unrestricted symbol predictions.

## New feedback probe

On an additional split of 64 graph families at each depth 1, 3, 8 and 12, compare the direct answer with repeated one-hop queries. Feed the top predicted symbol back as the next key, even when it is wrong. A separate diagnostic supplies the correct prefix. A negative control begins from the opposite query on the same graph. The views share parents. Compare full-family accuracy, step accuracy and the fraction still correct at every preceding step. Direct and feedback inference use different compute. A gain supports a repeated-inference strategy, without proving superior efficiency or a learned internal circuit.

If oracle-prefix accuracy stays high while free feedback deteriorates, earlier mistakes propagate. If both collapse, inspect one-step retrieval. If changing the starting key preserves apparent success, investigate a shortcut. These are exploratory outcomes. They cannot override a failed registered decision.

## Branch provenance and limits

- anra-hexcore at 60e1e673 informed the discrete feedback comparison through Magneto/ITERATION_4_ELENDRIL_V94_HITCHHIKER_Y10_SYNTHESIS.md. This study tests predicted symbols on graphs. It does not transplant the entire Hexcore architecture.
- Elendril at a42fbf14 informed isolated worker processes and separate recovery artifacts through experiments/v95/campaign.py and delivery.py.
- palantiri at 4d6d8d2a supplies V9.5 dual-T4 planning, dispatch multiset checks, exact snapshots, worker isolation and archive verification.
- gauntlet at d78c5957 supplies the unchanged v4 live judge. The V9.5 task-specific world suite uses a different model interface, so Y11 uses the v4 choice contract and its own paired graph panels.

PALANTIRI_FEEDBACK
experiment_id: y11_t4
component: Kaggle offline delivery
gap_or_bug: The generic launcher cannot infer the frozen graph decision rules, offline source closure or session continuation folder.
rule_overridden: Retain the dual-GPU notebook builder and specialize its cells for the self-contained snapshot.
local_workaround: Validate the embedded source digest, isolate workers and verify the prediction archive before marking completion.
suggested_upstream_fix: Expose a reusable offline snapshot and verified resume input hook.

GAUNTLET_FEEDBACK
Live Stage 1 scores candidate strings through UTF-8 continuation likelihood. This synthetic decoder has no general language training. Read those auxiliary controls alongside native graph results. Stage 2 is evaluated separately within each seed because G02 uses the first two reports. The scorecard combines both pairs. No private panel or independent confirmation is claimed.
