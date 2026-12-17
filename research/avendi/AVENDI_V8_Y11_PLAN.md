# Avendi V8-Y11 | Does the question control the answer?

**Status** — Built for a Kaggle v5e-8. No S50 results yet. This is a controlled retrieval study. It does not measure general intelligence.

## Why this experiment

[Y2](../../Experiment%20Result/Avendi-V8-Y2/avendi-frozen-63c10bbd2f/RESULTS.md) found 0/256 fully correct families for every checkpoint at both depths. F00 seed 7 chose the last value on 1,020/1,024 one-hop trials. A 50% cell score can conceal zero key selection. [Y10](../../Experiment%20Result/Avendi-V8-Y10/owner-run/RESULTS.md) showed high graph scores with supplied transitions and excessive sham damage. Y11 provides unordered facts, no intermediate states, and no candidate endpoint mask. It tests necessity by switching the bias off on the trained model and measures damage from an irrelevant edit.

**Prediction** — Biasing two heads toward the token after a prior occurrence of the requested entity should improve paired three-hop family accuracy. A plain model can learn the same behavior, or the bias may only help one hop. Both outcomes are useful. The intervention supplies an explicit equality primitive. A win alone would not demonstrate spontaneous discovery of a circuit.

## Frozen training comparison

| Arm | Seeds | Per-layer attention | Parameters per fit |
|---|---|---|---:|
| plain | 7, 19 | Standard causal attention | 49,955,328 |
| induction | 7, 19 | Add 3 to the score for heads 0 and 1 when the entity at the current position equals the token immediately before the attended position | 49,955,328 |

Initialization, batch order, labels, optimizer, precision and updates match within seed. Same computation graph and changing only a scalar. The pre-softmax multiplier on matching odds is exp(3). Both arms use a 16-layer decoder, width 512, 8 heads, RoPE, RMSNorm, SwiGLU width 1344, tied 256-symbol embedding and output. BF16 products, FP32 residuals, master weights and optimizer. AdamW with betas 0.9 and 0.95, gradient clipping at 1, decay 0.1 on layer matrices, 3% warmup to 0.0005 then cosine to 0.00005.

[Hoffmann et al.](https://arxiv.org/abs/2203.15556) motivate scaling tokens and parameters together. We extrapolate their 1.4T/70B ratio to small synthetic decoders. Each fit uses ceil(20 × 49,955,328 / 65,536) = 15,246 updates of 512 sequences × 128 next-token targets. **999,161,856 tokens and 62,447,616 answer targets per fit**, 3,996,647,424 tokens total. Within-seed streams repeat across arms. The token count is exposure, not unique information. The weighted objective and synthetic distribution make compute optimality unknown. There is no scaling-law fit.

Each item samples 48 distinct IDs from 16–255, connects a cycle and independently shuffles its 48 key-value rows. Eight distinct starts request depths drawn from 1, 2, 3, 4, 6 and 8. Sequence layout is BOS, 96 fact tokens and eight groups of depth, start, answer, separator. The BOS is excluded from targets. Every answer has weight 8 and every other target weight 1, divided by 184. At evaluation only the first query is present. Counter-based batch addressing uses seed and absolute update. No uploaded data, pretrained weights or network access required.

## Reading the evidence

After every receipt is present, reload the weights. Each depth (1, 3, 8 and unseen 12) has 256 parent graphs with starts 24 links apart. Query both starts, exchange terminal destinations, then query both again. A separate iterative lookup solver checks the four labels. Require all four unconstrained top-1 symbols correct. Report cell accuracy, query and swap responsiveness, last-row copying and loss of previously correct cells.

Seven views share each parent. Random and reversed order, cyclic renaming, unrelated-edge swap, moving path A's terminal row to last and first, and a compact view keeping only the two paths. The last view recreates the logic of Y2 with a new encoding. Its short length is out of distribution. The random view also runs with the opposite arm's bias and with -3. Each model yields 36,864 predictions. These are repeated measurements on 1,024 parents. Use paired 2,000-draw parent bootstrap intervals per seed and depth. Two seeds cannot quantify population-level training variability.

| Decision | Required in each seed |
|---|---|
| Repair | Induction family accuracy ≥90% in every view at depths 1 and 3 |
| Primary advantage | Random three-hop gain ≥5 percentage points and one-hop regression ≤2 points |
| Dependence screen | Repair, ≥5 points lost disabling the bias at depth 3 and ≤2% conditional sham damage at depths 1 and 3 |

If both models pass repair at ceiling, record the measured advantage and preserve the original threshold. If first/last placement matters, investigate position shortcuts. If toggle helps plain immediately, quantify inference-time assistance separately. If compact fails while full succeeds, train variable context lengths in a future matched comparison. Depth 12 is extrapolation, never a rescue for a failed primary. No Y10 register recovery, private confirmation, or HEXCORE integration is claimed.

## Operating instructions

Import [the notebook](../../notebooks/AVENDI_V8_Y11_TPU_V5E_8.ipynb), select [TPU v5e-8](https://www.kaggle.com/product-announcements/607202), Run All. The embedded source is checksum-pinned. The image must supply JAX with TPU support, NumPy and the Python dependencies of Palantiri including PyTorch. [JAX pmap](https://docs.jax.dev/en/latest/_autosummary/jax.pmap.html) averages gradients across eight chips on [one host](https://cloud.google.com/tpu/docs/v5e). Each device sees 64 different sequences per update. No CPU or GPU fallback. The 525-minute budget includes a 45-minute export reserve. A single-session finish requires roughly 139k sustained tokens/s plus overhead. Check actual throughput. A sudden runtime eviction before export may lose temporary checkpoints.

Only SCREEN_COMPLETE plus successful prediction replay indicates a finished screen. Read FINAL_STATUS.json. Download AVENDI_V8_Y11_EVIDENCE.zip for analysis. It includes raw predictions, training traces, decisions, parent intervals, digests and qualification. FULL adds final weights and any unfinished optimizer state. On PARTIAL attach the one FULL zip to the same notebook in a fresh session. Keep source and software versions fixed. Completed weights are for evaluation, never exact continuation. The custom verifier can also run via python -m experiments.avendi_y11.verify PATH_TO_EVIDENCE_ZIP from the matching source. It recomputes scores and decisions from predictions without retraining. It does not authenticate the producer or independently regenerate model outputs.

## December 18 upgrade | GAUNTLET v4

Use the current notebook for fresh runs. Older FULL archives remain tied to their original source. The architecture, matched seeds, batch size, objective, budget and three decision rules above are unchanged. The eight JAX replicas receive disjoint interleaved indices. This can change floating-point reduction order relative to the original notebook. Both arms use identical sharding.

The Palantiri TPU builder embeds a local source ZIP snapshot. Startup runs the shields, public selfcheck, 28-test calibration and strict TPU source audit. The actual accelerator check happens in JAX. Each arm must then pass a scaled CPU u0000 recovery fixture, a full-width initialization comparison and all ten v4 Stage 0 tests. L01–L03 probe head-level CE gradients, weighting and batch decomposition. The JAX and Torch initialization logit cosine threshold is 0.995. The comparison is approximate because the mirror uses FP32. Per-fit SHA checks cover every replica at entry and exit. The compile guard tracks shapes only. XLA compilation counts on the target device remain unmeasured.

After native scoring, Stage 1 uses a CPU mirror of each frozen checkpoint. It scores UTF-8 candidate continuations by mean conditional log probability with left truncation to the 128-token context. These text probes are out of distribution. They cannot replace the native symbol-family decisions. Stage 2 runs separately per matched seed. The G02 paired comparison uses the native three-hop random-view family outcomes. No private panel is supplied. G04 does not establish independent confirmation.

Read the stage JSON in EVIDENCE and the per-seed scorecards in v4-7 and v4-19. Each Y11_<arm>-<seed>_V4.zip includes the numeric checkpoint and a standalone mirror loader. Adapter errors block completion. Ordinary test failures remain in the reports. Only use FULL from this exact notebook for continuation.

## PALANTIRI_GAPS_AND_OVERRIDES

PALANTIRI_FEEDBACK
experiment_id: avendi_y11
component: accelerator lane and checkpoint format
gap_or_bug: TpuStepEngine expects PyTorch tensors and performs host scalar reads in its optimizer loop. It cannot resume the JAX AdamW state.
rule_overridden: Path 2 keeps JAX pmap for the eight-chip collective and uses the TPU builder with an offline launcher. The CPU mirror runs in a separate process to avoid competing for the TPU runtime.
local_workaround: anra_v5.palantiri.tpu supplies synchronous optimization and atomic numeric checkpoints. Palantiri controls admission, obligations, seal, notebook construction, archive export and verification. Use the Y11 verifier for prediction replay.
suggested_upstream_fix: Add a hardware-tested v5e-8 runtime profile and a JAX state-provider bridge. Test a second workload before declaring general support.

GAUNTLET_FEEDBACK
Public D01 and D06 qualify a sample of the dataset. The v4 CPU mirror adds stages 0–2 with an explicit choice_scorer contract. The frozen scorer does not establish this custom integer decoder's private performance. The deterministic study panel is a screen. Independent confirmation remains pending and the lock stays sealed. Before promotion use a separately authorized compatible Gauntlet adapter and fresh private panel with cold checkpoint scoring.
