# Xavier 2 — continual learning and protected decisions

Xavier 2 integrates the earlier Hexcore mechanisms in a single observation loop. It loads the Xavier 22M pilot and retains its 22,086,149 trainable parameters and 940 frozen encoder parameters. This iteration learns online through verified records and rebuilt class prototypes. The Transformer weights remain unchanged. This is a four-state research model with 16 floating-point sensor inputs. It does not demonstrate general intelligence.

## Run locally

Extract the standalone package and run the following with PyTorch installed. The demo selects CUDA when available. On the test machine Python 3.14 has CUDA PyTorch. The ordinary python command also works on CPU.

    py -3.14 -m research.green.xavier2_demo Xavier2-22M.pt

The demo performs inference, clean acquisition, zero-question reuse, source screening and shortest-path execution in memory. To save session changes use model.save(path). Load with Xavier2.load(path).accelerate("cuda") or omit accelerate for CPU. The local checkpoint SHA-256 is 481B7D31F0424E5FEA3E70E0E4AE5CBA6690F0E97C589D4AFDB9703974FCD929.

## What changed

- step(view) combines neural context discovery, protected recall and prototype inference. Prototypes average four-channel measurements by verified state output and adjust neural proposals on misses. The assumed variance 0.09 is specific to the pilot sensor. No second copy of the archive persists.
- step(view, ask=clean) reuses an exact verified record, checks one state on a strong unambiguous route, or buys up to four outputs for acquisition. A contradiction reuses the first label. One agreeing answer is provisional. Use audit=True to challenge pinned records. Conflicting verified pins enter quarantine.
- Explicit clean budgets of one to three prioritize guarded transfer from nearby verified observations, then buy high-risk labels. Four enables full acquisition with exact novelty detection. memory.screen can stop early for membership alone. The original clean acquisition, consolidation, novelty and correction APIs remain available.
- memory.feedback takes five reports and independent ground truth. step(view, panel=ask) uses adaptive source ranking, shared-error grouping and robust novelty screening. Supply verify for external monitoring. Use consult on batches for rotating audits. Single-row monitoring restarts the audit schedule at state zero. No panel vote writes a skill. Without verified source history the adaptive path abstains.
- plan searches for a shortest sequence of supplied operators to reach a target state. execute validates all four starts. Unknown transitions cannot authorize a plan. execute_events retains the typed stack, deletion and overwrite behavior. These are exact finite-state operations.
- guard_revision(previous, proposed, ask, budget) asks one clean question per changed complete proposal when budget allows. Keep previous answers externally if this protection is needed. A truthful answer prevents replacement of an entirely correct rule. It cannot guarantee the replacement is correct when both candidates are wrong.

## Memory policy

The original bank uses the same consolidation and candidate regeneration, with up to 205 neural routes. A separate bounded archive holds up to 4,096 float32 observations with int16 rule codes, including quarantine markers. This separates exact recall from route capacity. The conservative persistent memory ceiling is 284,672 bytes excluding neural core, working space and user-held prior answers. Older pins migrate without sacrificing route slots. Beyond route capacity exact records can still be added. When both stores are full an additional rule may be temporary only. No eviction is used. There are only 256 distinct four-state rules. Archive size counts observations, not distinct skills.

## Local experiment

The NVIDIA GeForce RTX 4050 Laptop GPU ran inference on the neural core. Protected memory and control operations stayed on CPU. On 384 examples, CPU and CUDA differed by a maximum 0.000641 in raw logits and agreed on all 1,536 final state outputs. Peak PyTorch allocated CUDA memory was 124,312,064 bytes. This was a small local inference compatibility and online memory test, without GPU weight training or a qualified accelerator benchmark.

The model began with 16 verified examples. We added 256 examples from a separate seeded draw, each with four clean labels. All 272 exact observations survived reload. The bank reached 205 routes. Persistent adaptive memory reached 32,260 bytes. Held-out exact counts after 16, 64, 128 and 256 additions were 352, 353, 350 and 351 out of 384 versus 347 initially. More records did not consistently improve accuracy. See [local results](local.json).

Eight additional synthetic draws of 256 examples each gave these [paired results](followup.json).

| Policy | Exact / 2,048 | Extra clean questions on evaluation |
|---|---:|---:|
| Original Xavier pilot |1,820|0|
| Expanded memory without prototypes |1,807|0|
| Xavier 2 with prototypes |1,858|0|
| Xavier 2 with previous answers and revision checks |1,889|104|

Xavier 2 repaired 69 errors and lost 31 previously correct answers on fresh, unpinned observations. The optional revision check preserved all 1,820 correct answers on this comparison. It was added after seeing these regressions and evaluated on the same examples. No independent confirmation is claimed. The baseline and new core parameters were checked for equality. The added 1,024 clean acquisition labels are a real cost. This result does not imply general freedom from forgetting, superiority to all simpler baselines, or resistance to arbitrary false evidence.

## Reproduce from the repository

Use the original local Xavier pilot checkpoint or generate it with the Xavier pilot command. Omit the final cuda argument to run the comparisons on CPU.

    python -m research.green.xavier_pilot original.pt pilot.json
    python -m research.green.xavier2_trial original.pt second.pt local.json cuda
    python -m research.green.xavier2_compare original.pt second.pt followup.json cuda
    python -m unittest tests.test_xavier2 tests.test_xavier tests.test_source_trust tests.test_robust_novelty tests.test_novelty_memory tests.test_transfer tests.test_self_correction tests.test_consolidation tests.test_neural_memory

All 49 regression tests passed. Remaining evaluation priorities include new sensor families, calibrated purchase costs, unexpected rule changes, repeated independent drift tests and randomized audit schedules.
