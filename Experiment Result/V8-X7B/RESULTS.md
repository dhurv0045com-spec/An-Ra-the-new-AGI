# X7B reconstruction of the owner’s X7 run

**4 December 2026.** This report covers frozen-checkpoint measurements and engineering qualification. The nine imported training results came from X7. X7B treatment effects and T4 performance await owner execution.

## What the zeroes concealed

Three S20 specialists earned zero on the broad development measure. Each answered **64/64** on probes drawn from its own belief recipe. Replaying 16,384 training rows exposed the problem with interpreting that number. They contained **160 distinct public prompts**, and every one of the 64 probe presentations was present in training. The panel itself contained 46 distinct prompts. Its accuracy establishes that the checkpoints can emit the expected decisions on familiar inputs. It supplies no independent generalization evidence.

| Frozen seed-7 checkpoint | Familiar recipe, exact / 64 | Familiar priors, novel costs, exact / 20 | Novel priors and costs, exact / 32 |
|---|---:|---:|---:|
| Broad CE | 0 | 0 | 0 |
| Action margin | 64 | 12 | 8 |
| Adaptive margin | 64 | 12 | 8 |
| Step utility | 64 | 16 | 8 |

All three specialists got **both sides of the decision boundary right in only 2/16** novel-prior pairs. Each prediction was generated from the public prompt. The target was checked independently by comparing expected utilities for observing, answering and abstaining. Changing the request while holding the checkpoint fixed demonstrably changes success. These measurements leave open whether restricted training support, the objective, numeric representation or their interaction produced the behavior. In particular, the broad CE row had different training data. The highest-value next comparison is the missing **belief-recipe CE** versus each specialist at fixed exposure and budget, followed by the mixed-recipe controls across seeds. [Raw inference and denominators](FROZEN_PROBE.json)

## Where composition first diverged

Among 1,712 baseline failures with the correct operation and valid grammar but incorrect payload, **1,226 first diverged at payload byte zero**. In the C04 compositional instruction subset this happened in **256/256** such failures. Supplying the correct answer prefix during frozen inference still produced the wrong first payload byte on 12/12 sampled C04 failures. Under correct subsequent histories, the model predicted 131/233 later bytes correctly. Late autoregressive drift alone cannot explain those 12 errors.

A separate clause intervention produced **0/16 fully correct** in every condition. The first action was correct on 0/16 original prompts, 4/16 after omitting the tested clause and 3/16 after moving it last. Fifteen original prompts were unique. The short command probe had just one unique original and cannot support an accuracy estimate across commands. **CAUSE UNRESOLVED.** The priority comparison is accurate primitive execution versus composition at fixed vocabulary, then conditional second read versus a parameter-matched parallel read. Test the lesion on the same examples. [Clause interventions](SCAN_PROBE.json) · [Teacher forcing](FROZEN_PROBE.json)

## Exposure and timing

Replaying the broad baseline’s data generator reproduced its recorded exposure digest. Of 16,384 training views, 15,081 had distinct public prompts. Two C01 development views matched a training prompt verbatim. On the 5,632 development views audited, no prompt exceeded the tested context allowance and no target exceeded its public decoding bound. The expected answer payload occurred as a substring of the prompt in 3,260 views. A substring match alone cannot establish a copying strategy. Report the overlapping views separately in sensitivity analyses. All retrospective probes used development or independently constructed public cases. [Exposure receipt](EXPOSURE_AUDIT.json)

The old notebook had an effective 285-minute limit. Archive member timestamps span **17,104 seconds**. Across five fixed pairs, completion gaps totaled **5,492 lane-seconds**, about **16.1% of available two-lane time**. The old dispatcher waited for both workers before assigning the next pair. Nine completed fits recorded 12,996 optimization seconds and 13,596 iteration seconds against approximately 23,984 seconds of worker residence. Startup, evaluation, synchronization and storage share the residual. There is insufficient historical instrumentation to attribute it among those activities. X7B refills a free lane immediately and collects lane events and sampled device utilization. Its end-to-end speedup remains unmeasured. [Wave reconstruction](TIME_AUDIT.json)

## What carries forward

Nine complete checkpoints qualify for historical reuse after identity, exposure and artifact checks. GrammarCE reached update **917/1,024** and has its optimizer, scaler and RNG state. Its remaining work uses the immutable X7 worker. A representative CPU interruption/recovery test compared every final model tensor against uninterrupted execution. Exact continuation of the actual historical GPU stream needs a compatible Kaggle runtime. Four X6 donor leaves were identified by their published hashes. [Migration and checkpoint digests](MIGRATION.json)

The original archive SHA-256 is `860c10ed1a1593163fc4a6deb0f423263c794514b680f1d5a9ac8ba99e2f42dd`. The X7 source is `57a6ed2b49b6de72478b2121c57037e315d3f188`. The original protocol digest is `e7683ef4731726aa7e5282121bae180bfb0500a00c79c3e0d9e793f5f6796901`. Raw weights remain in owner custody. [X7B launch and decision guide](../../research/x7b/EXECUTION.md)
