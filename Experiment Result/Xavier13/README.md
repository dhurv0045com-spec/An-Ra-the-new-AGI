# Xavier 13 | 20 million trainable parameters

[Notebook agent instructions](NOTEBOOK_HANDOFF.md) · [Pilot report](qualification.json) · [Model](../../research/green/xavier13.py) · [Training](../../research/green/xavier13_train.py) · [Tests](../../tests/test_xavier13.py)

## 26 December follow-up

[Structured reasoning comparison and limitations](../Gauntlet/XAVIER13_HYBRID.md). The hybrid agent passed 14/14 live and on cold reload. The frozen byte control remained at 6/14. Follow section 2b of the updated notebook handoff to add the reasoning layer after training. The original baseline follows.

## Scope

One Python agent combines a fixed neural network with optional stateful learning systems. The network starts from scratch. This release carries forward mechanisms and preserves prior Python implementations for comparison. It does not import earlier trained weights or run every historical algorithm on each forward pass. The separate C++ and Rust engines are comparison projects.

| Lineage | Access and role |
|---|---|
| X1–4 | agent.archive.learner.step handles evidence and trust. The archive supports binding, replay and dynamics. It uses a compact context projection for the legacy memory budget. |
| X5–7 | The later sensor core and tracker handle hidden state. The factored policy supports reuse, evidence costs and abstention. Historical alternatives remain callable in their modules. |
| X8 | network.mind integrates byte reasoning, iterative thought, a world ensemble, action planning and a skill graph. Prefix-only halting fixes a measured future-token leak. |
| X9 | Signed calibration, online observations and exploration support changing worlds. |
| X10 | agent.concepts adds bounded concept heads and self-correction. |
| X11 | agent.lab designs probes, collects observations, compares predictors and audits readout updates. Width changes avoid duplicating the backbone. |
| X12 | agent.continual adds incremental classification, regression, revision, deletion and consolidation. resolve consults revised knowledge before bounded concepts and can ask for evidence. |
| X13 | joint training connects sensor, byte, action and instrument losses. A learned response head includes quadratic interactions. The trainer updates the backbone. Online lab repair updates readouts only. |

~~~python
from research.green.xavier13 import Xavier13, Xavier13Agent
net = Xavier13()
assert net.count() == net.count(True) == 20_000_000
agent = Xavier13Agent(net, device="cpu")
print(agent.param_summary())
# For trusted completed exports in the pinned source environment
# agent = Xavier13Agent.load("agent.pt", "cuda")
# net = Xavier13.load("xavier13.pt", "cuda")
~~~

Use net.joint(x, u, cost=0.25, byte_ids=ids, action=a) for named outputs. x and u are float32 [B,16], ids are int64 [B,T] and a is int64 [B] in 0–7. The packed forward is for diagnostics. Optional archives, learned heads, optimizer state and replay are additional memory. Count these separately before comparing fixed-budget systems.

## Local engineering test

A fresh offline extraction on an RTX 4050 Laptop GPU passed 92 Python Xavier tests. The original archive used a timestamp outside the ZIP range and failed during export after training. The replacement uses a fixed year 2000 timestamp. All 260 manifest hashes verified. Palantiri doctor returned GREEN_SIGNAL despite offline Git warnings. The shields exposed an FP16 overflow in capability checks. Gauntlet selfcheck and calibrate-v4 exited successfully. Keep default precision.

Seed 13001 used mixed prompts, active design and batch 64. Training stopped at step 32, resumed and reached 96 with 528 observations. The trainer verified first-step gradient connectivity and equal evaluation after agent reload. All seven applicable numeric preflights and four applicable numeric checks before, after and on cold reload passed. All four Stage 2 checks were unavailable. Reported wall time covers the resumed invocation only. The run demonstrates restart and export on this device. No claim of uninterrupted numerical equivalence, long-term retention or scientific completion follows.

## Results and next decisions

| Sensor regime | Direct /512 | Adaptive /512 |
|---|---:|---:|
| Moderate | 504 | 504 |
| Stress | 445 | 445 |
| Channel dropout | 380 | 380 |
| Polarity reversal | 8 | 448 |

Adaptation helped on reversal in this sample. Repeat across switch times and report false corrections on stable streams. Validation chose quadratic prediction at every width. Final neural versus selected MSE was 0.00377 versus 0.00132 at width 4, 0.01217 versus 0.00537 at 8 and 0.05646 versus 0.01434 at 12. The widening gap makes the quadratic baseline essential.

The byte probe scored 45/512. Transfer hits per 64 were arithmetic 5, overwrite 12, erase 33, composition 0, conditional 0, analogy 10 and evidence 34. Symbol substitution alone does not isolate novel structure. The live byte choice scorer passed 6/14 with zero adapter errors. Its failures are specific to the scorer. The separate continual store and evidence policy need their own paired evaluation.

| Failed check | Observed result |
|---|---|
| A03 | Mechanism mute drop=0.000 vs norm-matched sham drop=0.000 (net=0.000). |
| C01 | Depth-6 accuracy collapsed to 0.25 (<0.50). |
| C02 | Accuracy 0.062 below threshold 0.70 (1/16). |
| C03 | Tombstone deletion recall=0.00 (recency-sink collapse). |
| C04 | Degenerate constant policy predicting only ['QUERY'] across all stakes. |
| C05 | 4-view parent joint=0.000, relevant_edit=0.250 (view_acc=0.344). |
| C06 | 4-shot clean=0.00, 0-shot=0.00, corrupted=0.50. |
| C07 | Both native (0.19) and unseen (0.19) accuracy low. |

Prioritize a paired comparison of choice-only and agent-routed decisions. Check whether the agent can use its verified memory where the byte scorer fails. Evaluate depth and conditional operations on independent templates. Compare against always-query at equal evidence cost. Keep the current pilot as a negative baseline before changing training. The 1,536-step multi-seed campaign, longitudinal memory tests and independent confirmation remain open.
