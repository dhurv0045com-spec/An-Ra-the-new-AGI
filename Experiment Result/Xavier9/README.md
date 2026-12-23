# Xavier 9 | Causal sensor calibration

## Evidence and scope

The [Xavier 7 owner run](../Xavier7/OWNER_RUN_01.md) finished on two T4s. I verified the source archive hash and all 25 manifest entries against the local ZIP. The run reported 92.29% stress and 93.65% gain accuracy in its confirmation panel, yet consolidated polarity accuracy was only 0.98%. The cold I02 parity check failed 0/4 and the obligation ledger rejected scientific completion. Those historical findings stand. No Xavier 8 implementation appeared in the branch at e7e2a03f, so this iteration extends Xavier 7 directly.

The archive contains results without the trained backbone. For this local experiment I trained a fresh 21,932,670-trainable-parameter core on the RTX 4050 Laptop GPU for 256 AdamW steps with 64 synthetic moderate-noise examples per step. The [plan](PLAN.md) covers the sensor front end only. This is a development comparison. The previous owner's optimizer, exposure, hardware and online learning settings differ.

## What changed

Xavier 9 scores 16 possible sign patterns against four known clean sensor prototypes. It estimates channel gains and offsets from cluster means, with minimum support, separation and fit checks. Ambiguous windows revert to the raw signal. The model receives no regime names or labels during adaptation. A complete prior block sets the correction for the next block. Prediction itself does not consult other examples' statistics.

The previous live numeric adapter returned decoded states. Its cold loader returned only a module, causing the generic adapter to take the first floating-point logit. Xavier 9 supplies the decoded-state callback in both paths. The former batch-dependent whitening gate is also gone. We have no archived Xavier 7 weights to isolate the individual causes of the old failure.

## Paired local results

[Per-seed counts](local.json) cover four seeds and 2,048 exact-state predictions per row, including the uncalibrated first 64 frames of each 512-frame stream. All columns share identical neural weights. X7 original uses the original calibrator updated after each 64-frame block. X9 uses the signed fit. Frozen bypasses adaptation. These are sensor accuracy scores, independent of the planning and query heads.

| Condition | Frozen | X7 original | X7 patched | X9 calibration |
|---|---:|---:|---:|---:|
| Reversed polarity | 3.22% | 1.56% | 87.55% | 87.74% |
| Gradual drift | 45.21% | 75.34% | 75.34% | 96.44% |
| Gain and crosstalk | 6.10% | 84.18% | 84.18% | 87.45% |
| Channel dropout | 59.62% | 60.64% | 60.64% | 59.62% |
| Stress | 92.04% | 92.04% | 92.04% | 92.04% |
| Moderate | 99.37% | 99.37% | 99.37% | 99.37% |
| Sign shear | 88.67% | 76.46% | 76.46% | 88.67% |
| Mild crosstalk | 98.24% | 99.32% | 99.32% | 99.51% |
| Four additional sign masks | 36.18% | 35.01% | 69.92% | 91.94% |

The [patched comparison](patched.json) reruns the same checkpoint after integrating d7bc7583, which independently added signed whitening and corrected the Xavier 7 cold callback. All 36 frozen and Xavier 9 counts reproduced exactly. The patched polarity result is essentially tied. The strongest differences are on gradual drift and the four additional sign masks. Reproducing on the current branch uses the patched baseline.

The 1.02 percentage point dropout regression remains open. Recovering missing measurements likely requires temporal evidence. Known prototypes and near-balanced digit frequencies limit the generality of this experiment.

## Switching delay

The [follow-up](switch.json) changes polarity every 173 frames across all 16 sign masks, with no resets or phase hints. Each stream has 2,768 frames. The first stream motivated the shorter windows. A second uses a different order, states and noise. This exploratory comparison reuses the trained weights.

| Calibration interval | Seed 9351 | Seed 9352 | Combined final 64 frames of each phase |
|---|---:|---:|---:|---:|
| 64 | 1624 | 1719 | 2037/2048 |
| 32 | 2172 | 2169 | 2039/2048 |
| 16 | 2476 | 2471 | 2035/2048 |

Shortening the window lifted overall accuracy from 60.4% to 89.4%. The final 64 readings were already strong. Much of the loss was during transitions. The faster setting remains optional pending broader noise tests.

## Verification and reproduction

Palantiri doctor, shield and scientific-shield and Gauntlet selfcheck and calibration exited successfully. Stage 0 passed seven applicable checks. Before and after training and on cold reload, all four applicable Stage 1 checks passed, including cold I02 at 4/4. Stage 2 had four inapplicable checks. Reload reproduced all 36 evaluation rows. The interval option was added afterward and tested on the reloaded checkpoint. No new sealed confirmation or full Kaggle campaign was run. The historical ledger was not retroactively changed.

From the repository root with CUDA PyTorch and repository dependencies installed, use a fresh local output folder.

~~~powershell
py -3.14 -B -m research.green.xavier9_trial ../Xavier9-repeat ../local-repeat.json
py -3.14 -B -m research.green.xavier9_switch ../Xavier9-repeat/Xavier9.pt ../switch-repeat.json
py -3.14 -B -m unittest tests.test_xavier9
~~~

The training output is a core checkpoint. Its local SHA-256 is 8b01cff381604e7d53775b48842548650d241a98053905502e5d6356b0ec7b52. The agent adds the inherited tracker, planning and optional neural adaptation. The separate query head starts untrained when loading a core. No end-to-end planning or query improvement is claimed. The inherited agent save method does not retain transient Viterbi history or queued online weight updates.

~~~python
from research.green.xavier9_agent import Xavier9
agent = Xavier9.from_core_checkpoint("../Xavier9-local/Xavier9.pt", device="cuda")
agent.core.calibrator.set_window(16)  # optional, before the first observation
# For an ordered float tensor of shape [N, 16] on CUDA:
# states = agent.core.stream_states(frames)
# For the agent API on a separate fresh stream:
# agent.observe_online(first_frame)
# agent.observe_online(next_frame, action)
~~~
