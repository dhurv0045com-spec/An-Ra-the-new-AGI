# Xavier Desk | Learning movement from outcomes

## What changed

Xavier Desk now has a movement simulator, a learned transition model, active exploration, persistent maps, local conversation and three folder tasks. These components serve different purposes. A 102,820-parameter network learns to predict motion. The planner searches paths through predicted and observed states. A separate pretrained Qwen2.5-1.5B-Instruct model handles conversation. A restricted task handler interprets file requests and verifies results. Neither the old Xavier backbone nor the language model was retrained.

## GPU experiment

Training and fresh prediction tests ran on the local NVIDIA GeForce RTX 4050 Laptop GPU using CUDA PyTorch. The environment has 11 positions and four movement commands. The four stages introduce wraparound, walls, reflection and a position-dependent current, each with four signed speeds. Training uses simulator transition tables and randomly masked observations. The network receives observed positions, actions and outcomes without family labels. The simulation and command set are designed by hand.

Each of three seeds trained for 320 updates per stage with batches of 192 examples. One condition trained on the current stage alone. The other mixed the current stage with at most 12 prior complete transition tables. Before the fourth stage that capacity holds all earlier tables. This experiment does not establish retention as the number of worlds grows indefinitely.

| Three-seed mean | No replay | Replay |
|---|---:|---:|
| Final accuracy on earlier stages | 21.68% | 96.55% |
| Average loss from each earlier stage's own end | 78.33 points | 1.64 points |

The deployed model uses seed 31. The following CUDA test used 2,048 examples per group, with six of 44 transitions visible per example. The 77,824 hidden targets per group reuse a small set of worlds. A blind control receives an empty observation set. The desktop implementation matched GPU argmax predictions on all 36 sampled maps.

| Prediction group | Correct | Accuracy | Blind control |
|---|---:|---:|---:|
| Familiar worlds, fresh masks | 75,803 | 97.40% | 23.92% |
| Speeds withheld from training | 18,117 | 23.28% | 4.45% |
| Previously unseen random maps | 6,982 | 8.97% | 9.59% |

## Task completion

The software planner uses a shortest observed path first. It can supplement this with predicted moves, explore missing edges, and consult saved maps that agree with observations. It stops using the network after a transition outside the training support or four missed forecasts. It records only directly observed transitions in persistent maps. The app can learn an unfamiliar map by choosing its own probes. It does not update weights during live use.

The original policy reached 74 of 96 targets at unfamiliar speeds. Switching off prediction after a single miss improved that count but cut familiar successes from 168 to 161. The shipped version uses the training support check. The table shows a second set of sampled tasks after development on the first set. The two sets can overlap. Each attempt allows 16 actions, with no restarts. Unreachable targets are excluded from the denominator using the simulator only for evaluation.

| Second set | Explore without predictions | Shipped planner |
|---|---:|---:|
| Familiar dynamics | 132/168 | 168/168 |
| Unseen speeds | 70/96 | 72/96 |
| Unseen random maps | 120/120 | 118/120 |

The planner does well on familiar dynamics. Simple exploration still wins on entirely new random maps. The two additional successes on new speeds are weak evidence. The experiment does not support a broad transfer claim.

## Retention after active exploration

Xavier explored 16 familiar maps followed by 10 randomly wired maps. After reloading the files, all 16 original records were byte-for-byte intact. Four retained unknown entries because not all moves were accessible. On the first random task set, successful runs increased from 118/120 to 120/120 after explicit mapping. Total actions fell from 727 to 450, excluding the cost of the preceding exploration. Earlier familiar task success remained 168/168. At 64 saved maps the app refuses new records instead of evicting previous ones.

## Computer and conversation tests

The suite covers 21 tests including original archives and the previous Switch Lab, stale previews, matching hashes, file scope, copy integrity, approval and cancellation, memory capacity, changes in observed motion and optional local notes. Folder tests use a temporary directory. Dialog acceptance is automated only in those tests. The live GPU chat recalled a robot's name across a follow-up. This small check does not assess general conversation quality. Live microphone input was not tested.

## Reproducibility

From the app folder, run the following with a CUDA-enabled Python environment for training and GPU validation. Run training in a separate copy because it regenerates weights and metrics.

- `python train_motion.py` trains both policies for three seeds.
- `python gpu_check.py` evaluates CUDA predictions and desktop parity.
- `python evaluate_motion.py` runs CPU planning and restart comparisons.
- `python -m unittest -v` runs the regression suite.

Raw measurements are in motion_training.json, gpu_results.json and motion_results.json. Earlier policy results are in motion_initial.json and motion_first_miss.json. The next research priority is estimating when an unfamiliar transition should trigger active exploration, including the cost of gathering evidence and the possibility that two worlds agree initially but later diverge.
