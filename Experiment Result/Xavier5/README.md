# Xavier 5 | Learning changing worlds from a single trajectory

The strongest result is faster reuse when a world returns. Across eight moderate-noise trajectories, median time to recover the returning rules was **36 actions** with versioned repair and **144** with a rolling fit. Under heavier noise the versioned learner recovered all eight returns, with a median of 58 and a worst case of 301. It missed one intermediate phase. These are small synthetic trials.

## What changed

Xavier 5 keeps the Xavier 4 learner and its planning interface. A second Transformer initialized from its weights decodes the new sensor stream. This costs roughly two backbones in memory. Only the stream copy was fine-tuned. The context encoder stayed frozen. Online changes affect the world model, with no gradient updates or privileged labels during deployment.

Start a new session with one 16-value sensor frame via `agent.observe(frame)`. Choose an operation with `agent.explore_action()` or supply your own. After executing it once, call `agent.observe(next_frame, action)`. Use `agent.stream_plan(goals)` for plans from the active table. It returns None while waiting for evidence. The saved model resumes a stream at step 1900 of seed 7208. For a separate deployment initialize `agent.tracker = Tracker()` once before the initial reading. The demo does this once and leaves the checkpoint intact.

Each frame describes four base-four digits. The model decodes one eight-bit state and stores up to 288 observed transitions. Every 16 actions starting at step 128, it fits short and long histories (up to 96 and 240 examples) using sparse Boolean effects per action and bit. A repeated effect can suppress isolated nonzero changes. Every action needs at least four observations for a fit. The newest 48 transitions score candidate and stored models. The windows overlap between decisions, so successive scores are dependent.

The adaptive rule requires at least two fewer disagreements to install a new model and three fewer to recall a stored one. Both require at most 14 disagreements. Recall takes priority within one error of the best candidate. Accepted versions remain intact. At 16 versions the tracker can still recall and reports full on attempted growth. It cannot indefinitely acquire new worlds at that limit. It saves the active version, history, last observation and step count.

## GPU training

On the local RTX 4050 Laptop GPU, AdamW at 0.000035 ran for 192 steps on 9,216 labeled simulated frames plus 3,072 draws from verified memory. The loss combines digit classification and error prediction. All 90 parameter tensors in the 22,086,149-parameter stream backbone changed. Peak allocated CUDA memory was 448,309,248 bytes. [Training record](train.json)

| Exact state decoding | Original | Tuned |
|---|---:|---:|
| Zero offset | 901/1024 | 897/1024 |
| Moderate shifts | 951/1024 | 1005/1024 |
| Heavy shifts | 745/1024 | 919/1024 |
| Rehearsed archive without memory lookup | 231/272 | 262/272 |

The zero-offset regression matters. Retention comes from isolating the old path. The original memory predictions on 272 records and six original world tables matched before and after save/reload. This does not guarantee retention on unseen tasks. The archive was used in training.

Gauntlet preflight passed seven applicable checks. Each checkpoint passed four applicable checks. The campaign's four checks were inapplicable. There were no final adapter errors and no sealed confirmation. The numeric adapter checks wiring. The trajectory tests below measure adaptation.

## Paired evaluation

[Results by seed and phase](results.json) cover seeds 7201–7208. Each condition includes 15,943 actions. Each trajectory starts once. Four unconditional bit flips and four gated flips operate over 256 states. The controlling bits and polarities change across A → B → C → A after 440–540 actions per phase. The stable control keeps A. Actions are random and 3% are skipped by the environment. Sensor noise combines independent Gaussian errors and a shared Gaussian offset per digit. Standard deviations are 0.22 and 0.55 for moderate noise, 0.30 and 0.80 for heavy noise.

Independent frame decoding is batched on CUDA. Tracker updates run chronologically on CPU. Only the evaluator sees true states, boundaries and rule tables. Each prediction precedes the next observation. The table reports exact realized next states including skipped actions, divided by predictions made. Missing predictions are abstentions, including warmup. Recovery is the first post-update table matching at least 98% of all 2,048 nominal transitions in a phase. It can be temporary.

| Noise and policy | Correct / answered | Phases recovered / 32 |
|---|---:|---:|
| Moderate, tuned adaptive | 13703 / 14887 | 32 |
| Moderate, frozen encoder adaptive | 12900 / 14887 | 32 |
| Moderate, tuned plain | 13662 / 14887 | 30 |
| Moderate, tuned rolling | 13662 / 14919 | 32 |
| Moderate, tuned locked | 12458 / 14887 | 12 |
| Heavy, tuned adaptive | 12229 / 14823 | 31 |
| Heavy, frozen encoder adaptive | 4905 / 8303 | 7 |
| Heavy, tuned plain | 11844 / 14727 | 14 |
| Heavy, tuned rolling | 11679 / 14919 | 24 |
| Heavy, tuned locked | 11087 / 14823 | 12 |
| Stable, tuned adaptive | 14295 / 14887 | 32 |

Plain changes filtering, complexity penalty and thresholds together. Rolling refits the last 160 transitions without version memory. Locked holds the first accepted model, so it can score immediate recovery on return despite failing intervening worlds. Stable streams triggered four post-acquisition repairs. The test does not establish zero false alarms.

In the JSON, actual counts realized hits, correct counts nominal hits from the decoded state, final_edges counts phase-end matches, and event times are absolute. [Development results](dev.json) are an earlier exploratory implementation on separate seeds. The final recall threshold was tightened after inspecting the evaluation, then these seeds were rerun. Treat the comparison as exploratory.

## Live closed loop

[Live run](live.json) uses seed 7301 and a separate gate schedule. Xavier picks the action before each new sensor reading, favoring underexplored actions and bit conditions. It predicted 1,672 of 1,811 answered steps correctly (92.3%), with 128 warmup abstentions in 1,939 actions. It acquired one model, made six repairs and recalled version zero 29 steps into the returning phase. Live event times are phase-relative. This single run tests sequencing and exploration. Planning success and real-world transfer remain unmeasured.

## Reproduce from the repository root

Use CUDA PyTorch, NumPy, the repo's Palantiri and Gauntlet dependencies and the Xavier 4 checkpoint. The local package includes the finished Xavier 5 checkpoint for the demo. Weights remain outside Git.

~~~powershell
py -3.14 -B -m research.green.xavier5_train ../Xavier4-22M.pt ../Xavier5-eval ../train.json
py -3.14 -B -m research.green.xavier5_trial ../Xavier4-22M.pt ../Xavier5-eval/stream.pt ../Xavier5-22M.pt ../results.json
py -3.14 -B -m research.green.xavier5_demo ../Xavier5-22M.pt ../live.json
python -B -m unittest tests.test_xavier5
~~~

From the extracted package run `python -B -m research.green.xavier5_demo` with PyTorch and NumPy. Checkpoint SHA-256 is `1afcd521d91b3d89991b6ee936cd1a0a647beb0210e4e8a52b555aea3fa28b0e`.

Next test longer streams with more than 16 worlds, rare valid effects, correlated sensor faults and unseen rule families. Measure sustained recovery, capacity refusals and goal completion on fresh seeds before expanding the rule library.
