# Xavier Desk | Learning a repeated step from X16

## Finding

The archived relative method got 0 of 704 new-slope prompts correct per seed. The new structured predictor solved all 704 in each of three runs. The gain comes from an explicit assumption about how the machine works. An exact mathematical solver also got every case right. No evidence here establishes a general conversational world model or an improvement to the original Xavier backbone.

## What changed

Each prompt describes three input and output pairs and asks for the light produced by another switch. The alphabet wraps around after eleven letters. The simulator belongs to a family of linear rules with an offset. Identical input moves produce identical output changes.

The first experiment trained a 22,283-parameter neural network on differences between observed pairs. Reversing the sign of some output differences lets it reuse familiar patterns. I tested this shortcut by excluding training examples from slopes 1 and 2, the reflected partners of test slopes 10 and 9. The gain disappeared.

The second experiment trained a 2,187-parameter network on the RTX 4050 Laptop GPU. It receives a light and a change in light as two one-hot vectors and predicts the next light. From 4,608 strict training prompts, I selected the 3,056 ordered examples where a demonstrated input move matches the final queried move. This covers all 110 combinations of a current light and a nonzero change. The network saw every elementary transition during training. The unfamiliar part is how those steps combine.

At inference, the program calculates the switch spacing and observed change for each ordered pair, then repeatedly applies the learned network until reaching the requested switch. It requires the different paths to agree. The eleven-letter cycle, repeated movement, path agreement, action search and correction logic are supplied by code. Weights are frozen during use. No hidden slope or offset field is supplied to the predictor.

## Results per seed

Seeds 31, 47 and 83 yielded the same totals. Each row below gives the counts for one seed. The first two rows use all 6,144 training prompts. Strict rows exclude slopes 1 and 2. The familiar and offset test sets retain those slopes, so their meaning changes under this exclusion.

| Method | Familiar | New offsets | New slopes |
|---|---:|---:|---:|
| Direct differences | 512/512 | 768/768 | 0/704 |
| With reflection | 512/512 | 768/768 | 704/704 |
| With reflection, strict | 384/512 | 576/768 | 0/704 |
| Repeated learned step, strict | 512/512 | 768/768 | 704/704 |
| Exact formula from two examples | 512/512 | 768/768 | 704/704 |

This is an exploratory comparison on known panels. Earlier results informed the design. The experiment changes both the architecture and the examples used to train it. It cannot isolate a single cause or establish superiority to the exact solver.

## Acting and correcting mistakes

The app uses seed 31. The control study tried every combination of two held slopes, eleven offsets and eight targets that had not lit during the first three presses. These 176 tasks share 22 distinct machines. A successful action must light the requested letter on the next press.

| Policy | Targets reached |
|---|---:|
| First untried switch | 22/176 |
| Randomly permute the learned choices | 23/176 |
| Learned step with search | 176/176 |
| Exact solver | 176/176 |

After success I shifted each machine by a nonzero offset and required a fresh observation. The agent detected a mismatch and regained the target in 176/176 cases within eight more presses, with zero false success messages. It set old observations aside and gathered new ones. This tests one kind of deterministic change. It does not measure lifelong retention or learning from noisy feedback.

## Where it fails

On 1,000 random permutations with three observations, the model declined 894 queries. Only 18 of the remaining 106 predictions were correct. Agreement across paths cannot prove that the assumed rule holds everywhere. The next meaningful test is a fresh mixture of rule families where the agent must request additional observations before acting and where each probe has a cost. Compare against exact solvers, abstention and random exploration.

## Reproduce

Run the app without installing PyTorch. The standard-library evaluator reads the same saved weights as the desktop app. Use Python 3.11 or newer in the extracted folder.

- `python -B -m unittest -v` runs the twelve checks.
- `python -B evaluate_lab.py` evaluates the three networks, action controls, wiring changes and random permutations. It updates lab_results.json.
- In a separate copy with PyTorch installed, run `python train_dynamics.py` and `python train_steps.py` to regenerate the controls and the three app networks. These commands overwrite generated files. Training used PyTorch 2.11.0 with CUDA 12.8. GPU training can vary across systems.
- training_results.json, steps_training.json and lab_results.json contain the raw totals. Neural-rerun.md contains one local inference run, the archived scores and file fingerprints.
