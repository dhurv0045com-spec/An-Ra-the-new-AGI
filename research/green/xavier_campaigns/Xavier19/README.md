# Xavier 19 | Kaggle offline study

Upload **XAVIER19_FULL_20M_50M_OFFLINE.ipynb** from Downloads. Choose **GPU T4 x2** if available. Keep MODE set to full and TRAIN_HOURS set to 5.4. Select **Run All** or use Kaggle's full notebook execution. No internet or input data are required. One GPU also works. The notebook contains source, license and procedural generators. It does not download weights.

## Training budget

With two visible GPUs there are three waves. A worker on each GPU trains a model for 6,480 seconds per wave. With one GPU the six jobs run sequentially at 3,240 seconds each. Both schedules require at least 19,440 seconds of synchronized training loops, or 5 hours 24 minutes, for a fresh full study. Loading, checkpointing and evaluation add elapsed time. The two-GPU run supplies twice as much combined training time. The timer includes generating and transferring each training batch and the synchronized optimizer step. It does not count setup, sleep, preflight or final evaluation toward the budget. The ceiling of five counted seconds per loop limits overcounting from stalls. Actual Kaggle speed, availability and session limits are unverified.

Each of three seeds gets a 20,158,754-parameter and a 50,100,386-parameter model. The first approximately 34% of each job trains a common foundation. Three independent copies inherit identical weights and optimizer state. Each complete update round trains every copy once. The reported update counts are matched within a job. Larger and smaller models receive equal wall-time budgets and can see different numbers of examples. Do not interpret a size difference as a pure parameter-count effect.

- Focus uses only the five new domains after the fork.
- Uniform spends 25% of post-fork updates on freshly generated earlier tasks.
- Adaptive spends the same proportion on earlier tasks. Its schedule alternates coverage and emphasis on low recent accuracy. It mixes new examples with high-loss samples in a 256-case rolling bank per earlier domain.

The model can learn soft bit correspondences from pairs in the public transcript. None of its predictions require enumerating all permutations. The original Xavier 18 enumerator runs as a separate fixed-question control. Its score is the solver-only baseline, not the complete trained Xavier 18 system.

## What is measured

Five foundation domains cover noisy rule changes, logic, overwriting a binding, graph following and character transformations. Five later domains cover causal evidence, tool effects, instruction following, shifts and source reliability. The stress tasks include paired counterfactuals, 16-bit inputs, unknown composition, source reversal, missing evidence, confidence and repeated prediction up to 12 steps. The action loop knows its step budget. The active policy uses model uncertainty to choose three distinct inputs. Comparisons between models should use the fixed protocol first. The same evaluation histories repeat across seeds and strategies.

The string task uses a four-symbol vocabulary. The language task uses commands modulo 16. Anonymous tools are simulated bit toggles. These tests cannot establish natural conversation, general computer use, unrestricted rule invention, unbounded continual learning or AGI. Baseline and stress tests are open. There is no sealed certification.

## Outputs and recovery

Keep XAVIER19_RESULTS.zip for analysis. It contains the plan, progress, technical checks, native case records and scores. It excludes model files. Keep the complete output directory separately for checkpoints. A normal complete study includes 18 final .pt files and six common foundation files. Read scores.csv for per-run detail and SUMMARY.json for means. Per-arm JSON files include old cases lost, confidence, selected questions, and exact scores. The job's progress.json reports completed updates and elapsed training seconds.

A rolling optimizer checkpoint is saved at roughly 15 training minutes, at the fork and before evaluation. It is removed after the job has passed cold reload checks and the complete marker has been written. Run All again with the same output folder to recover. Across sessions attach a trusted saved output including plan.json, the job folders and their resume.pt files. Set RESUME to that attached folder and use a fresh working directory. Match the code, GPU count, mode and time setting. A hard termination before a saved checkpoint can lose unsaved work. No automatic network upload or cross-session storage is used.

## Reproduce locally

Use Python 3.11, CUDA PyTorch and NumPy. No package installation occurs inside the notebook. From this folder run the following with the CUDA Python interpreter.

```powershell
python -B tests19.py
python -B -u runtime/launch19.py ./smoke smoke 5.4
python -B -u runtime/launch19.py ./study full 5.4
```

Rebuild with build.py in an environment with nbformat. The notebook goes one level above this directory. Use verify.py with an unused output folder to execute its cells in smoke mode. Smoke results test the execution path only. They do not estimate the trained model's accuracy.
