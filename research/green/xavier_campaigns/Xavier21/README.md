# Xavier 21 | Matched scaling

[Offline notebook](../../../../notebooks/XAVIER21_MATCHED_20M_50M_OFFLINE.ipynb) · [Design](PLAN.md) · [Local checks and evidence](../../../../Experiment%20Result/Xavier21/README.md)

## Run

Upload the notebook to Kaggle, choose two T4 GPUs, turn Internet off and run all. Leave MODE set to full for research. Both workers use FP32, with one model per process. Short smoke and pilot modes use one seed, 8 or 32 cases per panel, and 100 or 1,600 updates per model. Only full includes the historical recipe control. All data is generated locally. No Xavier 20 weights are needed.

Full uses four jobs per GPU, two at each scale. Historical throughput implies about 7.1 hours of training on two T4s before new overheads, evaluation and packaging. Allow roughly 7–10 hours and 8 GB free storage. This is an estimate. A single GPU runs the same eight jobs sequentially. The experiment preserves update counts if a device runs slowly.

Keep **XAVIER21_FULL_MODELS.zip**. It contains weights, sources, hashes and the entire XAVIER21_RESULTS.zip. The smaller results ZIP is also available in X21_full and is sufficient for reviewing metrics. If packaging fails, keep the output directory and rerun the final cell. Save a partial working directory if interrupted, including plan.json, per-job folders and resume.pt. Attach the trusted output to a fresh session using the same notebook, training mode, GPU model and PyTorch build. Set RESUME to that X21_full directory. Do not pass a results or weights ZIP for training recovery. The notebook checks source and run identity, restores optimizer and random states and skips completed jobs. A checkpoint is written at each milestone and about every 480 training seconds. Sudden loss before the first checkpoint loses that work. A completed job discards the optimizer snapshot. Its weights support inference and new experiments.

## What changed

Xavier 20 ran to a time budget, producing about twice as many training updates at 20M as at 50M. Here each size trains on the same byte-checked examples, with fresh held-out panels, equal batches, learning-rate schedules and successful update counts. This matches exposure and deliberately allows compute to differ. A change of width also changes the transformer depth and feed-forward dimensions in the inherited models. This cannot isolate a universal law of parameter count.

| Phase | Updates so far | Examples per path | Purpose |
|---|---:|---:|---|
| Earlier tasks | 23,000 | 1,104,000 | First foundation |
| First acquisition | 34,500 | 1,656,000 | Approximate prior 50M budget |
| Earlier tasks revisited | 57,500 | 2,760,000 | Relearning and interference |
| Second acquisition | 69,000 | 3,312,000 | Double exposure at matched proportions |
| Mixed extension | 80,000 | 3,840,000 | Further training with a different mix |

Both acquisition phases and the extension use one old update per three new ones. Each of five earlier domains gets 10,900 total updates and each of five newer domains gets 5,100. The hash at every milestone incorporates each actual tensor, label and domain in sequence. The two X20 uniform control jobs on seed 2003 use X20 sampling and optimization under the X21 phase schedule. This is a recipe comparison. It changes both the curriculum and the architecture. It does not independently identify the cause of every historical difference.

The backbone still learns all ten tasks. Separate supervised neural readouts use the task tags for three tasks. The command executor composes four learned 16-state transition matrices in order, with visible padding. Paired training programs differ in their final instruction. Multi-operation starts at 15, the reflect→double pair and lengths 4 and 6–16 are held out of X21 training. The graph readout learns a matching temperature, uses the supplied depth and repeatedly applies the visible relation. Even an untrained positive temperature gives it a strong advantage. The tool head learns an action decoder over 16 subset correlations from predicted effects. This encodes the toggle family. It uses canonical labels alongside the backbone's loss over all shortest actions. Separate search and drift-repair results include explicit algorithms. None of these are unrestricted language, autonomous discovery of a parser or general desktop control.

The checkpoint safeguard compares the three post-acquisition candidates on a fixed validation stream. Score = 70% balanced mean + 20% challenge mean + 10% worst task − 5% mean Brier error. A challenger must improve this score while dropping at most one percentage point each on earlier skills, new skills and challenge mean versus the incumbent. This is a group-level rule. Individual tasks and unseen data can still regress. Identical criteria compare the protected 50M with protected 20M. The chosen model ID and step are reported separately. No weights are averaged. Standard, backbone-only, protected and final scores remain visible. New test cases are never used for selection.

## Reading the archive

- SUMMARY.json has per-seed deltas, chosen checkpoints, action completion, old cases lost and matched learning curves. Positive deltas favor 50M. The two means exclude the X20 control. Standard accuracy is whole-answer exact match averaged over ten tagged tasks. It measures canonical first-action accuracy for tools. The goal metric tests actually reaching the requested state.
- Each extra-SEED-RECIPE.json compares the two sizes on a larger panel after checkpoint selection. It contains 512 cases per domain in full and pilot modes or 16 in smoke. The 95% paired intervals resample cases within each domain and do not estimate variance across training seeds. EXTRA_SOURCE.md preserves this evaluator.
- Each complete.json contains per-task counts, deterministic stream hashes, training seconds, validation, per-case hits and backbone ablations. Each last.json contains the transfer, reasoning, confidence, repair and counterfactual results. Compare fourth-instruction accuracy, accepted errors and the subset where the correct answer changes. protected.json contains the independent cold evaluation of the selected checkpoint. Public panels remain development evidence.
- The separate Janus lab compares a trained scout and a 19-parameter linear selector with default and DIA-79 priors at identical 64 and 96 observation budgets. Only the 64-fit arm can verify on the remaining 32 without leakage. The original optional second chance uses extra evidence. Half the scout training worlds have random labels. Structured training uses three families, evaluation uses six. Recall and conditional command execution are separate from backbone training.
- The DIA-86 lab compares a feedforward student, a learned local update iterated on an observed graph, its frozen-evidence version, and the original planner. The simulator replays the same exploration per seed. It checks the reference success outcome against BALAH. New observations can differ after policies choose different actions. Random maps and the key-door corridor are separate tests. No planner or student result is counted as transformer performance.
- CSV_TASKS.json and SKILLS.json are controlled file and bounded symbolic memory tests. The first uses search. The second uses a known affine family. They are supplemental.
- Every main job runs causal and Stage 0 gates before training, hot Stage 1 checks and cold replay. Each matched pair gets Stage 2. The numeric adapter has no sealed cognitive coverage. Do not promote on this evidence. The separate small diagnostics have no independent Gauntlet qualification.

## Rebuild and independently verify

The builder requires the repository's X19 notebook and X20 sources plus local Git object 15441f4ea3025f6425f9f09ef4527771c81ff726 from BALAH for calibrated_wide, neural_audit and temporal_world_model. The notebook already contains those sources. Building and auditing use Python's standard library. Execution also needs NumPy and CUDA PyTorch.

~~~sh
python -B build.py
python -B verify.py /path/to/workspace smoke
python -B tests.py /path/to/workspace/x21_runtime_HASH
python -B restart.py /path/to/workspace/x21_runtime_HASH
python -B audit.py /path/to/XAVIER21_FULL_MODELS.zip
~~~

Substitute the extracted directory for x21_runtime_HASH. The standalone audit checks case totals, matching stream receipts, milestones, gates and the actual archived runtime and weight hashes. It cannot establish truth from a forged archive. Keep original receipts for independent replication.
