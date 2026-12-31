# Xavier 20 | Continual reasoning lab

[Offline notebook](../../../../notebooks/XAVIER20_FULL_20M_50M_OFFLINE.ipynb) · [Plan](PLAN.md) · [Local validation and research](../../../../Experiment%20Result/Xavier20/README.md) · [Janus confirmation study](../../../../Experiment%20Result/Xavier20/JANUS.md)

## Run on Kaggle

1. Upload the notebook. Choose GPU T4 ×2, disable Internet and run all. No datasets, API keys, external downloads, compiled extensions or pretrained weights are required.
2. Leave MODE at full and TRAIN_HOURS at 6.0 for the campaign. Each of three waves on two GPUs gets 7,200 seconds of synchronized training loops. With one GPU there are six shorter jobs sharing the six hours. Counting includes data and optimizer work, with a five-second per-iteration cap. Setup, preflight, checkpoints, evaluation, Janus training and export add wall time. Kaggle limits and throughput have not been measured. Do not assume six hours is an upper bound.
3. Save the output version and download **X20_full/XAVIER20_RESULTS.zip**, **XAVIER20_FULL_MODELS.zip** **XAVIER20_FULL_CSV_TASKS.json** and **XAVIER20_FULL_SKILLS.json**. The results ZIP contains the scores and evidence. The separate model bundle includes 24 final models, six shared foundations, one scout, runtime sources and weight hashes. Allow roughly 10 GB for weights plus their copy in the ZIP, and extra space during checkpointing. Keep the individual .pt files if the extra archive cannot fit.
4. For a short execution check use smoke. For a small learning pilot use pilot. Those modes use different folders, sample sizes and one seed. Their scores do not estimate full training performance.

### Recovery

Rerunning the same notebook on the same working folder skips finished jobs. The trainer saves both phases at their boundaries and rolls the training checkpoint every 600 counted seconds. A hard interruption before the first save can lose work. To move a partial run, attach a trusted saved output folder with plan.json, job subdirectories and resume.pt files, set RESUME to that mounted X20_full directory and start from a clean working folder with the same GPU count, configuration and notebook. The results ZIP alone cannot continue training. Each completed job removes its optimizer checkpoint after successful validation. The fixed weights can be used for inference or a new training trajectory.

If only export fails, rerun the export cell after restoring configuration and source variables. The CSV and cyclic skill labs run independently after the model export. They write separate receipts. Completion means the engineering path finished. Inspect failures, unsupported benchmarks and all per-arm receipts before making research claims.

## What is integrated

| Source | Implementation in X20 | Limitation |
|---|---|---|
| Xavier 19 | Causal transformer and soft relation votes, ten standard tasks, stress tests, bounded replay and before/after per-case comparisons | Tasks are tagged and episodic |
| Xavier 18 | Exact Bayesian posterior over 8! permutations for periodic soft-target distillation and an explicit hybrid vote | The solver knows the family. Hybrid and solver scores are separate from neural accuracy |
| Hyperion X17 | Adapted four-slot belief bank from 982b692d with conflict routing, posterior updates, bounded merge weights and two recurrent passes feeding FiLM | The bank resets per input. It is separate from continual replay. No transfer of Hyperion weights |
| Magneto MCK-5 | Local operator check against visible edges, stop at a landmark, verify changed actions against observations and update the effects | Explicit graph verification can do the lookup itself. This is a diagnostic upper bound. No proof of global stability |
| Janus Nova | Train NovaScoutV2 from causal support targets, apply calibrated Bayesian inference, compare WideSkillBank retrieval, test independent confirmation and pass the expert's decision to the X20 command module | A separate expert with an explicit interface. No claim of end-to-end wide-rule learning by the transformer |

## Interpreting the experiments

- Seeds 2003, 2011 and 2017. Each size first trains a common model on native, logic, binding, graph and strings. At about 34% of time, four exact model and optimizer copies learn causal, tools, language, shift and trust. Effective batch size 48. Check step100.json for an equal-update probe and complete.json for unequal time-matched totals.
- All arms reserve one turn in four for earlier skills. The uniform schedule cycles across them. Adaptive redirects alternate cycles to whichever old skill has lowest moving accuracy. Bank variants draw 24 examples per replay from the most recent 256 high-loss fresh examples per old domain. Each domain's visit count controls difficulty. Every fourth fresh graph batch is two-hop regardless of selection. Source, optimizer, random states, memory, counters, and schedule are preserved on resume.
- Direct graph scoring uses the original task. The landmark task asks for the successor of a marked node. The simulator places the marker at a controlled distance. A learned local halt head compares current and marked states, with a safety cap of 16. Success requires the proper step count. Compare against the explicit verifier and the original externally counted loops. The visible marker changes the task. These tests do not establish unbounded reasoning.
- Commands are symbolic arithmetic modulo 16. Direct versus external sequential execution distinguishes learning primitive steps from learning a general parser. The confidence probe reports accepted and correct counts, including zero coverage. Language fluency remains untested.
- Tool demonstrations specify four unknown bit toggles. Training uses the probability mass of all valid shortest next actions and a per-bit transition loss. Explicit planning enumerates 16 subsets of the predicted effects, then uses the neural output to break ties. Drift permutes actions and triggers elimination over 24 possible reassignments using observed outcomes. Compare direct action, static planner, corrected planner, random distinct and known-effects search. File tests take the same action family into isolated temporary CSVs with 8, 24 and 64 flags. Only final byte equality counts. This does not grant desktop permissions.
- For native transfer, each policy buys three replies. Hybrid adds a vote of up to .05 to the neural word in the Xavier 18 posterior. Direct, solver and hybrid see identical evidence for each policy. These comparisons use the X19 open cases. Xavier 18 shared remains an external historical reference.
- The Janus module uses 360 worlds for full training, balanced across structured versus noise, then 72 structured and 72 null worlds per width. Its conditional command probe always reports what would happen if executed. The confirmation policy is scored separately. The scout has its own checkpoint. It does not change the transformer after training.
- Numeric Gauntlet coverage checks engineering integrity. Missing cognitive or sealed cases remain outside this evidence. Calibration and case selection are development work. A fresh blinded run and independent scoring are required before promotion.

## Supplemental command lab

[skills.py](skills.py) tests a bounded explicit memory, independently of the transformer. Each slot estimates a multiplier and offset for a cyclic mapping from four point observations, and requires two unused witnesses before writing. The mechanism rejects ambiguous fits and refuses conflicting overwrites. This is a strong prior over symbolic operations. The simulator supplies the four original single-action demonstrations on demand from a prepared pool. Up to three six-example proposals are allowed. A separate challenge introduces 28 more opaque actions, random permutations, capacity pressure and 32-action compositions. Report learned primitive execution, fallbacks and explicit memory assistance separately. The simulator provides the program sequence. Language understanding and self-generated plans remain separate challenges.

## Build, test and inspect

From this directory in a complete checkout, with Python 3.10+, NumPy and CUDA PyTorch for execution, run

~~~sh
python -B build.py
python -B tests.py
python -B verify.py /path/to/new/workspace smoke
python -B restart.py /path/to/new/workspace/x20_runtime_HASH
python -B audit.py /path/to/XAVIER20_RESULTS.zip /path/to/XAVIER20_FULL_MODELS.zip
~~~

The builder validates the original X19 notebook against its manifest, unpacks the offline platform modules without executing them, replaces training and launching, and includes local Janus and Hyperion source. Use an actual directory name in place of x20_runtime_HASH. The independent audit checks the experiment ledger and model hashes and computes case-paired intervals after averaging seed outcomes. These intervals do not measure training-seed variability. For the historical Janus recheck, run python recheck.py with the local Nova78-20261231 directory and an output JSON filename.
