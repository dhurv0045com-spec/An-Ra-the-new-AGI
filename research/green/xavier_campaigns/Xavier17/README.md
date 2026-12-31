# Xavier 17

The standalone Kaggle notebook contains the complete training and evaluation code. Use the T4 x2 accelerator, leave Internet off, select full and run every cell. A single CUDA GPU works with a longer runtime. The included text preview is a bounded application, and no computer tools or network services are invoked by the learner.

## Local use

Extract the source archive. The local run used Python 3.11 and CUDA PyTorch 2.11 with NumPy. From this directory use the following commands with the CUDA Python interpreter.

```powershell
python -B audit.py
python -B -u runtime/launch.py smoke ./smoke 1
python -B -u runtime/launch.py pilot ./pilot-test 2
python -B -u runtime/launch.py full ./study 10.25
```

Training commands create their own outputs. Reusing the same directory resumes compatible optimizer checkpoints. To restart from another output, pass the directory containing PLAN.json as a fourth argument after the hour budget. Preserve the entire output directory for that purpose. Use only your own trusted saved runs. A completed resume still verifies and reevaluates weights.

The three strategies use identical data and initialization through halfway. The runner blocks comparisons if their halfway weight digests differ. Use two GPUs of the same type or just one GPU. If interrupted, a partial job will lack SUMMARY.json. Run always writes a compact archive on normal exit or a caught training error. A hard process kill can prevent packaging.

## Reading outputs

- PLAN.json specifies the study source fingerprint and training budgets.
- SUMMARY.json compares runs and shows the applicable Gauntlet campaign results.
- XAVIER17_RESULTS.zip packs the recorded results without weights. Return that file for analysis.
- Individual folders include boundary.json and final.json with exact program choices, purchased inputs, question errors, teacher priors and retention. Lost cases are listed by name. Each final xavier17.pt contains parameters and model configuration. The larger resume.pt includes optimizer state.
- Stage 0 and stage 1 use the numeric adapter inherited from BALAH. The campaign stage compares neural outcomes. The case tests and audits are separate from these technical checks.
- The notebook includes an example of using the model on new strings. To load a checkpoint manually, put runtime on the Python path and call xavier17.load_model(path, device="cuda").

## Rebuilding

Use a Python environment with nbformat to run build.py. It places the notebook one directory above this folder. With the CUDA interpreter run `python -B verify.py ./check` to execute all cells with smoke settings. The notebook source hash covers every Python file in runtime. The package includes the original MIT license in runtime/LICENSE.

The bundled BALAH implementation is a snapshot of the local BALAH-Astra checkout. Research beyond the published branch is identified separately in REPORT.md. No pretrained weights or uploaded data are embedded.
