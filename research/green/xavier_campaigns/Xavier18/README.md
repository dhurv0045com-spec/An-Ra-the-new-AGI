# Xavier 18

Xavier 18 infers hidden eight-bit reorderings from possibly stale demonstrations and noisy replies. It uses the Xavier 17 reference to interpret evidence, compares whole possible outputs and can buy up to three observations. The demonstration in the last notebook cell is editable. This is a structured world-model experiment, not a general language model.

## Run the notebook

Import XAVIER18_BALAH_20M_KAGGLE.ipynb into Kaggle. Choose one CUDA GPU, leave Internet off and Run All. The notebook includes all source code. The default full run trains its own Xavier 17 reference and then compares six adapters. The local full run instead supplied the existing pilot REFERENCE_1701.pt. To use that route, attach the trusted checkpoint as a private input, set REFERENCE to its complete path and leave MODE at full. The smoke setting uses a tiny reference and exercises every step. Do not compare its scores with the full experiment.

The XAVIER18.pt file contains one complete model for seed 1801, chosen in advance. XAVIER18_RESULTS.zip excludes the large base checkpoint and includes adapter weights, per-history receipts and stage scores. Preserve the output directory for restart. A restart checks the configuration, source digest and base fingerprint before continuing. Changing settings requires another directory. The results directory must be writable.

## Run the source

Use Python 3.11 or later, NumPy and a CUDA build of PyTorch. The development environment used PyTorch 2.11.0+cu128. Extract the source archive and run from the directory containing runtime.

```powershell
python -B -m unittest discover -s tests -v
python -B -u runtime/campaign18.py smoke ./smoke
python -B -u runtime/campaign18.py full ./study
```

The optional third argument is a compatible Xavier 17 reference file. To load the portable checkpoint on CPU or GPU, add runtime to sys.path and call campaign18.load_xavier(path, device="cpu") or use device="cuda". The inference example in preview.py expects source to point to the runtime folder and output to the folder containing XAVIER18.pt. The model selects among a fixed family of bit assignments. It does not implement arbitrary Python tools.

## Rebuild

Use Python with nbformat to run build.py. It writes the notebook one directory above this folder. Execute verify.py with a fresh directory name and the CUDA Python interpreter to run all notebook cells under the smoke budget. The bundled source includes the MIT license.

## Evidence and boundaries

- PLAN.md describes the study and initial comparisons. REPORT.md contains the observed results and deviations.
- runtime/belief18.py evaluates the known operation family. Its search cost grows factorially with word width.
- runtime/neural18.py trains an evidence prior by maximizing the likelihood of purchased demonstrations. The generative assumptions and query policy are programmed. Training scenarios exclude the three transfer history patterns.
- runtime/protocol18.py keeps private targets apart from the question policy. Paired questions are shared across models. Bootstrapping uses whole histories.
- runtime/stream18.py keeps 102 numbers of adaptive state. Its update uses paid observations only. This state resets between evaluation streams. The notebook preview is a single episode.
- runtime/checks18.py uses the live numeric adapter with Palantiri and Gauntlet. A passing structural test alone makes no statement about intelligence.
- The original BALAH libraries and Xavier 17 sources are included for reproduction. No git worktree needs to be modified.
