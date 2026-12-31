# Xavier 17–20 and Xavier Desk

To reproduce the study upload [Xavier 19](../../../notebooks/XAVIER19_FULL_20M_50M_OFFLINE.ipynb) to Kaggle and select GPU T4 x2. Run all cells with the default full configuration. Internet and attached inputs are optional. The training budget is 5 hours 24 minutes, plus setup, evaluation and saving. The full study completed. Read the [Neon handoff](../../../Experiment%20Result/Xavier19/NEON_HANDOFF.md) and [full analysis](../../../Experiment%20Result/Xavier19/analysis19/REPORT.md) before rerunning.

| Study | Entry point | Evidence |
|---|---|---|
| Xavier 17 | [Offline notebook](../../../notebooks/XAVIER17_BALAH_20M_KAGGLE.ipynb) | [Nine T4 runs and nine local runs](../../../Experiment%20Result/Xavier17/REPORT.md) |
| Xavier 18 | [Offline notebook](../../../notebooks/XAVIER18_BALAH_20M_KAGGLE.ipynb) | [Six local fits](../../../Experiment%20Result/Xavier18/REPORT.md) and [interactive results](../../../Experiment%20Result/Xavier18/RESULTS.html) |
| Xavier 19 | [Offline notebook](../../../notebooks/XAVIER19_FULL_20M_50M_OFFLINE.ipynb) | [Validation](../../../Experiment%20Result/Xavier19/VALIDATION.md) and [run guide](Xavier19/README.md) |
| Xavier 20 | [Six-hour offline notebook](../../../notebooks/XAVIER20_FULL_20M_50M_OFFLINE.ipynb) | [Implementation and recovery](Xavier20/README.md) and [pilot evidence](../../../Experiment%20Result/Xavier20/README.md) |
| Xavier Desk | [Desktop research code](XavierDesk/README.md) | [Tool discovery](XavierDesk/Discovery-study.md) and [joint learner](XavierDesk/Joint-study.md) |

The Xavier 17 comparison is the updated cross-version result. It supersedes preliminary status notes in the original pilot and Xavier 18 reports. The Xavier 19 smoke scores only check that the paths run. All studies are exploratory.

## Reproduce from source

Each notebook contains the complete version-specific source snapshot, including the platform dependencies and license. The source folders here expose the model, training, analysis, tests and packaging code for review. The shared platform modules are bundled in each notebook to keep the local reproduction independent of later branch changes. Before using a version's build or test commands, reconstruct the complete runtime in a **fresh directory outside the checkout**. Run from the repository root with Python 3.11 or newer.

```sh
python -B research/green/xavier_campaigns/prepare.py ../xavier-work
cd ../xavier-work/Xavier19
python -B tests19.py
python -B verify.py ../notebook-check
```

The first command checks the SHA-256 hashes, inspects notebook constants without executing cells, compares checked-in source and compiles each Python payload. Add `--version Xavier19` to prepare just that version. CUDA tests need PyTorch and NumPy. Rebuilding notebooks also requires nbformat. See the individual version guides for commands. The Xavier 17 comparison analysis uses the original owner result archive and locally trained weights. The stored CSV and JSON summaries can be analyzed without them.

Xavier Desk is a separate local Windows research pilot. Its private working folders, local model dependencies, trained weights, compiled WebAssembly modules and owner archives are excluded. See its training scripts and make_tools.py for local setup. The desktop pilot is not required for notebook execution.
