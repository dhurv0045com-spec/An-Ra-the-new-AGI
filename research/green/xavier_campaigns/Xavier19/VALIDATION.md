# Xavier 19 validation

**Ready for the long Kaggle experiment.** The shipped notebook defaults to full mode and 5.4 training hours. Its short validation run was on one local NVIDIA RTX 4050 Laptop GPU. This establishes execution of the packaged paths, not the performance or completion time of the full study.

| Check | Observed |
|---|---|
| Notebook bytes | 556,222 |
| SHA-256 | 6b8a8e0d4870c3eedd6eb4dc9aaf7bc72dce74d0f5f815e0624ed2e733ffc3bb |
| Embedded offline files | 129 |
| Parameters | 20,158,754 and 50,100,386 |
| Automated tests | 9 passed |
| Gauntlet self-check | Passed |
| v4 and IVIL calibration | 28 and 36 calibrated |
| Live preflight for each size | 9 passed and 1 inapplicable |
| Each of six final smoke checkpoints | 4 passed and 10 inapplicable |
| Campaign checks per size | 2 passed and 2 inapplicable |
| Smoke notebook cells | All completed |
| Saved weights and cold replay | All six matched |
| Interruption test | All three resumed 20M strategies produced the same weight digests, skill metrics and native results as uninterrupted training |
| Result archive | Valid CRC, progress and per-query records checked |

The smoke run used ten shared updates followed by twenty updates per branch. Its scores and incorrect example commands should not be used to judge learning. The test exposed an early source-report indexing error that was corrected before the successful run. The final runner checks all skill paths before committing the training budget.

A schedule test verified 19,440 training seconds on the critical path for either one visible CUDA device or two. That corresponds to 5 hours 24 minutes in a fresh full run. The training loops time synchronized updates. There is no artificial waiting. The one-GPU execution path was exercised locally. Dual-T4 execution, six full job durations and accuracy after the long run are unverified. There is no network dependency or automatic upload. No sealed evaluation is claimed.

To audit a completed result, run `python audit_output.py XAVIER19_RESULTS.zip` from the extracted source folder. For reproducible checks use the included tests19.py, verify.py and restart_check.py. The latter expects the directory passed to verify.py as its argument and a fresh restart-validation folder.
