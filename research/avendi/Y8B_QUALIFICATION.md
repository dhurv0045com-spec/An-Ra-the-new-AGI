# V8-Y8B qualification record | 2026-12-12

[The owner run completed all 465 jobs on 2026-12-13](../../Experiment%20Result/Avendi-V8-Y8B/owner-run/RESULTS.md). This document records the earlier preflight checks. No historical measurement below counts as a new scaling result.

## Actual executions

* Ran the six Y8B test modules with one CPU thread per library and Y8B_TEST_STAGE pointing at verified local donor subsets. Final run had 73 passing cases in 138.53 seconds. Omitting the local inputs skips the real-donor test. These are miniature checks.
* Exercised all 105 learning API configurations, including the replay and strategy comparisons, on reduced data. The campaign only schedules 99 of them because each strategy comparison trains and scores all its controls in one invocation. Tested the three replay fractions and all three seeds. Tested each scaling treatment path with tiny widths or its small architecture implementation. Tested typed joint, factorized, shuffled and curriculum workers and repeated checkpoint load.
* Simulated two device lanes through the actual Palantiri admission and wave engine with in-process CPU workers. A planted crash left its peer and a later job complete. Exercised partial export, archive verification, restore from ZIP and expanded output, foreign identity, corrupted member, incompatible checkpoint, modified receipt, NaN loss, sparse donors and dependency deferral. The lock test substitutes development examples and a tiny model. It exercises cold checkpoint loading and family recomputation. No owner holdout was opened.
* Fresh subprocesses with PLANTHIR_BACKEND_MODULES=experiments.avendi_y8b.plugin passed init, validate, CPU canary run, verify-bundle and replay-bundle with REPLAY_VERIFIED. This tests the shared reader cartridge. Experiment-specific workers receive separate coverage.
* Gauntlet standard P-Ref+ tiny, maximum T2, 45-second budget, returned 13 PASS, 20 OBSERVED and 6 NOT_APPLICABLE. Strict verification had matching cold rescores, valid digest, no denominator mismatches and no checkpoint mutation. This is a platform reference fixture. Gauntlet does not provide a native scorecard for all Y8B architectures. No ranking is inferred.
* Whole input ZIP digests matched the registered Y4, Y7 and Y8 pins. Opened all six original Y8 categorical checkpoints. Built and reimported a foundation with 367,962,765 bytes. Its local SHA-256 is d5f9ec7330d422e8decb3c5626aabf3b891ca56ee456a74a486bde5d0498f042. Regeneration may change ZIP timestamps. Member identities in historical.json are authoritative.
* The three Y7 development foundation checks each returned parity_passed=true, including archived row comparisons. All three Y4 byte model canaries completed. Seed 7 reduced historical development workers exercised the reader, memory, stopping, retention, integrated reader execution and historical probes. Real ZIP intake was used locally. Folder and tamper handling were also tested on a constructed dataset. The exact Kaggle mount still requires the owner run.

## Boundaries and follow-up

There is no verified physical T4 pair here. No full owner campaign, deliberate live GPU OOM, hosted timeout, exact multi-allocation GPU trajectory or measured peak storage bound has been demonstrated. FP32 is used. Cross-device bitwise reproducibility is unclaimed. The volume of raw reader evidence and time to verify cumulative exports are operational risks. Inspect the first allocation before assuming the default reserve is sufficient.

Y8 had 240 completed, 24 deliberately excluded by its ranking and 63 pending rows. The new work recovers development tests using validated donors and new intervention designs. It does not relabel those 63 as completed. It does not reopen Y8 foundation confirmation or promote its conditional integrated-delayed cohort without the original gates. The old Y6 reader archive was unavailable. Valente had no exact match in the available refs or tracked sources.

## Reproduction

From the notebook's pinned checkout, point Y8B_TEST_STAGE at the folder holding the three subset ZIPs. Use Python 3.11+ with PyTorch, NumPy, SciPy and pytest.

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest tests/test_y8b*.py -q
python -m experiments.avendi_y8b.miniature
python -m experiments.avendi_y8b.campaign --inventory
python -m gauntlet plan --subject architecture --arch P-Ref+ --profile standard
python -m gauntlet run --subject architecture --arch P-Ref+ --scale tiny --profile standard --max-tier T2 --budget-seconds 45 --out /tmp/y8b-reference
python -m gauntlet verify --run /tmp/y8b-reference --strict
```

The generated notebook runs the owner hardware preflight before the full launcher. The GPU checks have to succeed on Kaggle. If a worker fails, include SESSION.json, the relevant failure JSON and its wave log in the review. Keep the FULL output privately for continuation.
