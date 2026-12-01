# Two-T4 capacity and interruption policy

Use independent single-device jobs with one worker per physical CUDA device. T4 memory is per device. At launch verify model names, device identities, device count, quota and actual free disk. The user's previous 11% estimate is historical. Kaggle does not expose a reliable remaining-account-quota value to this notebook. The owner enters the wall allowance from their current session panel; the dispatcher imposes the shorter of that value and 720 minutes.

| Wall minutes | Qualification allowance | Experiment window | Theoretical device minutes in that window | Export reserve |
|---:|---:|---:|---:|---:|
|600|45|495|990|60|
|660|45|555|1110|60|
|720|45|615|1230|60|

Historical context: X4 reports 15,694.779 worker-seconds for 81 fits, excluding later evaluation/export. X2 reports 50,798.54 worker-seconds for 43 fits and 26,705.28 seconds across waves. Neither is a measurement of this implementation.

Profile the real model, objective and sequence distribution on both devices. Use 8 warmups, 32 synchronized training samples and separately timed vectorized evaluation, query selection, SVD/retraction, covariance consolidation, fresh data generation, checkpoint writing, archive streaming and verification. Charge the slower device's p90 multiplied by the actual number of operations and 1.25. Stop admitting when the complete matched group, evaluation, both device lanes, storage and reserve cannot fit. Log rejected jobs and current estimates. A fixed update horizon and fixed denominator define a FULL measurement. Quota pressure can defer a row or cohort.

Reserve the last 60 minutes for 25 minutes of frozen evaluation, 10 of analysis, 20 of archive/readback and 5 interruption margin. Increase reserve if measured I/O demands it. Prioritize completed S3 gauntlet comparisons, S9/S20 paired anchors and the genuine graft quartet, then development replication and full confirmation cohorts. Spend surplus on the factorial, retention, optimizer, historical reruns and qualified expansion jobs. Reuse shared controls by spec hash. Under interruption salvage the trajectories and checkpoint hashes immediately. Display independent states for planned, gate-blocked, budget-deferred, incomplete, completed and confirmed.

At FP32 with two Adam moments, raw weights+optimizer bytes are approximately 36, 108 and 240 MB at 3M, 9M and 20M parameters. Gradients, CUDA workspaces, embeddings, DSR buffers, activations and archive copies add to these. Use 85% of measured total device memory as admission ceiling. Keep a minimum 2 GiB disk headroom alongside temporary writes. Preflight and record true total/active parameters and serialized checkpoint bytes for every arm. Byte-level budget is based on live measurements. Retain RNG, scaler, cursor, parent digest and optimizer history for resumable fits. Store leaves by digest and checkpoint pointers atomically. CPU canaries establish engineering behavior only.

