# Running the adaptive Hexcore campaign

Import HEXCORE_FULL_CAMPAIGN.ipynb into Kaggle, select GPU T4 x2, check available quota and use Run All. The default ceiling is 720 wall minutes including a final 60-minute reserve. The notebook contains its Python source, original Point‑7 instrument and pinned historical dependencies. Source verification precedes worker dispatch. The historical JavaScript experiment needs Node.js in the runtime.

Attach the previous results.zip as a Kaggle input to continue the verified seed-7 RoPE and QIOS acquisition checkpoints. The notebook recognizes the nested pilot export and checks the full archive digest and both checkpoint hashes. Without that input it starts from the registered initialization. For a subsequent session of the same full campaign, attach the published full-campaign FULL.zip and its .sha256 sidecar and set RESUME_ARCHIVE to its path. Keep the implementation pin fixed across continuations.

The scheduler derives its queue from all 259 registered rows. It tracks public-data fits, matched comparators, parent-child adaptation, historical tasks and fresh-seed cohorts. Initial rows run ahead of conditional rows. Development comparisons determine expansion. The confirmation lock is opened only after every selected fresh fit and its controls have completed. Read coverage.json alongside each job's receipt and worker.log. A limited session can export pending jobs or stop at a scientific gate.

The supplied pilot ran 1,024 updates per arm. Its journals summed to 1,078.67 seconds for QIOS and 68.91 seconds for RoPE. Both obtained 4/20 correct at composition depth 32 on the diagnostic panel. Exact pilot FULL.zip SHA-256: 0db2807617852f1346e27a6fcb1ffc8ca9f837f2167dc348f863c7bebc8028f9. These small-panel results are independent of the new registered endpoints.

The downloadable delivery contains analysis, checkpoints, intermediate evidence, independent scores and per-job errors. Scheduling or archive completion alone establishes no scientific claim.


## Observed Kaggle results

See the [joint results and branch handoff](results/kaggle-review/README.md) for the completed and gated comparisons, corrected historical scores, reproducible evidence, and work proposed for downstream branches.
