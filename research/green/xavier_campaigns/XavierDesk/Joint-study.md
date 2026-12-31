# Xavier Desk | A shared learner for conversation, movement and file tasks

## What is available

Open **Start Xavier.pyw** on the configured computer. Choose **Folder**, enter **Make an inventory and find duplicates and create a ZIP and reach 9**, then click **Plan**. Check the exact deliverables and selected folder before choosing **Review**. One approval covers the whole proposed task, including retries within its scope. Ask **Chat What was verified in my last plan?** afterwards.

**Plan** takes a set of desired outputs. Xavier chooses the order. Words such as “then” separate goals and do not enforce sequencing. The ZIP always contains the eligible original files. Combining unique copies and a ZIP creates two separate outputs. The ZIP will still contain duplicates. Only the top level of a trusted local folder is in scope. Limits are 500 eligible files and 128 MiB in total. Select a folder that will stay stable while the job runs.

| Goal | Deliverable |
|---|---|
| Inventory | CSV with filename, type and bytes |
| Find identical files | JSON groups by content hash |
| Organize copies | Copies grouped into type folders |
| Make unique copies | One copy of each distinct content hash |
| Archive | ZIP of all eligible source files |
| Storage summary | JSON counts and bytes by type |
| Reach a position from 0 to 10 | Simulation trace and observed final position |

Verified results appear under Reports/Plans with an actions.json record of predictions and observations. A failed job does not publish a completed folder. Keep the app open until the job finishes. A crash can leave an incomplete temporary directory. Cancel works before approval. An already approved job can finish. The preview and source checks matter because a language model can misread a request.

## Architecture

The existing local Qwen2.5-1.5B-Instruct encoder supplies representations from layer 15 to a 473,243-parameter network trained on the NVIDIA RTX 4050 Laptop GPU. The same Qwen instance generates conversation. Its original parameters remain frozen. The earlier Xavier backbone is unchanged.

The shared trainable layers receive language features, a record of observed robot transitions or nine facts about completed file operations. Four heads predict the requested output, the effect of each tool, movement outcomes and action priorities. The priority head receives language and observed state together. The planner searches predicted future states and consults the learned priority when several routes are possible. It plans again after every tool result. When the primary hashing method is blocked, it can switch to an incremental reader. A movement goal runs the shared predictor in the existing robot planner. Ordinary Motion Lab and Switch Lab remain available as previous baselines.

The software supplies the tool vocabulary, authority checks, action search, clause splitting, numerical target extraction and verification. Generated dialogue never executes commands. Prior to execution the model sees the request and symbolic state. It does not receive the text of source files. Approved jobs use fixed operations and new outputs. Only the verified job summary is supplied to follow-up chat. The desktop does not update neural weights during live work.

## Training and retention

The training set contains 440 single-goal or unsupported utterances, plus generated action outcomes from the executor rules and masked simulated movement maps. The training procedure uses two stages, two seeds and 430 updates per stage. The first stage covers inventory, duplicates, organized copies, unsupported requests and the first two movement families. The second introduces unique copies, archiving, storage summaries, navigation and the remaining movement families. Replay mixes all earlier examples into stage two. It is full rehearsal on a small dataset. Scaling to long-term learning with a small fixed replay buffer is unproven.

| Mean across seeds 31 and 47 | After stage one | After stage two without replay | After stage two with replay |
|---|---:|---:|---:|
| Earlier training phrases | 100% | 36.84% | 100% |
| Earlier tool effects on simple training states | 100% | 75.19% | 100% |
| Earlier movement prediction on masked examples | 97.67% | 78.04% | 96.33% |

The first two measures test retention on training material. The movement test reuses known dynamics with sampled observation masks. Replay reduced forgetting. Movement still lost about 1.35 percentage points. There is no guarantee of perfect retention.

## What the task tests measured

The initial end-to-end run verified 51/60 combinations. Eight tasks stopped at an ambiguous phrase and one stalled during planning. I added examples distinguishing duplicate detection from copying unique files. For each action I measured which state bits changed outcomes in the simple training transitions. The planner masks unrelated facts before forecasting larger states. A second wording panel initially reached 52/60. The model now compares three phrasing variants drawn from the training prefixes, requires agreement and declines low-confidence requests. I added scope checks after unrelated requests produced misleading previews.

The final evaluation ran on the local GPU with real filesystem operations in temporary folders. The first three panels reuse the same 60 goal combinations with different wording. The stress set covers the remaining 60 combinations of supported outputs. Its phrases come from the first panel, with fresh file layouts. This covers all 120 subsets of two or more out of seven supported goals. Training used single-goal utterances and transition states with at most two completed deliverables. The tests measure recombination within this finite system.

| Final evaluation | Verified | Forced reader failures recovered |
|---|---:|---:|
| Development wording | 60/60 | 28/28 |
| Revised wording | 60/60 | 28/28 |
| Third wording | 60/60 | 28/28 |
| Additional combinations and varying folders | 60/60 | 20/20 |

Each panel checks generated artifacts against independent expectations, including ZIP contents, copy bytes and simulated target observations. The first panels batch language encoding for efficiency. The additional 60 runs encode each request directly. The desktop smoke test separately exercises the real worker, cancellation, approved writes and follow-up chat. Forced failures mark the preferred reader unavailable. A separate regression test raises an actual read exception. The final build declined the 24 tested unsupported requests, including examples used when refining the guards. These are regression results, not a general safety estimate.

### Comparison with simpler planners

With correct output labels supplied, the shared model predicted 990/990 tool effects across 99 more complex states. Removing the state mask reduced that to 865/990 and produced 59/60 solvable tasks. Using only the initial state produced 0/60. A planner given the exact software contracts also achieved 60/60. These checks isolate predicted effects and search. They show no advantage over known exact rules, and do not measure how much the learned priority head helps. The 240 task runs are related and include development cases. They do not demonstrate general desktop autonomy, discovery of arbitrary new tools or reliable transfer beyond the tested environment.

## Reproduction and evidence

Use a separate copy when retraining. The CUDA Python path is stored locally in ~/.cache/xavier-desk/python.txt. The configured language model and packages remain in the local cache. The ZIP includes the shared weights and scripts but excludes the Qwen cache, personal notes, source folders and existing reports.

1. Use the configured CUDA Python to run joint_language.py, then train_joint.py. These regenerate the cached representations, network weights, centering vector and state masks.
2. Run validate_joint.py and stress_joint.py with the same CUDA Python. They use disposable local workspaces. The scripts expect normal Python assertion checks to be enabled.
3. Run `py -3.14 -B -m unittest -v` and `py -3.14 -B verify_desktop.py` in the app folder. The latter launches an isolated test copy and uses synthetic files only.

Raw evidence includes [training](joint_training.json), [initial run](joint_first.json), [second run](joint_second.json), [development panel](joint_tasks_results.json), [controls](joint_final.json), [third panel](joint_holdout.json) and [additional combinations](joint_stress.json). Earlier panels informed the changes. The next test should use independently written requests with output dependencies and unfamiliar tools, compare against the exact planner and measure retention after further training stages.
