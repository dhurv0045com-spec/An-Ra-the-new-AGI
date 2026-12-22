# Xavier 4 — replay, interface alignment and targeted repair

The strongest change on the new cargo tasks was retaining verified individual transitions. With the same 192 interactions per world, replaying all verified transitions solved 486 of 512 missions. Retaining only the latest 12 solved 16. A separate eight-seed experiment measured the value of spending additional queries on disputed transitions.

## What came from the other branches

- [Elendril VX9.5, report at 0fd321b4](https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI/blob/0fd321b47a2d4891d4337b8971e81d90bc20341c/Experiment%20Result/VX9.5/WAVES123_REPORT.md) covers 195 of 198 fits. In the forward order, primitive replay alone reduced old-task drop from 2.09 to 0.52 percentage points. Whole replay gave 1.31. More complex projection methods had limited incremental evidence. Xavier replays unique verified operations without a projector. This is a domain adaptation of that idea, not a reproduction of their experiment.
- [Hitchhiker Y10 owner results at f9b08455](https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI/blob/f9b084554ba0080020fd5765c0ef3266a7a79f2c/Experiment%20Result/Avendi-V8-Y10/owner-run/RESULTS.md) covered 152 completed fits. Full intermediate supervision scored 62.04% on register families, trailing final-vector supervision by 0.72 points. The new interface solved only 19 of 8,192 families. Xavier checks the full eight-bit state, locates the first wrong operation even if later steps undo the error, and attempts an explicit global interface match. The full replay control beat stopping at the first error, so the default keeps the rest of the verified evidence.
- [Hitchhiker Y11 plan](https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI/blob/f9b084554ba0080020fd5765c0ef3266a7a79f2c/research/avendi/AVENDI_V8_Y11_PLAN.md) had no completed S50 result. The proposed attention bias was not promoted. Neither branch's findings imply general intelligence.

## Implementation

Load Xavier4 with the Xavier 3 or 4 checkpoint. The original neural sensor, previous learner and planning API remain available. No Transformer retraining took place. GPU work here is discrete world adaptation and inference.

- bind(name, source, rows) tests both normal and globally inverted input bits and one-to-one permutations of eight action IDs. Only a unique assignment supported by every verified example creates a new world. Under inversion the signs of the eight feature coefficients change. Ambiguous and incompatible inputs leave the source alone. The interface family is known, the permutation and polarity are hidden.
- first_error(name, trajectory) compares full predicted states to a verified trace. review is the diagnostic prefix-only variant. adapt(name, source, rows, ask=callback, budget=8) creates an isolated world, replays all unique verified transitions in batches of 12 and optionally requests extra simulator probes. New world creation rolls back on failure.
- repair(name, rows) checks for contradictions and only rewrites incorrect output bits of affected operators. It selects a constant, signed literal or two-literal conjunction consistent with all stored examples, preferring simplicity and then minimal change from the current operator. It validates every retained transition before committing. Contradictory or unrepresentable updates are rejected. This guarantee concerns verified transitions. Unseen cases can still change. Each world can hold at most 2,048 unique state/action pairs serialized as three bytes each, excluding metadata and Python overhead.
- clarify(name, ask, budget) chooses a state and action where consistent candidate effects disagree most. Ask must return a clean next state for a chosen resettable input. Ordinary continuous interaction does not grant this capability. Never pass unverified noisy or contradictory panel output as ground truth.

## Main RTX 4050 results

Eight seeds 6101–6108, 64 two-milestone missions and 64 random 16-action rollouts per seed. Missions must reach both requested states when executed in the hidden simulator. Four interface seeds invert all bits and every seed shuffles action IDs. Cargo seeds permute the four cargo locations. The donor is Xavier 3's learned switch-panel head. All controls share the respective observation sequence.

| Domain and policy | Interactions per seed | Held-out transitions | Rollout endpoints / 512 | Missions / 512 |
|---|---:|---:|---:|---:|
| Interface, direct |64|1670 / 15872|3|0|
| Interface, existing action alignment only |64|13886 / 15872|298|257|
| Interface, joint binding |64|15872 / 15872|512|512|
| Cargo, direct |192|11129 / 14848|74|10|
| Cargo, latest batch only |192|12869 / 14848|170|16|
| Cargo, prefix replay |192|14598 / 14848|456|389|
| Cargo, full primitive replay |192|14784 / 14848|501|486|

Across seeds, latest-batch repair contradicted 197 previously consumed observations. Prefix replay kept 961 observations and full replay kept 1,536. Both preserved every retained observation. Prefix replay saw the same trajectories but consumed fewer labels. Original Xavier 3 world tables were checked after each condition. The released artifact contains those four heads plus the interface and cargo heads from the last main seed, with 64 and 192 verified records respectively.

## Follow-up with paid reset access

Eight further seeds 6201–6208 used 96 autonomous interactions per world. Each extra probe returned one full next state. The matched random control sampled unvisited pairs without replacement. All 512 missions in each arm used matched starts and goals.

| Policy | Extra probes per world | Full table / 16384 | Rollout endpoints / 512 | Missions / 512 |
|---|---:|---:|---:|---:|
| Replay alone |0|16128|450|383|
| Random probes |8|16192|464|424|
| Targeted probes |8|16384|512|512|

The public adapt method independently reproduced the 16,384 correct table entries on the same seeds after reloading the packaged model. The worlds are deterministic, share a known feature representation and lie within the repair hypothesis class. These results do not establish generalization to arbitrary unknown dynamics or real sensors.

[Main rows](results.json) and [follow-up rows](follow.json) contain 80 policy/seed comparisons. Gauntlet preflight returned 7 passes and 3 inapplicable tests per gate. All 40 live numeric checks returned 4 passes, 10 inapplicable, zero failures and zero adapter errors. Stage 2 had four inapplicable tests in each campaign. These are local exploratory results without sealed confirmation. The follow-up probe identities are chosen after preflight. Full-table and mission metrics include these probes, while held-out counts in the JSON exclude them.

## Local usage

Extract the standalone ZIP and run the demo with PyTorch. It selects CUDA automatically and creates two temporary worlds from the bundled checkpoint. No session edits are saved by the demo.

    py -3.14 -m research.green.xavier4_demo Xavier4-22M.pt

From the repository checkout with Gauntlet, Palantiri and CUDA installed, regenerate the comparisons using the original Xavier 3 checkpoint.

    py -3.14 -m research.green.xavier4_trial Xavier3-22M.pt Xavier4-22M.pt main_work results.json
    py -3.14 -m research.green.xavier4_trial Xavier3-22M.pt unused follow_work follow.json --follow

Checkpoint SHA-256 64C63EEFBE4EDD3283FC2FDB07FA6921BB827E9A823BBDE7B15F8F8C97F29B21. The regression suite passed 58 tests.
