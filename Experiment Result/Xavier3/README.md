# Xavier 3 — learned worlds and compositional planning

Xavier 3 retains Xavier 2 and adds four separately trained action models. Each domain has 256 states and eight controls. The agent explores in a continuous trajectory, learns state changes from observations, and plans ordered goals on its predicted transition graph. The simulator evaluates plans independently. This is a small synthetic experiment with discrete deterministic dynamics and a known eight-bit state representation. It does not establish open-world autonomy or AGI.

## Run the local package

Extract the ZIP. With PyTorch installed, run from the extracted directory. The demo selects CUDA if available. The second command also evaluates the sensors.

    py -3.14 -m research.green.xavier3_demo Xavier3-22M.pt
    py -3.14 -m research.green.xavier3_demo Xavier3-22M.pt readings.json

The inference checkpoint includes the Xavier 2 learner, verified archive and four worlds. Domains are source (switch panel), aligned (modified warehouse), remapped (changed action identities) and grid (2×2 robot location, two mode bits and four cargo flags). Call Xavier3.load(path, device), perceive(views), sense(views, read_again, budget=...), or plan(domain, start, goals). A plan is a tuple of action sequences, one per milestone. None means no route was found. The previous adaptive learning API remains under learner. The saved file SHA-256 is 52BB3AFF51B126C64D3AFF6C0E74761288B50D77F8506AAF3C03F0B6A5073F51.

## What was learned

Each world adds 576 trained coefficients to the existing 22M model. An action selects a linear map predicting eight binary changes from the present state and a bias. Predictions compose by XOR. GPU training uses 100 full-batch Adam updates on observed triples per arm. The original Transformer weights are unchanged. Each new domain gets a separate head, so storage grows by domain. The source transition table was checked after every subsequent fit.

The exploration policy prioritizes untried actions and rarely observed action/bit combinations with random tie breaking. It sees only outcomes of its chosen actions. It receives a starting state and an interaction budget. No simulator table is available to the planner. Training observations are exact state IDs. Noisy sensory inference is tested separately.

The transfer routine checks a candidate source action against every observed target outcome. At least three distinct observations and one consistent match are required. Unmatched actions restart from zero. Fine-tuning follows. Sparse fitting then favors constant or unambiguous one-feature effects supported by at least four distinct pairs. Grid experiments also try two-feature conjunctions when a single literal cannot explain the evidence. This prior suits these environments. A constant on limited data can still be wrong.

The planner uses breadth-first search on the learned graph. It chains the shortest paths through ordered milestones. A mission only passes if simulator execution reaches both the intermediate state and the final goal. Separately, 16-step rollout accuracy checks the final state after a random action sequence.

## RTX 4050 comparisons

Each arm below aggregates four seeds, 64 two-goal missions and 64 random rollouts per seed. Held-out transition pairs exclude all observed state/action pairs. Repeated seeds share each simulator's laws. The main campaign used seeds 5201–5204. The grid follow-up used 5301–5304. All target transfers had access to 512 earlier source interactions. Comparisons match target interactions, not total lifetime experience.

| Environment and method | Interactions per seed | Unseen transitions correct | Rollouts / 256 | Missions / 256 |
|---|---:|---:|---:|---:|
| Panel, active |512|6144 / 6144|256|256|
| Panel, random |512|6508 / 6508|256|256|
| Warehouse, random |96|5058 / 7842|25|25|
| Warehouse, active |96|6622 / 7808|70|56|
| Warehouse, direct transfer |96|7248 / 7808|136|112|
| Warehouse, active with sparse fitting |96|7538 / 7808|202|213|
| Warehouse, aligned transfer with sparse fitting |96|7667 / 7808|226|235|
| Remapped, direct transfer |96|5173 / 7808|24|15|
| Remapped, scratch |96|6545 / 7808|63|57|
| Remapped, alignment plus sparse fitting |96|7808 / 7808|256|256|
| Grid, active |192|6865 / 7424|153|93|
| Grid, single-feature simplification |192|7143 / 7424|183|123|
| Grid, two-feature simplification |192|7392 / 7424|245|242|
| Grid, transfer plus two-feature simplification |192|7392 / 7424|245|242|

Direct copying harmed remapped controls. Alignment and sparse fitting together recovered performance. The remapped comparison does not isolate alignment from simplification. In the grid, two-feature fitting improved planning while transfer added no measurable benefit. The warehouse changed one prerequisite and introduced a coupled effect. The grid requires specific locations for cargo operations. These related domains share state coordinates. The model receives the domain name.

## End-to-end sensor follow-up

The released checkpoint retains the last seed's heads, without choosing the best seed. We packed four sensor digits into a state ID and ran 128 new missions with noisy start, waypoint and goal readings. The same missions and readings were shared across domains. All four heads produced the same completion counts in this test. Count each set once. Additional readings are independently perturbed measurements. Adaptive selection ranks uncertainty from the frozen core and averages up to two extra readings per observation.

| Noise SD | Single reading | Adaptive | Random matched cost | Three readings each |
|---|---:|---:|---:|---:|
| 0 |128|128|128|128|
| 0.30 |96|128|127|128|
| 0.50 |20|75|70|104|

Adaptive and matched random spent 48, 384 and 384 additional readings respectively. Three readings always cost 768 extra. The rereading policy was introduced after observing single-reading failures. This comparison is exploratory. At high noise even the best measured policy failed 24 missions.

## Verification and limitations

Local NVIDIA GeForce RTX 4050 Laptop GPU with CUDA PyTorch 2.11.0. Gauntlet selfcheck and all 28 calibration controls passed. The first 24 runs exposed 13 serial/batch parity failures. We changed the dot-product reduction and reran on new seeds. All 60 later models passed preflight with 7 passes and 3 inapplicable tests per model. The live numeric adapter returned 4 passes, zero failures, 10 inapplicable and zero adapter errors per model. The seven generic cognition tests were inapplicable. Stage 2 returned four inapplicable tests. There is no sealed confirmation. Native measurements above are the capability evidence. The grid handoff archive was reloaded on CUDA and its final head checked against all 2,048 simulator transitions. Peak PyTorch allocation in the grid run was 188,244,992 bytes.

[Initial diagnostics](initial.json), [corrected comparison](results.json), [grid comparison](grid.json) and [sensor results](sensors.json) contain per-run measurements. The first file reflects the earlier reduction. The full regression run passed 54 tests.

## Reproduce in the branch checkout

Use a CUDA environment and the original Xavier 2 checkpoint. The repository supplies Gauntlet and Palantiri. The standalone inference ZIP omits those platform dependencies. Keep raw scorecards and checkpoints outside Git.

    py -3.14 -m gauntlet selfcheck
    py -3.14 -m gauntlet calibrate-v4
    py -3.14 -m research.green.xavier3_trial Xavier2-22M.pt worlds.pt main.json main_work
    py -3.14 -m research.green.xavier3_trial worlds.pt Xavier3-22M.pt grid.json grid_work --grid
    py -3.14 -m research.green.xavier3_demo Xavier3-22M.pt sensors.json
    python -m unittest tests.test_xavier3 tests.test_xavier2 tests.test_xavier tests.test_source_trust tests.test_robust_novelty tests.test_novelty_memory tests.test_transfer tests.test_self_correction tests.test_consolidation tests.test_neural_memory
