# Hexcore knowledge consolidation

The CPU learner can accept new rules after both original capacity limits. On the hardest stream, exact held-out predictions rose from 692 to 1,685 out of 2,048. The main remaining problem is incorrect routing. Of the 363 remaining failures, 350 were answers and 13 were abstentions.

## What changed

Use `ElasticMemory(net)` from `research.green.consolidate` with the existing calibrated CPU encoder and the same observe, predict and resolve calls. Migrate an old protected compact INT8 bank with `ElasticMemory.restore(encoder(), old.state_dict(), threshold=old.threshold)`. Supply the original threshold separately and use this loader again after saving a consolidated state_dict. FIFO checkpoints are outside this migration contract.

| Layout | Cue slots | Distinct rules | Persistent tensor bytes |
|---|---:|---:|---:|
| Original protected |22|12|14,336|
| Shared neural head |45|45|14,298|
| Shared head and regenerated candidates |205|205|14,311|

At the first blocked insertion, group two input states together only if every stored rule agrees on their outputs. Train one quantized 4×8×4 network to predict these groups. Each rule stores a one-byte mapping from groups to outputs. Check all four outputs for every rule before replacing the old heads. A failed check raises an error. An identical rule reuses its index. A compatible new rule needs only its mapping. A rule separating formerly equivalent states triggers a fresh fit and exhaustive check.

This releases 704 bytes of head weights at twelve heads. We also drop four zero coordinates per key and narrow references. At cue 46 the learner releases an 8,192-byte deterministic table, reconstructs candidates during acquisition and decodes stored maps directly during prediction. The final layout uses 3,760 encoder bytes, 32 counter bytes, 64 head bytes and 205 slots of 48 key bytes, two reference bytes and one map byte. This budget covers persistent tensors only. Temporary training, migration, candidate tensors and Python process memory require additional RAM.

The frozen encoder, original key order and oldest matching route protect previous predictions. Padded scoring preserves the earlier chunk width. New cues can fill earlier abstentions. When all 205 slots are occupied, unseen cues can return route_full and the existing bank stays intact. The protection also preserves mistakes. Evidence-based resolve may see additional candidates over time.

## Paired CPU results

Each cell counts exact held-out views across eight seeds. All four transitions must match. Early consolidation after the first insertion matched the first-stage policy's final exact counts in all four conditions.

| Stream | Contexts / rules | Views | Protected | FIFO | First stage | Elastic |
|---|---:|---:|---:|---:|---:|---:|
| Distinct |32 / 32|1,024|382|381|921|921|
| Shared |40 / 8|1,280|695|704|1,138|1,138|
| Noisy |32 / 24|1,024|616|426|920|920|
| Overload |64 / 48|2,048|692|420|1,348|1,685|

All eight overload runs used the second expansion, reaching 54–60 routes. It added 337 correct answers and one wrong answer relative to the first stage. Across all elastic runs, 770 accepted writes from the first merge onward answered their observed training view correctly immediately. This measures acquisition separately from generalization.

After each accepted write we rechecked all probes, including future contexts. Elastic lost zero previously correct responses in 97,259 repeated checks and changed zero previously answered probes. FIFO lost 9,022 correct responses in 112,956 checks on overload alone. These are repeated events with policy-dependent denominators. They are neither unique memories nor independent trials.

Each seed uses a calibrated frozen encoder, the same interleaved synthetic views and matched answer draws by arrival, state and visit. Four fresh views per context are reserved for evaluation. Routing threshold is 0.79. Query budgets are four clean answers or up to sixteen with known 10% label noise. Query use differs across policies. See [pooled counts](summary.csv) and [all 160 runs](combined.json). An independent run of the four initial policies reproduced all 128 corresponding rows exactly.

## Verification and scope

The separate capacity test uses a 0.99999 threshold to isolate storage. It inserts 205 distinct rules, rechecks earlier cues after each write, refuses six more and verifies checkpoint restoration. Tests also cover migration, repeated skills, splitting a shared group, rejection of a corrupted fit, conflicts and the 45-slot limit.

The finite domain has only 256 possible four-state rules. Once every input has a separate group, the head effectively relabels states and the byte is a complete truth table. Larger neural skills require a different validation strategy. These synthetic tests establish neither unlimited learning nor general immunity to forgetting. Next, measure whether requesting evidence on ambiguous hits reduces wrong answers under matched query budgets, with a fresh held-out stream.

Run from the repository root with CPU PyTorch, using ordinary Python with assertions enabled.

```powershell
python -B -m unittest discover -s tests -p test_neural_memory.py -v
python -B -m unittest discover -s tests -p test_consolidation.py -v
python -B research/green/consolidation_trials.py rerun.json
python -B research/green/audit_consolidation.py rerun.json rerun.csv
```
