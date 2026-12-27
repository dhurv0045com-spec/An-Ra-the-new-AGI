# DIA-08 | Can experience change the shape of AnRq's questions?

26 December 2026 · local BALAH · [learner](../../experiments/dia03/elastic.py) · [judge](../../experiments/dia03/elastic_study.py) · [evidence](../../Experiment%20Result/BALAH/DIA08.json)

**Decision.** Keep the learned question ranking for further trials. It passed the target of at least a 10 percentage point advantage over both DIA-07 and the same search without calibration memory on each of two fresh panels. The target concerns exact procedures in a controlled binary setting. We supplied the larger search space. The learner did not invent it.

| Exact procedures, 48 per panel | Seeds 1201–1206 | Seeds 1301–1306 |
|---|---:|---:|
| DIA-07 rearrangements | 12 | 19 |
| Same enlarged pool, no calibration memory | 19 | 14 |
| Learned length only | 21 | 22 |
| Earlier examples paired incorrectly | 23 | 22 |
| DIA-08 learned ranking | **48** | **43** |

The smaller margin against either required comparator was 50 percentage points. No scored target repeated a practice trigger in its own history. All five unsuccessful DIA-08 trials ended without a write. No incorrect procedure was saved. All 12 histories came from the same generator, with eight test cases per history. The trials are correlated.

## Why the earlier strategy was insufficient

DIA-07 rearranges an eight-symbol prediction and preserves its symbol counts. In each new history a hidden rule chooses six, seven or eight positions in a new order and flips the symbol at one selected output position. The target therefore changes length or counts. The teacher only answers whether the queried string starts or ends with the trigger. The learner gets no trigger, alignment, direction or width. An earlier strategy can still find a trigger through exploration.

During practice, Elastic retains a pairing between the old prediction and the shortest observed question that changed the teacher's reply, provided that shortest question was unique and six to eight characters long. This is fallible. A longer string containing the true trigger may be the shortest one observed. The learner chooses the most frequent width, then scores each output position using historical evidence for copying or flipping each input position. Each disagreement multiplies the weight by 0.04. A score ranks the 448 possible binary strings of lengths six through eight. It never supplies a teacher label. The existing finite-state learner must construct a working procedure.

The cold arm keeps the same underlying Scholar education and candidate pool, with no practice pairings used for ranking. It randomizes within each length and tries longer probes first. The length arm knows only the estimated width. The broken arm rotates earlier outputs by one among examples of the selected width. DIA-07 can use only pairs with matching counts. All arms share the same paid practice stream and receive the same per-trial limits. This measures what each can do with that history. It does not compare separately optimized curricula.

## Cost and verification

Each history begins with 16 lessons of 160 replies. Each of the 16 subsequent source skills costs another 160 replies. The first eight target lessons each receive at most 256 replies and 2,048 symbols for calibration. The other eight each receive up to 128 replies and 1,024 symbols. The learner's pairings are frozen for scoring. Each target starts from the corresponding source snapshot and no scored skill is reused on the next target.

The runner checks for duplicate questions, resumes the pending question after a JSON reload, checks the digest of all previous programs, and reloads each new procedure. Exact means agreement on every finite string by traversal of reachable state pairs. Only the judge sees the teacher's machine. No wrong writes is a result for these trials, not a guarantee.

## Falsification and follow-up

- **Change after training.** A third stable run on seeds 1401–1406 scored 47/48. The initial command omitted the drift flag, so this run is recorded as stable. Repeating those seeds with a fresh position mapping and flip for each scored lesson reduced DIA-08 to 22/48. The mispaired control reached 20/48 and the cold control reached 16/48. The learned strategy found a positive reply in the first six questions on 45 stable trials and zero changing trials.
- **Missing upstream knowledge.** Seed 1303 accounted for all five misses in the second panel. The earlier table lacked context 11, so five source skills had no forecast. A developer-added fallback considers all fillings of one missing uniform-width entry and interleaves the resulting questions. It restored 48/48 on replay. On seeds 1501–1506 both versions solved 44/48. Leave this fallback optional.
- **Next test.** Hide the choice between the earlier and enlarged representations. Charge for trying alternatives and include cases outside both pools. A switch based on evidence would be a stronger result than choosing the larger search space in advance. The original neural architectures and notebooks remain unchanged.

## Reproduce locally

From the BALAH checkout, use a new scratch directory. The evidence file groups the six runs in command order. Within each group, + denotes exact, x an incorrect write and - no write. Outcomes follow seed then lesson order. Labels and symbols are totals. The first three stable records explicitly label drift as false for consistency.

```sh
mkdir scratch08
python -m experiments.dia03.elastic_study 1201 scratch08/a.json
python -m experiments.dia03.elastic_study 1301 scratch08/b.json
python -m experiments.dia03.elastic_study 1401 scratch08/stable.json
python -m experiments.dia03.elastic_study 1401 scratch08/change.json --drift
python -m experiments.dia03.elastic_study 1301 scratch08/replay.json --recovery
python -m experiments.dia03.elastic_study 1501 scratch08/fresh.json --recovery
python -m pytest -q tests/test_dia08.py
```

The local CPU regression suite passed 60 tests. Ruff, Gauntlet selfcheck, both calibrations and Palantiri checks through Level 9 passed. These are engineering checks. No GPU training, independent external evaluation or AGI claim is implied.
