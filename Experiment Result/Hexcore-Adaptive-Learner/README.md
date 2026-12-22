# Hexcore | Active rule acquisition with protected memory

22 December 2026 · [Learner](../../research/green/adaptive_rules.py) · [Budget sweep](results.csv) · [Decision examples](examples.json) · [Fresh-seed stress test](stress.json) · [Previous study](../Hexcore-Adaptive-Transfer/README.md)

**Decision.** For known clean four-state tasks, require unique identification. Under noisy observation, expose the confidence threshold to the caller. In a fresh test with a 16-query limit and 10% noise, 0.999 avoided all observed wrong commitments at the cost of more queries and 12 abstentions. Use 0.98 when optimizing the specific average reward below. The results are synthetic development measurements.

## Implementation

RuleMemory stores immutable transition tuples in a growing list and maps context IDs to slots. Revisit a known key with lookup. For a new key, provide two ranked candidate IDs and a callback answering a single state query. The learner starts with 55% probability on the first candidate, 25% on the second and 20% spread over the hypothesis space. Once new slots exist, half of the background mass goes to those slots. These are hand-set priors. The task ID, donor ranking, hypothesis class and noise rate are supplied.

The next input maximizes predictive entropy, equivalent to information gain for the assumed symmetric response channel. Each answer multiplies each rule's weight by 1−noise if it agrees and noise/3 otherwise. Clean acquisition requires exactly one consistent rule. Noisy acquisition requires the confidence threshold. A top candidate with posterior at most 2% is marked rejected. The learner can reject the candidate yet abstain from choosing its replacement. It reuses an exact matching slot, appends a new one otherwise, or leaves memory untouched on abstention. It refuses to overwrite an existing key. A changed context needs a new version ID.

```python
from research.green.adaptive_rules import RuleMemory

memory = RuleMemory({"base": (0,1,2,3), "swap": (1,0,2,3)})
sensor = (0,1,3,2).__getitem__
decision = memory.acquire("new", ("base","swap"), sensor, budget=3)
assert decision.rejected and decision.action == "grow"
alias = memory.acquire("alias", ("new","base"), sensor, budget=3)
assert alias.action == "reuse"
assert memory.lookup("base") == (0,1,2,3)
```

## Main comparison

Eight new seeds × two orders × two rule classes × eight policies. Each stream contains 24 contexts with four initial rules. Twelve contexts match the first donor, six match the second, and six use three additional rules twice each. Order is shuffled and reversed. Labels are available only via the query callback. Within a seed, the response noise is matched by context, state and visit. The clean sweep uses budgets 0–4 and the 10% noise sweep also includes 8 and 16. Across policies this produces 3,072 streams and 73,728 decisions. Each row below contains 384 decisions. Reverse order reuses the same underlying tasks.

| Rule class | Noise | Cap | Correct | Wrong | Abstain | Wrong donors rejected / 192 | New slots | Mean queries |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Permutation | 0 | 4 | 384 | 0 | 0 | 192 | 48 | 3.00 |
| Any map | 0 | 4 | 384 | 0 | 0 | 192 | 48 | 4.00 |
| Permutation | 10% | 4 | 308 | 12 | 64 | 170 | 26 | 2.93 |
| Any map | 10% | 4 | 262 | 2 | 120 | 142 | 0 | 3.42 |
| Permutation | 10% | 16 | 374 | 10 | 0 | 186 | 46 | 3.22 |
| Any map | 10% | 16 | 379 | 5 | 0 | 190 | 49 | 4.09 |

With clean answers and sufficient queries the adaptive learner reused 672 times and opened 96 slots over 768 decisions, exactly three new rules per stream. Blind reuse got half right. Always allocating consumed 768 slots. The original early-stop policy got four clean permutation decisions wrong. The separate exhaustive test covers all 24 permutations and all 256 unrestricted maps. Full clean identification consumes three or four distinct probes respectively. Random without replacement also solves the clean case with that budget.

With four noisy queries the adaptive learner failed to grow on unrestricted maps. At 16 it surpassed random queries for unrestricted maps (379 versus 348 correct) but lost on permutations (374 versus 382). In the latter comparison random made only one mistake. Neither query strategy dominates. See results.csv for the full operating curves. The program column checks 64-step compositions and can hide wrong rules through cancellation. Exact rule identity is primary.

Controls include blind donor copying, forced best guess at budget, uniform prior, always allocating with random probes, entropy without learned-slot prior, legacy early stopping, and random probes with the same library prior. Some controls change several factors. Utility per context is (correct − wrong − 0.02 × query count − 0.05 × slots added) divided by context count. Abstention earns zero before costs. The entropy heuristic does not directly optimize this objective.

## Noise and retention

The threshold comparison used eight further seeds, both orders, both rule classes and a 16-query limit. Pooling the two classes for the adaptive policy gives the following results.

| Confidence | Correct | Wrong | Abstained | Mean queries | Utility |
|---|---:|---:|---:|---:|---:|
| 0.98 | 757 | 11 | 0 | 3.70 | 0.891 |
| 0.999 | 756 | 0 | 12 | 6.15 | 0.855 |

The stricter threshold rejected all 384 conflicting first donors. It made no observed mistakes on committed rules in this sample. That is not a guarantee under noise or a calibration theorem. Repeated decisions within a seed are dependent.

The main adaptive sweep checked previously committed rules and their recorded 64-step compositions **44,540 times with zero changes**. The initial rules were also checked after each episode. Every decision on another key preserves the prior mapping and never updates an existing transition tuple. This structural protection also preserves mistaken commitments. It assumes trusted storage, explicit identities and enough room for new slots. It does not establish retention for a neural network with changing shared weights.

## Reproduction and next test

Run from the repository root using Python 3.11 or later. The trials require only the standard library. Create an empty run directory first.

```sh
python -B -m unittest discover -s tests -p test_adaptive_rules.py
python -B research/green/adaptive_trials.py run/trials.json
python -B research/green/audit_adaptive.py run/trials.json run/report
python -B research/green/adaptive_stress.py run/report/stress.json
```

The next test should replace supplied donor IDs with ranked predictions from the learned dictionary, charge the routing cost, corrupt context boundaries and impose a fixed slot cap. Compare explicit version rollback against permanent insertion and measure false reuse, retention after eviction and utility. No GPU campaign, sealed evaluation or general cognition claim is included.
