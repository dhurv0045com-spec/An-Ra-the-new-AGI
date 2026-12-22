# Neural Hexcore | Learning under a fixed memory budget

22 December 2026 · [Implementation](../../research/green/neural_memory.py) · [Summary counts](summary.csv) · [Per-stream results](streams.csv) · [Active disambiguation](resolution.json)

**Result.** A neural encoder and small neural skills learned new four-state transformations from a shuffled stream without receiving context IDs or task boundaries. Under a 14,384-byte persistent tensor limit, the compressed learner used 14,336 bytes and scored 97.17% on held-out views of separated contexts. It preserved earlier answers on identical probes. It cannot infer which of two indistinguishable contexts generated an observation without additional evidence. It can refuse new writes.

## Implementation

1. Fit a 16→32→12 tanh encoder by symmetric contrastive loss on 160 batches of 64 paired views. Each pair shares an unlabeled random latent vector but receives independent nuisance and sensor noise. The calibration distribution shares the sensor transform with the stream. Its samples are separate from the evaluation contexts. Freeze the resulting encoder.
2. For each new sensor vector, compute the normalized embedding. Route to the oldest stored key with cosine similarity at least 0.79. A miss starts evidence collection. The nearest previous operator receives half the prior mass. The remaining mass covers every four-state function. Choose a query by maximum response entropy. Require unique identification with clean replies or 0.999 posterior confidence using the specified error rate. The inference and allocation rules are hand designed.
3. If the identified rule matches a learned network on every input, attach a new context key to that skill. Otherwise, train a new 4→8→4 tanh network for 24 gradient steps on the inferred transitions. Verify every state after quantization before publishing. The protected policy appends to unused slots only. A conflicting proposal can be rejected without a successful insertion. There is no replay bank.
4. The optional clean-evidence resolver checks competing candidates on inputs where they disagree. It can discover a second rule for the same observable context when the first candidate contradicts evidence. A unique surviving candidate may still be wrong. The read-only test allows one query and scores the remaining three outputs together.

This is a hybrid neural and finite inference system. The learned parts are the context representation and online skill networks. Evidence inference assumes a four-state alphabet and queries that can return a transition label. The context threshold, query policy and allocation decisions are explicit algorithms. Neural skills represent small tables inefficiently compared with direct storage. This experiment establishes behavior in a controlled setting, without demonstrating open-ended cognition.

## Memory and retention

| Persistent tensor allocation | FP32 | Compressed |
|---|---:|---:|
| Encoder | 3,760 | 3,760 |
| Hypothesis table | 8,192 | 8,192 |
| Cursors | 32 | 32 |
| Route keys and references | 864 | 1,584 |
| Skill weights | 1,536 | 768 |
| **Total bytes** | **14,384** | **14,336** |
| Route slots / skill slots | 12 / 6 | 22 / 12 |

The budget counts every persistent model tensor, including counters, buffers and the hypothesis table. The INT8 weights use a fixed scale of 32 and are decoded for inference. Temporary activations, gradient workspace, calibration optimizer, Python objects, runtime libraries and the independent evaluator are outside this budget. No persistent tensor grows with the stream. New skills increase occupancy. The protected policy abstains on insufficient evidence or exhaustion. A full skill bank can still bind an existing skill if a route remains free.

**Why earlier answers survive.** For a fixed sensor vector and fixed arithmetic, the frozen encoder preserves its key. The first matching slot cannot change when later slots are appended, and committed neural weights never change. This protects prior accepted answers, including errors. It says nothing about new views outside a key's acceptance region. It also does not guarantee equivalent behavior for evidence-assisted resolution, which can consider new candidates. More distinct skills than slots cannot be retained indefinitely.

## Experiments

Three CPU panels used 24 encoder seeds and 480 streams in total. Every main stream contained 104 interleaved observations of up to 16 contexts with eight different functions. Each context had eight unseen test views. The evaluator knew the identities and functions. Only vectors and requested answers reached the learner. Counts below pool eight seeds and two matched label-error conditions, clean and 10% symmetric noise. Repeated views are not independent replications.

### I. Saturation and interference

The first panel ran 240 streams. On separated cues the protected FP32 bank got 1,526/2,048 complete four-output predictions correct. FIFO replacement got 1,200 and lost 4,808 previously correct answers across successive checks. These losses count events, so a probe can be counted more than once. Disabling skill sharing gave 768 correct. Using raw sensor vectors instead of the encoder with the same threshold gave 24. That primarily diagnoses failure to match noisy keys at this threshold. It is not a tuned raw-feature baseline.

### II. Reallocating bytes to additional skills

The next 192 streams compared policies on eight fresh seeds. The input-drift condition triples the signal noise from the beginning of the stream relative to calibration. It does not simulate a time-varying sensor rotation.

| Condition | Protected FP32 | Protected INT8 | INT8 wrong | INT8 abstentions |
|---|---:|---:|---:|---:|
| Separated | 1,524 | 1,990 | 50 | 8 |
| Higher input noise | 1,293 | 1,905 | 67 | 76 |
| Identical cues for different functions | 1,015 | 1,015 | 1,033 | 0 |

Each row has 2,048 test presentations per policy. The gain combines quantization with more available slots. Across **39,534 previously correct probe checks** after writes, the protected INT8 learner lost zero. Nearest-match INT8 lost 38 despite slightly higher final accuracy on the first two conditions. The retention check asks whether an already correct prediction changed. It does not count never-learned examples as retained.

For the separated INT8 streams, pre-observation accuracy was 1,360/1,664 and immediate post-observation accuracy was 1,610/1,664. The learner added 128 skills across 16 streams and reused an existing skill for 122 further bindings. It requested 2,529 labels. A query on a known-looking but mistaken route is skipped in passive mode.

### III. Conflicting contexts

In the final 48 streams, two different functions could emit identically distributed vectors. Each stream saw 96 training arrivals followed by 256 held-out views. Labels here were clean. Evaluation never updated the memory.

| Ambiguous test | Exact / 2,048 | Training queries | Test queries |
|---|---:|---:|---:|
| Passive throughout | 1,008 | 252 | 0 |
| Probe only at test time | 1,013 | 252 | 2,048 |
| Probe during learning and testing | 1,824 | 1,110 | 2,048 |

Active learning achieved 89.06% on the three hidden outputs versus 49.22% complete accuracy with no evidence. The comparison has unequal query costs. Against the test-only control the gain was 811 complete cases at 858 additional training labels. Active resolution still missed 224 cases, including one abstention. Without fresh evidence, a balanced pair of indistinguishable cues with different functions admits at most 50% expected full-rule accuracy.

## Reproduction

Use CPU PyTorch and an empty run directory. The test suite covers all 256 quantized transition functions, overload, conflicts, abstention and checkpoint restoration. Restore with the same constructor and policy. This checkpoint is for the frozen encoder and online bank between observations.

```sh
python -B -m unittest discover -s tests -p test_neural_memory.py
python -B research/green/neural_stream.py run/neural.json
python -B research/green/neural_packed.py run/packed.json
python -B research/green/neural_ambiguity.py run/resolution.json
python -B research/green/audit_neural.py run run/report
```

These are exploratory synthetic measurements. No GPU campaign, Gauntlet qualification or sealed confirmation was run. The next test should match label budgets, vary input noise over time and compare protected allocation with evidence-guided consolidation under prolonged overload. Require both earlier-skill retention and novel-skill coverage. A learner that refuses every write can otherwise appear perfect on retention.
