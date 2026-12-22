# Hexcore | When to grow and when to trust a transferred rule

22 December 2026 · [Results by control](TABLES.md) · [Prior study](../Hexcore-Growth-Execution/README.md) · [Code](../../research/green/)

**Decision.** Keep novelty-triggered growth as a candidate. Use explicit domain–symbol entries for known operations and test a query before filling a missing entry. Exact execution of familiar operations did not guarantee a correct transfer.

These are 148 distinct development fits on CPU, including 60 growth fits and 88 dictionary fits. The assignment extension reused the same 24 fit configurations. No sealed confirmation, general cognition assessment or GPU training took place. Remote tips checked before the work were Hexcore 35c6292f, Elendril 31b11050 and Hitchhiker f9b08455. The last two had no newer results than the previous synthesis.

## 1. Growing without advance knowledge of the task order

Each of 12 fresh seeds specifies a shuffled eight-task order. The learner has explicit task IDs and known boundaries. It may open one new channel in each pair of zero-based stages (1,2), (3,4), (5,6). Before training on a task it previews the first 48 current labeled samples from the first four batches. For each task, normalize the mean input weighted by signed label. Open early if the largest absolute cosine with previous directions is below 0.65, otherwise defer one stage. The implementation precomputes schedules for pairing. Each decision uses only current and past data.

All arms use rotating replay, the same batches and 1,024 Adam updates. The yoked control takes the preceding seed's schedule cyclically, giving exactly the same distribution of active channel-steps across the study. The shuffled control permutes labels only in the preview. The full-width arm starts with all five channels available. Active channel-steps describe the mask, not elapsed time or compute savings.

| Policy | Overall | Shared tasks | Novel tasks | Forgetting |
|---|---:|---:|---:|---:|
| Adaptive | 91.04% | 91.27% | 90.36% | 1.44 pp |
| Yoked | 88.69% | 93.01% | 75.72% | 1.14 pp |
| Early | 86.62% | 89.16% | 79.00% | 3.08 pp |
| Shuffled | 86.83% | 90.41% | 76.11% | 2.72 pp |
| Full width | 87.35% | 95.08% | 64.16% | 1.71 pp |

Adaptive gained 2.35 points over yoked with 7 wins, one tie and 4 losses. The effect came from the two novel tasks (+14.64 points), with a loss on the six shared tasks (−1.74). Forgetting measures the mean immediate-to-final accuracy drop on the first seven tasks. The cyclic control couples seeds and each order occurs once. Repeat with independently crossed seeds and orders before promoting this rule. Preview overhead and known boundaries remain assumptions.

## 2. Executing a program correctly from every starting state

Train on lengths 2, 4 and 8. Score 256 program presentations per seed and length with **all four starting states required**. A constant answer cannot pass a reversible program. Repeated and mirrored strings share symbols with training, and repeated presentations are possible. These tests probe new compositions of familiar operations.

In the first eight-seed study, first-step plus terminal supervision at length 64 on independent reversible strings yielded 0/2,048 correct families with soft propagation. For 2,010 families all starts gave the same predicted answer. FP64 propagation preserved both counts, pointing away from precision alone. Taking the best successor at each step gave 1,028 correct families. Selecting the most likely one-to-one assignment among 24 permutations per operation gave 1,204. This constraint is useful only when justified. Insert one collapsing operation and the assignment method necessarily fails the all-start test because a product of permutations cannot merge states.

The next eight seeds compared a factorized domain and symbol input (304 trainable parameters) against one entry for each domain–symbol pair (306 parameters). Hidden widths were 12 and 10, so this compares recipes rather than isolating the encoding alone.

| Length 64, independent reversible | Soft | Hard feedback | Assignment |
|---|---:|---:|---:|
| Factorized, terminal | 6.25% | 12.65% | 17.38% |
| Factorized, additional first step | 0.00% | 56.25% | 75.83% |
| Pair code, terminal | 50.00% | 75.00% | 79.98% |
| Pair code, additional first step | 100.00% | 100.00% | 100.00% |

The pair model with first-step labels learned every transition argmax across eight seeds. Soft propagation can work when the transition table is sufficiently accurate. The perfect result warrants a missing-entry test because the dictionary has only twelve entries.

## 3. Withholding one rule reveals a transfer limit

Hide symbol 0 of domain 3. Redirect training rows containing it to domain 0, which has identical coding. This preserves labels and changes domain frequencies. Force every 64-step test program to use the withheld symbol at its first step. On eight new seeds the pair model solved only **9/2,048** families. The factorized model solved 263. Supplying the equivalence of domains 0 and 3 solved all 2,048. The supplied mapping is an oracle control.

On eight further seeds, choose the donor with smallest squared difference between learned transition probabilities on the two visible symbols. Transfer only the missing entry. This selected domain 0 on every seed. Raw predictions solved 18 families, the next donor solved zero and nearest transfer solved 2,048. Then hold all observations fixed and replace the hidden transition with a different swap. The same transfer got **0/32** individual hidden transitions right but still completed 518 families. Composition can cancel a local error. Always report both tests.

### How much evidence is enough?

The compatible and conflicting worlds have identical training evidence. On a uniformly random choice between them any unqueried method has at most 50% expected exact-rule success. One noiseless probe distinguishes these two particular swaps because their outputs differ at every input. For arbitrary four-state permutations, observing k distinct transitions leaves (4−k)! possibilities. Three probes suffice. For unrestricted deterministic maps the remaining count is 4^(4−k), requiring four probes in the worst case. [Exhaustive enumeration](identification.json) confirms these counts. These guarantees assume a known class and noiseless direct observations.

## 4. Next controlled test

Separate query, reuse and growth. Sample fresh rules and independently permute domain IDs. Compare blind reuse, nearest transfer, always allocating a new entry, and querying the input on which surviving rules disagree most. Cross 0–4 paid probes with compatible and conflicting domains, including partial disagreement and noisy replies. Give all controls the same observation budget. Preserve all earlier domains during updates. Record exact hidden transitions, all-start success, earlier-task loss, new entries and utility after fees. Require a gain over the best matched control under both domain orders and explicit reporting of false transfers before scaling. The 144-fit scale grid remains conditional.

## Reproduce

Run from the repository root with PyTorch on CPU. Create an empty output directory named run first. Each training script regenerates its own data. Use a separate directory for fresh results.

```sh
python -B research/green/growth_online.py run/online.json
python -B research/green/all_starts.py run/projected.json
python -B research/green/pair_code.py run/pairs.json
python -B research/green/missing_pair.py run/missing.json
python -B research/green/infer_donor.py run/donor.json
python -B research/green/rule_evidence.py run/identification.json
python -B research/green/summarize_transfer.py run
```

The summary checks schedule matching, paired results under identical schedules, trial counts and the impossibility control. The JSON files contain per-seed counts. No claims rely on treating the 2,048 presentations as independent training replications.
