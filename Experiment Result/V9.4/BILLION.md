# V9.4 BILLION | What did a billion bytes buy?

20 December 2026 · S50 · seed 701 · [Evidence tables](BILLION_METRICS.json) · [Gauntlet](../Gauntlet/V94_BILLION/REPORT.md) · [Earlier volumes](REPORT.md)

**Both models finished.** They can execute unfamiliar programs in the practiced layout. Give them fewer operations and they almost completely lose that ability. The most useful next investment is to find out how they locate each instruction when producing its state.

## The same eight questions, three ways

Take a 12-instruction program. Score only the first eight states. Replace the last four instructions with four from a different program of the same family. The correct first eight answers cannot change. Finally remove the last four and move the question mark forward. This time the model has less information to read, but all the necessary information remains.

| First eight states all correct, same 96 cases | AdamW | MuonV3 |
|---|---:|---:|
| Original 12 instructions | 94 | 93 |
| Replaced suffix, still 12 | 94 | 91 |
| Correct under both 12-step versions | 94 | 91 |
| Cut to eight | **0** | **0** |

These are the first 96 fresh cases, 24 per family. The replacement comes from four indices ahead, wrapping within 96. This controlled change shows that the failure does not require a harder problem or additional reasoning steps. It also weakens the idea that the specific trailing instructions supply essential clues. Removing them changes several things together, including delimiter position, instruction-to-answer distance and the visible count. **Which internal mechanism breaks remains unresolved.**

## Performance on new programs

Exact means every state must be right. Each row contains 96 programs per family. The first row is the registered endpoint. The other rows are exploratory CPU evaluations of the final weights, designed after seeing the run.

| Programs | AdamW /384 | MuonV3 /384 |
|---|---:|---:|
| Registered 12 | 370 (96.35%) | 358 (93.23%) |
| Fresh 12 | 369 (96.09%) | 365 (95.05%) |
| Fresh 12, initial state incremented modulo 64 | 376 | 365 |
| First eight only | 0 | 1 |
| Extended to 16 | 0 | 1 |

Fresh seed 940019 uses the same held-out instruction hash partition. All 768 original and fresh instruction sequences are distinct. For 16 steps we append the first four instructions of the next same-family case with wraparound. Both isolated Muon successes were memory cases. Even with correct preceding states supplied, AdamW got only 127/3,072 individual outputs right at eight steps and 327/6,144 at sixteen. MuonV3 got 466 and 1,004 respectively. Error propagation alone cannot explain that collapse.

Changing the initial state changed the correct trace on 280/384 programs. Both original and edited traces were correct on 260/280 for AdamW and 248/280 for MuonV3. That rules out a policy that simply ignores the initial state on those pairs. These are fresh instances of known rules. They do not test learning a new rule.

## Where the wrong answers begin

| Registered family | AdamW traces /96 | MuonV3 traces /96 | AdamW correct bytes /1,152 | MuonV3 correct bytes /1,152 |
|---|---:|---:|---:|---:|
| M · modular affine update mod 61 | 83 | 72 | 1,083 | 908 |
| B · shift, XOR and add mod 64 | 95 | 94 | 1,151 | 1,136 |
| R · four memory keys with deletion | 96 | 96 | 1,152 | 1,152 |
| G · choose an operand using one state bit | 96 | 96 | 1,152 | 1,152 |
| Total | 370 | 358 | 4,538 | 4,348 |

Checking only the last state gives 371 and 366. Checking only one byte can miss a wrong intermediate computation. G tests binary routing, a much narrower operation than graph search. Always copying operand A or B would score 592 or 574 of 1,152 routing positions. Always predicting an empty key gets 687 memory positions. Neither accounts for the perfect scores.

**MuonV3 has an unusually specific failure.** All 24 modular misses first diverged at state one. Provide the true first state and require every remaining prediction to be correct. MuonV3 goes from 72 to **96/96**. AdamW goes from 83 to **84/96**. Its other 12 failures start at steps 3 through 12. The first state is supplied by an oracle in this diagnostic and earns no unassisted credit.

The prompt encodes the starting state as two decimal digits. Later states are single characters from a 64-symbol alphabet. This creates a plausible conversion bottleneck. The first output also follows a delimiter instead of a state, and its position is unique. No observation here separates those explanations. A useful next check is to compare errors for the same arithmetic transition placed first and second, with the earlier state supplied correctly and the total width held fixed.

Across all families, correct previous states raise individual correct predictions from 4,538 to 4,593 for AdamW and from 4,348 to 4,582 for MuonV3. This quantifies the difference between a local mistake and its downstream consequences.

## When the skills arrived

All six readings used the same 384 public prompts. Times are cumulative training worker hours. CE is the mean training loss over the preceding 256 updates, including the prompt.

| Update | Approx. million targets | AdamW exact | MuonV3 exact | Hours A / M | CE A / M |
|---:|---:|---:|---:|---:|---:|
| 2,560 | 21 | 183 | 2 | 0.65 / 1.07 | 2.293 / 2.537 |
| 8,192 | 67 | 265 | 1 | 2.08 / 3.43 | 2.098 / 2.451 |
| 30,518 | 250 | 303 | 175 | 7.74 / 12.37 | 1.923 / 2.150 |
| 61,036 | 500 | 352 | 281 | 15.48 / 23.40 | 1.910 / 1.959 |
| 91,553 | 750 | **379** | 312 | 23.01 / 35.18 | 1.90849 / 1.91834 |
| 122,071 | 1,000 | 370 | **358** | 30.44 / 47.00 | 1.90791 / 1.91007 |

AdamW's first 183 exact answers were entirely memory and routing. By 67M it also solved 74 bitwise cases but zero modular ones. Modular execution grew from 16 to 65 to 91 before falling to 83. In the last quarter AdamW lost 12 previously correct programs and gained three despite a lower training loss. MuonV3 lost four and gained 50, including a net gain of 45 modular traces. Stopping both at 750M would have disadvantaged MuonV3. Selecting AdamW's public peak retrospectively would bias the comparison. The final export lacks the 750M weights for a fresh retest.

At roughly 23 worker hours the nearest observations are 379 versus 281, at different exposures. At equal final exposure the lead is 12 cases. Both solve 347, only AdamW solves 23, only MuonV3 solves 11 and both miss three. An oracle could select 381 correct answers. We have no such selector. The two-sided exact paired test on 34 discordant prompts gives p ≈ 0.0576 under exchangeable wins. This describes prompt variation within one seed only. The fresh gap shrinks to four. **Use AdamW as the speed baseline. An optimizer ranking across seeds is unproven.**
## What the training budget actually measured

Each model has 49,764,480 parameters. Each completed 122,071 updates × 8,192 targets = **1,000,005,632 byte targets**. Each update accumulates two batches of 64 independent records. The 15,625,088 records per arm contain 52 prompt bytes and 12 answer bytes each. Only 187,501,056 targets are state predictions. The nominal 20.1 targets per parameter therefore includes random operands and syntax. This experiment cannot establish the compute-optimal data ratio for S50 or language performance.

Both arms used the same deterministic generator, seed, record schedule and core architecture. Instruction hashes partition train and evaluation independently of starting state. The histories begin with matching recorded loss and gradient norm. No independent logs hash each realized minibatch. The optimizer comparison holds nominal learning rate at 0.0001 and weight decay at 0.01. HexCoreMuonV3 is a hybrid, with eligible matrices on Muon and other parameters on its fallback path.

| Resource or update diagnostic | AdamW | HexCoreMuonV3 |
|---|---:|---:|
| Training worker hours | 30.441 | 46.999 |
| Mean targets per worker second | 9,125 | 5,910 |
| Pre-clip gradient norm above 1 | 208/122,071 | 122,071/122,071 |
| Median relative change, first 8,192 updates | 0.000875 | 0.0000329 |
| Median relative change, last 8,192 | 0.000498 | 0.0000357 |
| Reported peak allocation, bytes | 3,196,600,320 | 2,990,533,632 |

MuonV3 required 54.4% more worker time. The update probe samples the largest gradient-bearing tensor every 128 updates starting with the first. Its early change differs by roughly 26.6×. It cannot describe all layers. Global clipping occurs before the optimizer step. Clipping frequency alone does not measure how an adaptive or orthogonalized update changes. Before attributing the gap to the optimizer family, match early realized layer changes in a short calibration run, record per-group gradients and step norms, then evaluate independent seeds at equal exposure and equal time.

Six T4 session records sum to **47h 07m 59s** before final packaging. Their durations in hours were 9.58, 9.57, 7.07, 9.57, 9.57 and 1.77. The two workers accumulated **77h 26m 25s** together because they overlapped. Neither number measures owner time between sessions. GPU utilization is unknown. Two visible devices and allocated memory cannot establish saturation.

## Decision for the next run

1. **Use the frozen weights first.** Cross 8, 12 and 16 instructions with fixed answer position versus natural position. Move equal-width filler before the program or between the last instruction and the delimiter. Use multiple filler alphabets and matching 12-step controls. If restoring the original distance rescues the same first eight outputs across fillers, prioritize relative instruction addressing. If only the familiar overall layout works, test boundary recognition separately. Filler is itself unfamiliar, so a negative result alone cannot settle this.
2. **Separate initialization from repeated computation.** Compare identical modular transitions at positions one and two. Match state values and operands, supply the preceding state, and stratify by decimal digit and operation. Then compare decimal and single-symbol initialization with matched training and widths. A gain confined to the first state supports an input conversion fix.
3. **Test the simplest repair against an architectural alternative.** Compare fixed length, mixed lengths with the unchanged core, and the same mixture with an explicit instruction index shared with each output. Include shuffled indices as a control. Match state supervision, disclose total input bytes and compute, and pair at least three seeds. Train on 6, 10, 12 and 14. Reserve 8 for interpolation and 16 and 20 for extrapolation. Select checkpoints on separate validation cases. Require improved held-out exact traces on every seed with at most two percentage points lost at 12. Report each family, first error and cost. If mixed lengths alone match the indexed model, keep the simpler training change.

No architecture promotion, rule-learning claim or further billion-target launch follows from this single seed.

## Audit and reproduction

FULL and ANALYSIS passed the original verifier at source df5efe94e58f42f071e3af1711cb654f0f635143. Shared content matched apart from the two archive integrity files. The two ZIPs represent one experiment. Both final weight hashes matched. All 244,142 update rows were consecutive with finite loss, timing and gradient norm. Replaying six panels per model with the separate solver covered 4,608 traces. The final weights are inference snapshots. Intermediate weights and optimizer states for arbitrary rollback are absent. Cursor consistency cannot prove bitwise equivalence to uninterrupted CUDA training.

A CPU forward pass along each saved output prefix matched all **9,216/9,216** next-byte decisions. For new cases we evaluated causal argmax along gold prefixes. A whole trace is exact precisely when all predictions agree, since a greedy decoder follows that path until the first error. Individual gold-prefix counts evaluate local transitions and must be kept separate from saved free-running position accuracy. The first-state intervention applies the same criterion from state two onward.

For archive verification use the original source, Python 3.12, PyTorch 2.11 and V94_VOLUME=billion. Call experiments.v94.delivery.verify with each archive Path and the source hash above. Then use this report revision for the CPU audit. Set FULL and ANALYSIS to the two verified paths. No training or GPU is required.

```bash
export V94_VOLUME=billion
for mode in native diagnose parity gauntlet
do
  python -m tools.v94_final "$FULL" audit "$mode" || exit 1
done
python -m tools.v94_trajectory "$FULL" "$ANALYSIS" audit > summary.json
```

Timing and floating-point parity can vary by host. In the tables, left/right mean AdamW/MuonV3 for the final comparison and 75%/final for within-run changes. The JSON includes archive digests, session records, per-family curves, interventions and Gauntlet counts. The private archives and model files stay outside Git.
