# DIA-44 | Can Janus plan three questions when replies are unreliable?

29 December 2026. Use the same six 20,061,979-parameter Janus United checkpoints as DIA-43. No training. Two new blocks, 942000000 and 943000000, each contain 24 worlds per Boolean panel (33–42). Keep the DIA-43 128 candidate programs, their order, the 32 initial observations, a pool of 64 and 160 held-out inputs. Every arm buys three distinct answers. The initial observations have the earlier noise schedule.

## Decisions before observing results

1. Compare three-step planning to greedy committee disagreement with the same belief update. Plan over four candidate questions at each of the first two turns, then all remaining questions, evaluating both possible replies. Maximize expected probability of exactly identifying the function. Limit the claim to this restricted tree. Require a gain of two percentage points per block at 10% errors, losing at most two points in clean conditions. If the gate fails, retain greedy as the control.
2. Compare the same greedy policy when paid answers have hard priority (DIA-43) or have finite likelihood under a fixed 10% error assumption. At 25% actual error require two points per block with at most two points lost at zero errors to replace hard priority. The policy never gets the actual error rate. Report corrected and falsely challenged labels separately. A challenge means the final program contradicts the paid reply. It does not trigger another query.
3. Compare the original Janus paired encoding, a noise-aware version and a planner that takes four Janus nominations at the root then uses committee continuation. Compare each with its nonneural counterpart. Require an advantage in both blocks and all seeds to recommend adding the network. Keep the old numeric adapter checks separate from the task metric.

Measure all eight paths through three binary replies. For each world and actual flip probability 0%, 10% and 25%, integrate over independent flips exactly. The same hypothetical answer tree is used throughout. Judge the selected program on all 256 inputs. Also score the 160 held-out predictions. Compare within worlds, with paired 95% intervals resampling within panel. Never count checkpoint or reply variants as independent samples. No sealed confirmation.

## Checks

The selector sees only candidate outputs on public inputs and the 32 initially supplied answers. Commit the full tree before looking up purchase outcomes. Check legal purchases, final choice, probability mass, scalar execution, serial/batch parity, weight identity and GAUNTLET stages. Record raw evidence outside Git. Compare small examples with exhaustive enumeration. Preserve timing costs and negative results.

## Exploratory correction after seeing the clean controls

The original diagnostic flags a reply when it contradicts the single selected program. To avoid accusing the teacher based on one guess, sum the probability mass of all programs contradicting the reply, using the same initial penalties and 10% assumed purchase error. Compare 50% and 80% thresholds on the saved question trees with no new observations. Report correct flags and false flags alongside the original diagnostic. Require fewer false flags and at least 80% of the original true flags at both nonzero error rates before recommending a replacement. This diagnosis does not change the reported program.
