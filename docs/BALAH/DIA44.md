# DIA-44 | When should Janus doubt an answer?

**Keep the noise-aware update for further experiments. Keep greedy committee disagreement as the reference question policy.** Giving every purchased reply absolute priority was costly when the teacher made mistakes. Considering all three future answers added little once the system could reconsider a reply.

[Before-run decisions](DIA44_PLAN.md) · [All results](../../Experiment%20Result/BALAH/DIA44.json) · [Error flags](../../Experiment%20Result/BALAH/DIA44_FLAGS.json) · [Policy](../../experiments/dia44.py) · [Runner](../../tools/run_dia44.py) · [Independent judge](../../tools/audit_dia44.py)

## Two fresh blocks, 480 worlds

Each block contains 24 worlds from each of ten Boolean panels inherited from DIA-43. There were 480 distinct input orders and 460 distinct functions. In each world the system had 32 initial observations, 128 candidate programs, 64 possible questions and 160 withheld inputs. Each strategy could buy three answers. The correct program reached the shortlist in 229 of 240 worlds in each block.

We built a complete tree of seven decisions and eight possible endings from public information before scoring it. For each ending the judge calculated how many answers would have been wrong along that particular path. With an independent error probability p, a path with k wrong answers has probability p^k (1-p)^(3-k). We summed over all eight paths. **The noisy percentages below are expected recovery rates under simulated independent errors.** The policy never saw the actual error rate. A program succeeded only if it matched all 256 outputs.

| Selection and update | Clean answers | 10% error | 25% error |
|---|---:|---:|---:|
| Janus, paid answers take priority | 70.63% | 51.66% | 30.11% |
| Janus, noise-aware | 70.66% | 57.43% | 41.24% |
| Janus proposes the first options, planner selects | 70.59% | 57.51% | 41.20% |
| Greedy committee, paid answers take priority | 71.46% | 52.25% | 30.41% |
| Greedy committee, noise-aware | 71.25% | **58.60%** | **42.53%** |
| Committee with three-question planning | **72.08%** | 58.49% | 41.64% |

Janus rows average six frozen 20,061,979-parameter checkpoints, using seeds 401, 409 and 419 with clean and noise-trained partners. The same worlds were reused across checkpoints. The committee uses supplied symbolic programs. Its performance cannot be attributed to the neural model.

### What worked

The original evaluation ranked candidates first by contradictions on purchased answers and only then by initial error count. The revised version assigns a penalty of 2 per initial mismatch and log(9) per purchased mismatch, corresponding to a 10% assumed error rate. This allows strong prior evidence to outweigh a dubious reply. The policy uses the resulting distribution both for asking questions and for making a final choice.

All six neural checkpoints gained in both blocks at both nonzero error rates. At 25% error the block-level gains ranged from 9.73 to 12.45 percentage points. Under clean replies, changes were within 0.42 points in either direction. The nonneural comparison also passed the decision criterion. Of 480 clean functions, it recovered 342 instead of 343. At 10% noise the improvement was uneven, including a small loss on DIA-40. Parity and mixed-operator cases accounted for much of the gain.

| Paired gain in percentage points | Block A, 95% interval | Block B, 95% interval |
|---|---:|---:|
| Noise-aware committee vs priority, 10% errors | +6.32 [4.17, 8.35] | +6.38 [4.55, 8.08] |
| Noise-aware committee vs priority, 25% errors | +11.85 [9.90, 13.74] | +12.38 [10.59, 14.19] |
| Planner vs noise-aware committee, 10% errors | +0.51 [−0.54, 1.92] | −0.71 [−1.09, −0.34] |
| Planner vs noise-aware committee, 25% errors | −0.53 [−1.41, 0.41] | −1.25 [−1.90, −0.59] |

Intervals use 2,000 paired bootstrap resamples of worlds within each panel. They describe the simulator and fixed policy. They do not measure the range of real teacher behaviors or account for repeated functions across blocks.

### What failed

The planner evaluates four options at each of the first two steps, then every remaining question. It sums the best attainable candidate mass under either reply. This is approximate planning over a restricted set. With clean answers it solved 346 functions versus 342 for the simpler policy. With 10% noise it missed the two-point criterion in both blocks. Its two committee tree builds took 6.02 seconds combined, versus 0.30 seconds for greedy disagreement on this machine. These times exclude candidate generation, audit and parity runs.

Janus supplied four first-question proposals in the neural planning variant. There was no consistent advantage over symbolic proposals. The 128-program shortlist imposes a ceiling even on a perfect selector. It also cannot detect when the whole candidate family is wrong.

### Can the system identify bad replies?

We counted a warning when the final program contradicted a purchased reply. Then we tried warning only when the combined probability of programs contradicting that reply exceeded a threshold. This diagnostic used the same questions and did not change the selected program.

| Noise-aware greedy policy | Expected true warnings | Expected false warnings | Actual bad replies in expectation |
|---|---:|---:|---:|
| Final program, 10% error | 33.55 | 1.29 | 144 |
| At least 50% probability, 10% error | 30.02 | 1.42 | 144 |
| At least 80% probability, 10% error | 20.40 | 0.08 | 144 |
| Final program, 25% error | 67.88 | 4.45 | 360 |
| At least 50% probability, 25% error | 60.89 | 4.31 | 360 |
| At least 80% probability, 25% error | 39.61 | 0.42 | 360 |

The high threshold reduced false accusations but retained only about 58–61% of the original true warnings. Neither threshold met the requirement for fewer false warnings while retaining at least 80% of true warnings at both error rates. The original diagnostic still missed most errors. Do not equate better recovery with reliable error detection.

## Verification and next decision

Palantiri health checks, shields, IVIL and GAUNTLET calibrations passed. Each checkpoint had 9 passes and 1 inapplicable Stage 0 test, then 4 passes and 10 inapplicable Stage 1 tests. Stage 2 had 2 passes and 2 inapplicable tests. No stage reported a failure or adapter error. Stage 2 compared clean Janus-assisted planning outcomes across checkpoints. The numeric interface does not support all cognition tests. There is no sealed confirmation.

The audit checked question uniqueness, endpoint choices, probability mass, held-out accuracy and scalar execution of selected functions. Checks included serial decisions on one case per panel per block, weight digests and exhaustive small-tree comparisons. A separate calculation reproduced the warning counts. The campaign used the RTX 4050 for bounded evaluation only. No training or production policy change occurred.

**Next test.** Compare buying a third new label with rechecking a suspicious answer from an independent source. Keep the same total budget. Include a source that repeats its previous mistakes to test whether rechecking creates false confidence.

## Reproduce

After the repository health gates, run from the BALAH checkout with NumPy 2 and CUDA. The owner archive and raw evidence stay outside Git. The original receipts are in `../United44-20261229-2057`.

```powershell
../.venv-cuda/Scripts/python.exe -m tools.run_dia44 ../fresh44 --archive ../../MERIDIAN_RESUME.zip
../.venv-cuda/Scripts/python.exe -m tools.audit_dia44 ../fresh44 ../fresh44/DIA44.json
../.venv-cuda/Scripts/python.exe -m tools.diagnose_dia44 ../fresh44 ../fresh44/DIA44.json ../fresh44/DIA44_FLAGS.json
```
