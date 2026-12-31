# DIA-43 | Recovering Boolean rules with a wider search

**Decision. Keep the wider committee for clean follow-up questions. Keep Janus experimental as a question selector.** With the same 32 observations and three questions, the revised committee recovered 315 of 480 functions, up from 277 for the DIA-42 committee on those same worlds. The correct function was on the new shortlist in 456 cases. Selection now accounts for 141 of 165 misses.

[Plan](DIA43_PLAN.md) · [Per-seed results](../../Experiment%20Result/BALAH/DIA43.json) · [Implementation](../../experiments/dia43.py) · [Runner](../../tools/run_dia43.py) · [Rescore](../../tools/audit_dia43.py)

## First iteration | Candidate coverage and trusted replies

DIA-42 kept eight candidate programs. We retained those eight, enumerated 1,215,270 distinct read-once chains with four to six inputs, then filled the remaining 120 places by observed error count, preferring shorter chains on ties. The operators AND, OR and XOR and the program grammar are supplied. The larger bank is an engineering intervention, separate from training Janus.

Each block contains 24 worlds from each of the ten DIA-33 through DIA-42 panels. A policy chooses three different queries from 64 possible inputs. It receives a clean answer to each. Only a function matching **every one of the 256 outputs** earns credit. The raw receipts also score 160 withheld examples per world.

| Measure or selector | Block A / 240 | Block B / 240 | Total / 480 |
|---|---:|---:|---:|
| Correct function among 8 | 155 | 149 | 304 |
| Correct function among 128 | 229 | 227 | 456 |
| Original 8, original committee | 145 | 132 | 277 |
| Original 8, prioritize clean replies | 153 | 144 | 297 |
| Wider 128, first available questions | 134 | 119 | 253 |
| Wider 128, original committee | 158 | 139 | 297 |
| Wider 128, prioritize clean replies | **165** | **150** | **315** |
| Original Janus on 8 | 120–121 | 98 | 218–219 |
| Janus on the leading 8 of 128 | 122–123 | 104 | 226–227 |
| 75% committee and 25% Janus uncertainty | 161–164 | 147–150 | 309–312 |

The revised committee gives priority to candidates with the fewest contradictions on paid answers. It also doubles the penalty on initial mistakes when estimating uncertainty. These two changes were tested together. The experiment does not isolate their individual effects. Hard priority is unsuitable when the new teacher can lie.

Against the original committee, the revised method gained 24 worlds and lost four in A, then gained 26 and lost eight in B. Improvements were 8.33 percentage points (paired 95% bootstrap interval 4.17 to 12.50) and 7.50 points (2.92 to 12.08). Each interval resamples worlds within each panel 5,000 times. Both blocks passed the two-point criterion. Shared functions limit generalization beyond this simulator.

## Second iteration | The Janus input representation

Two further blocks used fresh transcripts. Janus normally receives an eight-column input and a target with four copies of a label followed by four copies of its complement. In the new encoding, it receives the four leading programs and their complements. The same shortlist determines the final answer. A four-program vote tests whether a neural predictor adds useful information.

| Selector | Block C / 240 | Block D / 240 | Total / 480 |
|---|---:|---:|---:|
| Janus, eight distinct programs | 119 | 131–132 | 250–251 |
| Janus, four programs and complements | 154–155 | 166–174 | **321–328** |
| Equal vote on the same four programs | 158 | 173 | 331 |
| Wider committee | 167 | 176 | 343 |
| Committee, lower weight on last eight observations | 168 | 184 | 352 |
| Same weights assigned to shuffled positions | 159 | 171 | 330 |

Every checkpoint improved in both blocks under the new encoding. None beat the four-way vote on the combined score. The best timing-sensitive policy improved by one world in C and eight in D. Its gain in C was uncertain (95% interval −2.08 to +2.92 points). A shuffled schedule lost ground. The simulator often places errors near the end, so this is weak evidence for general reliability estimation.

## Where the system still breaks

| Panel | Original A+B | Wide A+B | Wide C+D | Lower late weight C+D |
|---|---:|---:|---:|---:|
| 33 Balanced | 45 | 46 | 45 | 45 |
| 34 Parity | 48 | 48 | 48 | 48 |
| 35 Mixed operators | 48 | 48 | 48 | 48 |
| 36 Six inputs | 20 | 23 | 28 | 27 |
| 37 Active coverage | 35 | 37 | 40 | 38 |
| 38 Late error | 18 | 25 | 28 | 29 |
| 39 Two late errors | 7 | 15 | 21 | 27 |
| 40 Early and late errors | 15 | 23 | 19 | 23 |
| 41 Source change | 18 | 26 | 33 | 34 |
| 42 Intermittent sources | 23 | 24 | 33 | 33 |

Each column scores 48 worlds per panel. Compare within a pair of columns. C+D uses different worlds from A+B. The largest open question is how to distinguish uncertain programs with only three replies. The next test should compare a three-question decision tree with greedy disagreement, using the same proposals, with a second condition where purchased answers can also be wrong.

## Evidence and limits

- On 29 December 2026, six frozen Janus United checkpoints (20,061,979 parameters each) ran locally on the RTX 4050. Training seeds 401, 409 and 419 each supplied a clean and noise-trained model. Ranges are per-checkpoint outcomes. The 960 input orders included 904 distinct functions. Repeated models are not additional independent trials.
- Across four blocks, generating the original proposals took 33.61 seconds and expansion added 40.78 seconds, plus approximately one second to build the bank per process. The packed truth vectors use 38,888,640 bytes, excluding expression strings and temporary storage.
- The first neural attempt stopped on inconsistent decisions across batch sizes. Its results were excluded. Padding inference to a fixed 32-row kernel shape passed grouped and singleton decision comparisons on one case per panel and block per checkpoint. No weight update was performed.
- Palantiri health checks, shields and GAUNTLET calibrations passed. Each accepted checkpoint recorded Stage 0 counts of 9 pass, 0 fail, 1 inapplicable, 0 adapter errors and Stage 1 counts of 4 pass, 0 fail, 10 inapplicable, 0 adapter errors. Both Stage 2 comparisons had 2 pass, 0 fail, 2 inapplicable and 0 adapter errors. Stage 2 compared the mixed or paired neural policy across checkpoints. The numeric adapter lacks the full cognition battery. Sealed confirmation remains open.
- The independent audit checked candidate uniqueness, coverage, paid query bounds, the winning program under the recorded answers and every chosen program's truth table against scalar execution. A second rescore produced an identical metrics file. The audit does not certify optimal question choice. Raw evidence is in `../United43-20261229-1548` outside Git.

## Reproduce

After the repository gates, use the CUDA environment with NumPy 2 and the original owner archive. Use a fresh output folder.

```powershell
../.venv-cuda/Scripts/python.exe -m tools.run_dia43 ../fresh43 --archive ../../MERIDIAN_RESUME.zip
../.venv-cuda/Scripts/python.exe -m tools.run_dia43 ../fresh43 --archive ../../MERIDIAN_RESUME.zip --revision
../.venv-cuda/Scripts/python.exe -m tools.audit_dia43 ../fresh43 ../fresh43/summary.json
```
