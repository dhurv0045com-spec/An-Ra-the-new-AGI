# Kaggle mechanism review

**The public verifier improved answer selection. The learned state-transport path supplied no detectable top-answer benefit at this budget.** Across the 12 fits, raw accuracy was 6.84%, verifier-guided accuracy was 15.61%, and the size-matched sham scored 5.68%. A random ranking combined with the same verifier has an expected accuracy of 14.82% on these cases. The learned ranking's advantage over this analytical control was 0.79 percentage points, with a paired bootstrap interval of −1.67 to +3.41 points.

## What ran

All 12 S3 fits completed on CUDA. The two architectures were RoPE (3,286,784 parameters) and QIOS (3,363,594 parameters). Each ran with and without the contrastive alignment loss at seeds 701, 877 and 1069. Each fit used 64 updates, four underlying examples per update and two separator renderings per example. The assessment used 32 held-out transfer worlds, eight per family. Each model saw 512 matched conditions spanning four cases, depths 2 and 32, and two public witness policies. The two test renderers supplied 1,024 token decisions per fit. Seeds, worlds, case IDs and targets matched across fits. The 12 cached fit records matched the 12 records in the combined results exactly.

## Architecture and alignment

| Architecture | Alignment | Correct under both renderers | Cosine margin | Guided accuracy | Sham accuracy | Top-four recall |
|---|---|---:|---:|---:|---:|---:|
| RoPE | Off | 6.64% | 0.0331 | 15.82% | 5.53% | 26.43% |
| RoPE | On | 6.51% | 0.0468 | 15.82% | 5.14% | 26.56% |
| QIOS | Off | 7.03% | 0.0283 | 15.36% | 6.32% | 26.30% |
| QIOS | On | 7.16% | 0.3181 | 15.43% | 5.73% | 26.30% |

Alignment raised QIOS's matched-minus-mismatched cosine similarity margin in all three seeds (+0.297, +0.277, +0.295). Its interaction with architecture on this representation metric averaged +0.276. The renderer transformation only changes separators. The mismatched comparison uses the next case from the same world, so the margin measures case discrimination across a narrow rendering change.

For answer correctness, the architecture-by-alignment interaction was +0.78, −0.39 and +0.39 percentage points by seed, averaging **+0.26 pp** (paired bootstrap −1.95 to +2.34 pp). With alignment enabled, the QIOS advantage over RoPE was +0.65 pp (−2.34 to +3.52 pp). All four average accuracies are close to the 6.25% uniform-choice benchmark for 16 possible states. The exact targets in this finite panel have unequal frequencies. Seed 1069's unaligned QIOS model emitted token 70 on all 512 first-renderer conditions. Every unaligned QIOS fit emitted three or fewer distinct states.

## Where the verifier gain came from

| Panel, pooled across fits | Raw | Guided | Sham | Unique public certificate |
|---|---:|---:|---:|---:|
| No witness | 6.84% | 6.84% | 6.84% | 0.00% |
| Twin witness policy | 6.84% | 24.38% | 4.52% | 91.41% |
| Depth 2 | 6.71% | 15.14% | 5.63% | 46.09% |
| Depth 32 | 6.97% | 16.08% | 5.73% | 45.31% |
| Automata | 7.29% | 13.54% | 6.25% | 32.81% |
| Register | 7.42% | 16.73% | 6.25% | 50.00% |
| Pointer | 6.77% | 16.73% | 5.47% | 50.00% |
| Prose | 5.86% | 15.43% | 4.75% | 50.00% |

The public transition table uniquely determined the correct answer for 234 of 512 matched conditions. Its remaining 278 sets contained all 16 states. The verifier selected the first allowed answer among the model's four candidates, reverting to the model's first candidate when necessary. On singleton cases, guided accuracy equalled top-four recall at 25.82%. All learned gains over raw selection occurred in these cases. The paired mean gain was +8.77 pp against raw selection (7.39 to 10.27 pp) and +9.93 pp against the shifted-mask sham (8.32 to 11.67 pp). The shifted mask actively excludes the valid singleton answer, which explains why the sham can score below raw.

A uniformly random state ranking followed by the same filter succeeds with probability 4/16 on singleton cases and 1/16 on all-state cases. On this panel its expected score is 14.82%. A second, post-hoc control returning the singleton whenever available and otherwise the learned top answer scores **49.51%**. Both can be evaluated from the recorded outcomes. These comparisons localize the gain to external public information and identify the learned top-four shortlist as a bottleneck.

## Frozen QIOS interventions

| Intervention | Renderer-token decisions changed | Change in both-renderer accuracy |
|---|---:|---:|
| Disable state transport | 0.00% | 0.00 pp |
| Disable Hexcore route | 0.33% | +0.07 pp |
| Disable attention route at the router | 2.77% | −0.33 pp |
| Invert router | 2.07% | −0.13 pp |

The transport intervention preserved every one of 6,144 top-token decisions across six QIOS fits. All six models also preserved their first-renderer top prediction when the witness policy changed for the same world, case and depth. Attention removal affected final answers more often. These are end-of-training, top-token interventions under near-chance performance. The export lacks logits for these interventions, so changes in probabilities, training dynamics or higher-budget solutions remain unmeasured.

## Reading the uncertainty

The CSVs retain the three effects by training seed and the paired world scores. Intervals use 10,000 two-way bootstrap replicates, resampling seeds and resampling worlds within each family, keeping all conditions within each selected world together. The percentiles describe sensitivity to the available seeds and worlds. An exact two-sided paired seed sign-flip test has a minimum attainable p-value of 0.25 with three seeds. These exploratory comparisons do not establish a seed-level discovery at 5%.

## Branch decision

Maintain the public verifier as a separate branch with both random-ranking and direct-singleton controls. Test partial public evidence yielding intermediate feasible-set sizes, including adversarial ambiguity, and record answer coverage alongside correctness. For the learned branch, use witness-sensitivity and a competent short-horizon state-tracking control before investing in larger QIOS runs. The present evidence supports retaining the alignment metric as a representation diagnostic. A future architectural promotion requires an improvement in answers and a reproducible causal dependence on state transport.

## Reproduction

Run `python review_mechanisms.py PATH_TO_HEXCORE_RESULTS_ZIP`. The script checks cached fit identities, pairing, targets and renderer-conjunction outcomes. It produces `mechanism_fits.csv`, `mechanism_worlds.csv`, `mechanism_strata.csv` and `mechanism_contrasts.csv`. The SHA-256 of the analyzed `mechanisms.json` member was `49bc72b7767b118f4097fe8428f2e85a24bda7e558060833ffe0abc17de0e4d9`.
