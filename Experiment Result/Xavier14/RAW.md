# Xavier 14.2 | Raw backbone training and 16-skill retention

[Case-level comparison and metrics](../Gauntlet/XAVIER142_RAW.json) · [Trainer](../../research/green/xavier14_raw.py) · [Inference](../../research/green/xavier142.py) · [Store](../../research/green/xavier14_store.py)

## Decision

Keep the prior 14.1 scorer as a separate baseline. None of the three raw runs improved the original raw model's aggregate score. The replay checkpoint is packaged for further experiments because it retained the most raw performance and had the strongest copy accuracy. It lost eight previously correct raw answers, so it is not a forgetting-free replacement. The storage experiment succeeded independently.

## GPU experiment

RTX 4050 Laptop GPU, seed 14201, 1,000 updates per run, batch 24. All arms started from the same protected 14.0 checkpoint. Each changed all 115 parameter tensors of the 20,001,675-parameter network. Training used AdamW and BF16 autocast with FP32 prefix mixing. The original attention projections retained their protected directions. The opt-in parallel memory recurrence matched serial logits within 0.00000191 in the initial probe. Tests also compare gradients and outputs. Future-token leakage measured zero. All applicable Stage 0 checks passed.

Inference uses UTF-8 bytes, raw continuation likelihood and the original candidate scoring convention. There is no field extraction, formula interpreter, 14.1 transition head or external skill lookup in ranking. The optional named predictor store operates independently. The existing byte scorer retains up to 384 prompt bytes. The original 14.1 score used structured input processing and must be distinguished from the raw baseline.

| Run | Public correct /160 | Gained / lost vs raw | Recovered of 23 | Copy /256 | Novel input /256 | Legacy A, B, C, D /56 each |
|---|---:|---:|---:|---:|---:|---|
| Raw start | 39 | — | 0 | 0 | 0 | 14, 14, 12, 0 |
| Mixed | 38 | 20 / 21 | 6 | 54 | 24 | 9, 11, 6, 0 |
| Replay and alignment | 39 | 8 / 8 | 4 | 122 | 6 | 16, 21, 8, 0 |
| Induction and replay | 38 | 10 / 11 | 4 | 0 | 93 | 13, 6, 5, 0 |

Every raw arm passed five public tests, failed eight and had one inapplicable. All live case outcomes matched cold reloads. Only the replay arm passed both applicable cross-arm checks. No independent sealed confirmation. Relative to 14.1's 137 correct, these arms respectively lost 105, 102 and 103 previously correct cases. Gains across arms cannot be added together.

The mixed arm uses synthetic copy and affine mapping episodes plus periodic prior-task replay. The replay arm uses 25% old examples on every update, distillation on old answers and an auxiliary attention loss on generated addresses available only during training. The induction arm replaces copy episodes and alignment with novel-query prediction and weights the last answer byte. Legacy tasks are monitored independently. These are joint recipe changes, not single-variable causal estimates.

The synthetic probes use 64 draws per rendering and four renderings per task. Novel inputs use permutations over seven symbols. Four examples already exclude four possible labels. Even random selection among the remaining labels has expected accuracy 33.3%. The induction arm reached 36.3%, weak evidence for discovering an actual rule. The replay arm got 63/64 on the shortest copy rendering and 23, 14 and 22 on the others. This transfer gap warrants more work.

## Why 23 is a misleading target

Of the 23 earlier errors, seven had zero demonstrations, six had irrelevant text with nonzero shot count, six had corrupted labels, three had a single usable example and one had two clean examples. The public C06 score explicitly requires clean four-shot accuracy to exceed corrupted and zero-shot performance. Perfect answers on all controls would defeat that criterion. The models received no benchmark answers or lookup table during training. A recovered control may be a lucky guess. The next experiment should separate answerable tasks from missing-evidence decisions, measure calibrated abstention and use fresh examples where the query is identifiable. Report correct-to-wrong transitions alongside gains.

## Continual skill storage

Imported all six previously saved predictors and learned ten additional continuous functions with different coefficients and input dimensions. Each new task used 256 observations including 64 validation points and 512 separate test points. Each earlier task was retested after each addition. Across 137 task checks, including reopening the store, all predictions matched exactly. Median performance is less important here than the identity of each retained prediction. A noise control was rejected and a duplicate key was protected.

The store holds at most eight cached predictors, with training workspace additional. It used 340,677 bytes on disk for 16 skills and the index. It loaded predictors 116 times and evicted 109 resident copies in the first session. More tasks require more disk. Keys are supplied explicitly. This single-writer store does not infer context automatically or prevent drift in shared backbone weights.

## Reproduction

Use the repository platform checks and CUDA environment. The original saved checkpoints and scorecards are external inputs. Run from the repository root, using new output directories. The package contains raw.pt, skills and checksums. It needs the project source.

~~~sh
python -m research.green.xavier14_raw ../X14-run/protected.pt ../X142-full ../X14-rescore/protected
python -m research.green.xavier14_raw ../X14-run/protected.pt ../X142-retain ../X14-rescore/protected --retain
python -m research.green.xavier14_raw ../X14-run/protected.pt ../X142-induction ../X14-rescore/protected --retain --induction
python -m research.green.xavier14_expand ../X14-wide/continual.pt ../X14-run/protected.pt ../X142-memory
python -m research.green.xavier142_report .. X142_summary.json
python -m research.green.xavier142_package .. X142-retain ../Xavier142-pilot.zip
~~~

~~~python
from research.green.xavier142 import Xavier142
agent = Xavier142.load("raw.pt", "skills", device="cuda")
print(agent.complete("1>4 2>0 1>"))
# agent.online.predict("field_0", points)
# agent.online.discover("another_name", pool, measure, budget=256)
~~~

The 37-test regression suite passed. The locally assembled archive was extracted and compared against the original raw rankings and all 16 skill outputs.
