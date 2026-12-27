# Xavier 14.1 | Neural reasoning and continual learning

[Curated scores and checkpoint hashes](../Gauntlet/XAVIER14_NEURAL.json) · [Network](../../research/green/xavier14_neural.py) · [Online learner](../../research/green/xavier14_online.py) · [Original pilot](README.md)

## Result on the RTX 4050 Laptop GPU

The original protected neural checkpoint passed 5 checks, failed 8 and had no A04 diagnostic. The new neural scorer passed all 14 live, after acquiring six additional tasks and after cold reload. Of 160 paired outcomes, 39 stayed correct, 98 improved and 23 stayed wrong. **All 23 remaining errors concern few-shot inference**, including sparse, irrelevant or misleading demonstrations. The C06 criterion measures the benefit of clean four-shot demonstrations over zero-shot and corrupted controls. Only two clean four-shot cases contribute to its positive score. Passing C06 does not establish robust general induction.

| Former failure | New measurement |
|---|---|
| A03 causal ablation | Accuracy 1.00 clean, 0.25 muted, 1.00 after a norm-preserving rotation |
| C01 composition | 24/24 including depth six |
| C02 graph traversal | 16/16 |
| C03 memory revision | 16/16 including deletions |
| C04 action choice | 24/24, four distinct actions, zero mean regret |
| C05 four-view evidence | 8/8 consistent groups |
| C06 demonstrations | 100% clean four-shot, 0% zero-shot and corrupted four-shot |
| C07 alternate format | 100% native and alternate accuracy |

A04 now measures the number of recurrent transitions and the difference between a single transition and full execution. The program length supplies the iteration budget. This does not show autonomous depth selection. No adapter errors occurred. Two Stage 2 checks passed and two were unavailable. No sealed independent confirmation.

## Attribution and limitations

The original 20,001,675-parameter checkpoint is frozen. A 1,051,268-parameter trainable transition layer consumes Xavier hidden-state representations. The extended model has 21,052,943 parameters before new tasks and 21,080,089 afterward. The original byte network alone has not been retrained. The new layer is shared by arithmetic transitions, key and recency attention, acquisition decisions, demonstration-conditioned outputs and a next-byte distillation objective. It trained for 3,500 AdamW steps with seed 14101. Training data are generated primitives, synthetic mappings, random records and simulated economic outcomes. No Gauntlet cases were used as training examples.

These results use the network's choices method. A hand-written tokenizer normalizes known public formats, binds local names, maps deletions to a special symbol, supplies operator identifiers, numeric inputs and iteration counts, and indexes candidate outputs. The neural network computes transition scores and attention. It calls neither the previous Xavier 13 answer interpreter nor the finite formula library. When a mapping has fewer than two distinct inputs or contradictory demonstrations it uses the original neural prior. Unknown syntax can also fall back. This is structured neural inference. Raw text continuation has not achieved the reported scores.

Public failures informed development. Initial primitive sampling excluded some valid multiplication inputs and lost two depth-six cases. Training over the representable range fixed both. A single one-shot regression motivated preserving the neural prior under insufficient evidence. The final evaluation therefore measures engineering progress on a known panel. Independent generated challenges scored 64/64 programs and 64/64 renamed graphs at each depth 3, 8 and 12. Those probes supply structured inputs directly, use familiar operators and restrict intermediate values to 0–127. They test new compositions, not previously unseen operator semantics.

## Online rule acquisition

A new task supplies a name, numeric inputs, an observation callback and output type. Three small neural predictors train on observations without any list of formulas. The active strategy requests points with high ensemble disagreement. A single-use validation split decides whether to store an isolated predictor. The model receives 256 measurements per task, including 64 for validation. Each accepted predictor was then evaluated on 512 new points. Both strategies saw the same pools and budgets.

| Task | Metric | Active | Random |
|---|---|---:|---:|
| Oscillation | Relative MSE ↓ | 0.0093 | 0.0057 |
| Interaction surface | Relative MSE ↓ | 0.0042 | 0.0080 |
| Distance interaction | Relative MSE ↓ | 0.0399 | 0.0192 |
| Disk membership | Accuracy | 99.41% | 97.07% |
| Opposite signs | Accuracy | 99.80% | 98.83% |
| Direction | Accuracy | 99.02% | 97.66% |

Both rejected the random-noise control. Active selection improved all three classifiers and one regression in this seed. Relative MSE divides test squared error by target variance. Each earlier predictor's test outputs remained identical through subsequent learning and reload. The original parameter digest and A–D evaluations matched exactly. All 160 public outcomes were unchanged after online acquisition.

Each new task occupies one of eight slots. The trained checkpoint has two free slots. Existing names cannot be overwritten. This preserves old predictors by isolation and consumes additional capacity. The experiment does not demonstrate unlimited memory, automatic task segmentation, unlabelled discovery or transfer between separately learned predictors.

## Running and extending

Run the repository platform and Gauntlet gates first. Use trusted local artifacts and fresh output directories. The prior directory is the original protected arm's stable Gauntlet scorecard directory. The commands below reproduce the current implementation. The verified final comparison uses the current sparse-evidence fallback. The initial training report in the curated metrics predates that fallback.

~~~sh
python -m research.green.xavier14_neural_train ../X14-run/protected.pt ../repeat ../X14-rescore/protected
python -m research.green.xavier14_neural_probe ../repeat
python -m research.green.xavier14_discovery ../repeat
python -m research.green.xavier14_verify ../repeat ../X14-rescore/protected ../verified
python -m unittest tests.test_xavier14_neural tests.test_xavier14 tests.test_xavier13 tests.test_xavier13_reasoning tests.test_ivil_causal tests.test_ivil_5model_20m
~~~

~~~python
from research.green.xavier14_neural import Neural14
model = Neural14.load("../X14-wide/continual.pt", "cuda")
print(model.choices(["x0=6; ops=add4,mul3"], [["27", "30", "33"]]))
# For a fresh eight-slot store load neural.pt instead.
# model.online.discover("new_task", pool, observe, classes=1, budget=256)
# model.online.predict("new_task", new_points)
~~~

Next test blinded renderings, operator combinations outside the training distribution and noisy demonstrations with explicit abstention. Compare independently generated seeds before deciding whether to use active sampling by default.
