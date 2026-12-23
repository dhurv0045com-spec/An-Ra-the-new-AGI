# Xavier 11 | Designing experiments and learning from observations

[Study plan](PLAN.md) · [Sequential GPU runs](local.json) · [Development results](dev.json) · [Linear control](ridge.json) · [Forecast selection](selection.json) · [Design study](design.json) · [Matched GPU runs](matched.json)

## Main finding

Xavier 11 chose interventions, measured the response and trained its seven-block experimental backbone without receiving class labels, the hidden equation, gradients from the simulator or evaluation answers. On three simulated instruments, full neural training reduced mean squared error by 28.8% relative to training only the readout on identical observations. Random interventions were competitive. A simple regression model performed substantially better on these smooth systems. Earlier predictions were protected by additional stored weights.

This is a synthetic system identification experiment. The researcher supplied the instrument, admissible controls, paired intervention format, budget and prediction objective. Xavier chooses settings within those constraints. It does not invent arbitrary scientific questions. Real measurements serve as learning targets. The inherited Xavier 10 skills previously used labels.

## Protocol

Each instrument maps up to 16 bounded settings to four readings. Three random linear projections interact through a product and a saturating nonlinearity. Only the evaluator sees clean responses. The learner can call a measurement function with settings and gets readings with additive Gaussian noise (standard deviation 0.07). No score, class or optimal action is returned.

Each independent run enables four controls, then eight, then twelve. At each stage Xavier proposes 32 directions per experiment. The active policy estimates uncertainty in a ridge fit and sensitivity to previous responses, then chooses among directions with magnitudes near a random draw. It measures the chosen setting and its negative. The next choice can depend on both readings. The random policy takes the first direction. Both use 64 pairs plus 48 separate validation readings per stage. Total cost per run is 528 observations. The readout-only and active arms share bit-identical traces. A separate synthetic fixture for Gauntlet interface checks is excluded from training.

A private copy of the pretrained Xavier 10 transformer replaces its digit head with four continuous outputs. It has 21,936,656 parameters including the readout and frozen context module. The full arm uses AdamW at 0.000035 for trainable encoder weights and 0.001 for the readout. Up to 24 steps of 64 examples replay all retained training observations. At steps 8, 16 and 24, Xavier considers an update only if the new validation error drops and earlier routed validation errors do not rise. It restores the best eligible checkpoint or leaves the weights unchanged. Validation is reused for selection. Test measurements are separate and never passed to the learning functions.

## Sequential results on RTX 4050 Laptop GPU

Mean squared error on 512 fresh settings per width per seed. Lower is better. Seeds 12121–12123. Each arm starts from the same weights.

| Policy | 4 controls | 8 controls | 12 controls | Mean |
|---|---:|---:|---:|---:|
| Active, readout only | 0.07618 | 0.06781 | 0.10665 | 0.08355 |
| Random, full backbone | 0.03036 | 0.07161 | 0.07522 | 0.05906 |
| Active, full backbone | 0.02663 | 0.07084 | 0.08088 | 0.05945 |
| Active, linear ridge | 0.00188 | 0.00724 | 0.01651 | 0.00854 |

Before training the mean neural error was 0.16843. Eight of nine active updates were accepted. Each accepted update changed parameters in all seven blocks. Seed 12123 rejected its eight-control update. Random full training accepted nine of nine. The active neural policy had 0.66% higher mean error than random. The post-hoc ridge control used only accumulated training readings available by each stage. The replay script verifies the last run's exact observations against the saved agent.

## Retention and cost

In the first development version a single unversioned predictor frequently rejected expansion. Five of nine active updates were accepted. The final version saves the earlier predictor on expansion. The earliest applicable version handles settings with later controls exactly zero. This is an explicit domain assumption. A nonzero reading on a newly enabled control routes to a newer model. The test compared earlier-domain errors after every expansion, with exact equality. The raw latest network had regressions in some domains. See unrouted versus test in the JSON. The older function is retained by routing, not guaranteed invariant inside the changing network.

After each wave the test also checked 512 previous sensor predictions, 1,536 concept predictions and the evidence logs for 24 skills. Reload reproduced those checks and the last run's evaluation and audit losses. Original Xavier 10 paths remain separate. Memory is bounded to eight observation waves with up to seven frozen experimental predictors. The three-wave file contains two frozen predictors, the current predictor and the original agent. Its size is 357,004,727 bytes. The measured peak CUDA allocation in the main trial was 1,094,621,184 bytes. Training starts a new optimizer for each wave. Checkpoints resume between waves.

## Follow-up experiments

**Predictor selection.** The linear result motivated an optional forecast method. It selects neural, ridge-linear or ridge-quadratic predictions by noisy validation error within each domain. On 6,144 new settings from the last instrument (12123), it selected quadratic in all three domains. Mean test error was 0.00538 versus 0.00823 linear and 0.06137 neural. This is a follow-up on one familiar instrument. The researcher added the quadratic candidate after seeing initial results.

**Interaction-aware design.** A second policy estimates integrated variance reduction separately for odd linear and even quadratic terms of the paired measurements. It depends on previous probe locations. The default active policy also depends on observed responses. On 12 additional instruments, the unconstrained interaction policy used greater intervention energy and lost to random with quadratic regression (0.01489 versus 0.01423). On 24 fresh instruments, matching each random setting's absolute magnitudes by permutation gave 0.01349 versus 0.01466 random, a 7.9% reduction with 18 wins. Matched active achieved 0.01389. These CPU comparisons used 128 training measurements at width 12 and 1,024 independent test settings per instrument.

**Neural replication.** Three fresh single-stage GPU runs (13201–13203) tested the matched interaction policy with the same energy as random. Readout-only error was 0.11520, random full-backbone error 0.09301 and matched full-backbone error 0.09496. Two wins in three runs still produced 2.1% worse mean error. The matched strategy remains optional. No universal design advantage, unbounded retention or sealed scientific confirmation is established.

## Use and reproduction

The local Xavier11.pt agent is the active three-stage run on instrument 12123. Its SHA-256 is 0b522183f3a11be6b7cf886dc66afb6dc5267b5106a1b3116cbc6d2c6967b38a. Load it for that instrument. For a different instrument start from Xavier 10 to avoid mixing incompatible histories.

~~~python
from research.green.xavier11 import Xavier11
from research.green.xavier11_trial import Instrument

agent = Xavier11.upgrade("../Xavier10-final/Xavier10.pt", "cuda")
instrument = Instrument(14001)
for width in (4, 8, 12):
    agent.lab.collect(instrument.observe, width)
    print(agent.lab.improve())
agent.save("../my-xavier11.pt")
# agent.lab.predict(settings) returns routed neural predictions.
# agent.lab.forecast(settings) also compares regression models and returns decisions.
~~~

Use finite [N,16] floating point settings with disabled controls exactly zero. The measurement callback must return finite [N,4] observations. Collection rollback restores internal state only. It cannot undo external interventions.

~~~powershell
py -3.14 -B -m research.green.xavier11_trial ../Xavier10-final/Xavier10.pt ../X11-repeat ../x11-local.json
py -3.14 -B -m research.green.xavier11_audit ../X11-repeat/Xavier11.pt ../x11-ridge.json
py -3.14 -B -m research.green.xavier11_select ../X11-repeat/Xavier11.pt ../x11-selection.json
py -3.14 -B -m research.green.xavier11_design ../x11-design.json
py -3.14 -B -m research.green.xavier11_trial ../Xavier10-final/Xavier10.pt ../X11-match ../x11-matched.json matched_interaction
py -3.14 -B -m unittest tests.test_xavier11
~~~

Palantiri health checks and Gauntlet controls passed. Both GPU studies passed seven applicable preflight checks and four applicable checks each before training, afterward and on the cold forecaster handoff. Four campaign checks were inapplicable. The numeric adapter tests the index of the highest response for byte inputs. Continuous error, restored agent behavior and retention are measured separately. The handoff uses repository imports. Raw weights and evidence remain outside Git.
