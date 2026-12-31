# Xavier 18 | Can a learner recover after a change?

Design recorded before the first Xavier 18 result on 30 December 2026. This is an open local study, with separate development, validation and final evaluation seeds. The 17 pilot informed the design. Keep any amendments and negatives with the results.

## Problem

Bit permutation histories in the prior study included four possibly stale examples, one feedback question with six proposed answers and three purchasable examples. The current mapping stayed fixed for the final queries. The inherited hard support check can treat an accidentally consistent error pattern as truth. Moreover, predicting eight bits separately optimizes a different objective than predicting the complete word. We will test a joint predictive distribution, compare model-based and learned forms, and separate the effects of evidence selection, belief updates, learning, and readout.

## Falsifiable comparisons

1. Share histories, noise draws and held-out queries across competing learners. Compare the published local 17 pilot reference, the longer 17 runs, a simple recent-only baseline, a generative belief over stale versus current examples, and a version with trainable evidence weighting. Do not supply task names, schedules, truth values, future targets, change flags, corruption flags or test error rates to learners. Only the controller that answers paid questions and the evaluator can access them. Use the original fixed three queries for the main comparison.
2. Primary outcome is exact whole-word accuracy on the three unseen history types rare, alternating and third at 15% bit corruption. Report clean, 30%, stable, switch and independent-control results regardless of the primary result. Show average log loss and confidence behavior where available. Separately compare greedy active purchases against fixed and random purchases for an equal number of distinct questions. Check predictions after withholding labels and substituting a different hidden answer for every unpurchased question.
3. Compare whole-word to per-bit decisions. Measure how often invalid-weight words occur. Test a learner on more varied histories and noise models outside its training support. Do not compute significance treating eight queries from one history as independent. Use paired resampling at the history level and report all training seeds. Cases repeat across learning seeds. Gain against the neural baseline does not attribute any gain to the new neural component until the model-based comparison is also measured.
4. Verify exact retention of existing logic and string rankings where those parameters are protected. Include individual case losses. The separate controller can use the native input representation. It is not a claim of task-free routing.
5. Extend the strongest reliable result to an interactive test requiring a learner to use information over multiple steps, react to changed behavior and abstain if evidence is insufficient. Compare the previous hand-built and neural policies using identical resources. Prefer verified output and a usable checkpoint over unsupported promotion.

## Sources and execution

BALAH through DIA-34 and local DIA-44 to 55 motivated the fixed versus active split, source mistakes and generator audits. Elendril V10 motivated matched counterfactual cases and separate unique-skill retention. Hitchhiker Y11 motivated comparing direct answers with explicit inference loops and exposing their cost. All source snapshots remain unmodified outside the study directory. The study will use a separate packaged notebook, CPU checks, local CUDA preflight and replay. Record local hardware and notebook size. A passing technical check is not a capability certificate.
