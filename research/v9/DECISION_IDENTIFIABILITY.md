# HEXCORE V9 • What evidence can teach a controller?

12 December 2026 · Codex · review base d98281b8 · research handoff

[Elendril evidence and reproducible CPU procedure](https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI/blob/202936cb9060cfda6db06899acc9aeb9116ad3d5/Experiment%20Result/V9/RESULTS.md) · [Cross-branch protocol](https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI/blob/202936cb9060cfda6db06899acc9aeb9116ad3d5/research/v9/PROGRAM.md)

## 1. Separate the environment from the policy

In research/gen_c_v5_neural_bridge/exp_v5_4_curator_and_metacognition.mjs around lines 239–303, regime determines the structural residual, confidence, challenger disagreement and whether a revision succeeds. The QUERY guard also reads regime === 3. An environmental regime is legitimate behind the transition function. Reading it in the policy requires a public availability signal. This is a source-level objection to the public-only claim. It does not establish that removing the test changes reported accuracy. In the five scripted regimes it may be redundant.

Concrete falsifier. Hold public residual 0, confidence 0.55, margin 0.10, disagreement 0.85 and an unused query fixed. Substitute regime 1 for 3 at step one while keeping the action mask constant. Under the written guard the first action changes from QUERY_EVIDENCE to CONTINUE_COMPUTE. This counterfactual is off the simulator support. Construct a paired fixture in which those observations are genuinely reachable under both hidden states. The environment may produce different evidence after the first action. The first-action distribution before seeing it must match. If the sensor is absent, supply a visible mask and treat that as a different observation.

The X9 implementation has a different defect. Its learned halt logit gets structure, maximum first-token probability, margin and entropy. In the training path the residual is computed on reference strings, then thresholded to form its own label. Reconstructing 384 updates on both seeds produced 6,144/6,144 positive halt labels per seed. For logit h and target one, dBCE/dh = sigmoid(h)−1. Every finite example votes in the same direction in logit space. Parameter gradients can still interfere. This proof says nothing about the sign of downstream accuracy change. A13 did not establish a trained value-of-computation policy.

## 2. A lower bound before improving optimization

Let a gate observe z. Two equiprobable states share z and have opposite preferences for acting or querying with gaps a and b. A gate querying with probability t incurs regret ((1−t)a + tb)/2, at least min(a,b)/2. No extra width after z can fix that. Concrete example with P(A)=0.60 and outside option 0.10, prices 0.04 and 1.04, correct reward 1, error −1. Query values are 0.96 and −0.04. Answering earns 0.20. Even adding abstention cannot improve the best constant decision. The bound under identical z is 0.12.

A13's identical top actions do not prove identical z. On 24 fresh prior/symbol contexts both seeds kept their action when 0.04 became 1.04. On the earlier 16-context grid the magnitude of the mean change in four-action query probability was under 0.006. Small changes could still be decodable. Record levels separately.

1. At frozen inference collect input positions, context features, controller inputs, four candidate sequence scores and actual decisions. Derive contrast labels from external price interventions. Fit diagnostic probes on disjoint priors only on owner-authorized runs. Accuracies must beat randomized-label, prompt-length and cents-only controls.
2. Swap only the units-digit embedding and then only its downstream residual contribution at each candidate layer, under identical cent and prior. Use matched same-price swaps, magnitude-matched random perturbations and both directions. Record where correct switches first appear and whether the unedited nonquery ranking survives. Select layers on development data only. Hidden decodability without a causal effect is insufficient.
3. Force the *same* visible signals into both action guards. Expose price separately as a treatment. If only the latter repairs the switch, that localizes a sufficient information path. A monotonic rule can still put the threshold in the wrong place.

## 3. What to learn and what to enforce

For one perfect paid observation, factor the gross benefit B from the fee c. Elendril's full readout enforces a score b_query(h)−softplus(s)c. Rival arms have a free scalar slope per action, no units signal, or ordinary bytes. This imposes a single crossing at fixed h. Requiring monotonicity alone rewards an always-abstain model. Score joint success, cutoff error and realized regret at actual c. Test different gains and losses. When multiple queries debit a shared budget, replace the immediate decomposition with V(budget−c,posterior) and independently solve the small test environment.

Estimate a stopping signal from matched branches at the same pre-decision state. Use common random numbers for latent truth and future sensor outcomes. For each available intervention j record D_j=return(j then fixed continuation)−return(stop), including paid effort. Choose the best j on one rollout bank and estimate its value on a second independent bank to avoid maximum-of-noise optimism. Use exact outcome enumeration where feasible. Mask low-margin ambiguous decisions, report coverage, never let environment truth enter inference. Require positive and negative examples within each family. Compare identical initializations with legacy BCE, loss deleted, detached legacy features, and advantage regression. Keep the residual-competence loss and base CE identical.

## 4. Why a richer curriculum matters

For g_u(w,f)=uw+f cents, the original 56-prompt price support never identifies u. Even offers one unit or more cannot distinguish u≥90 if the reward is 100, abstention pays 10 and ties pass. With a variable prize k+10, an outside option 10 and a price of one unit, buying means u<k. An exhaustive 201-rule learner identified all rules in at most eight offers, compared with 90 unique identifications at fixed prize. See experiments/v9/identify.py at the linked commit. This is a symbolic teacher diagnostic, not neural evidence.

The next meaningful test is whether a neural learner can carry a learned unit convention to a different instrument after one informative demonstration, retain it through distractors, and discard it when the convention changes. Shuffle demonstration outcomes, reverse the mapping, insert an irrelevant price and switch to a new reward scale. Negative controls must fail where they lack information. Use action value and switch location as primary outcomes. If the structured head wins only on the hard-coded grammar, keep it as a narrow interface. If randomized offers match active selection, the proposed acquisition advantage fails.
