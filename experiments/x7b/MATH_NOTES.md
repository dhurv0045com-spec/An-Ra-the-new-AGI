# X7B objective mathematics and coverage

## Frozen boundary

`experiments.x7.objectives` and its objective IDs remain byte-for-byte historical
semantics. Corrected behavior is opt-in through
`experiments.x7b.math.compute_x7b_objective_losses`; records therefore carry
distinct `*-x7b-v1` objective identities.

## Action candidate likelihood

For prompt `x` and action text `a`, define

`s(a | x) = sum[t=1..|a|] log p(a_t | x, a_<t)`.

Operation-prefix scores exclude EOS. Fully specified answer candidates include EOS. EOS says that a completed answer ends; an action choice
is an intermediate decision whose answer may continue afterward. The previous
candidate convention appended EOS, confounding “choose action” with “stop”.
Answer likelihoods continue to include EOS through the unchanged byte CE.
Candidates of one prompt are right-padded and scored together; target masks
exclude padding. Causality ensures future padding cannot affect earlier scores.

Action-choice loss conditions event masses on the disjoint legal alternatives and applies
cross-entropy over the legal action set. Utility-choice uses the environment's
explicit Q-values, with soft targets `softmax(Q / temperature)`. Both retain
ordinary answer CE and add the auxiliary loss at weight 0.2 by default. The Q
values must already include environment costs and use common units within each
choice set.

## Verified locally

- Batched candidate likelihood equals independent serial candidate scoring to
  numerical tolerance for a shared deterministic model state.
- A single candidate batch uses one model forward; its gradient is finite and
  nonzero.
- Action-only sequence encoding contains no EOS token.
- Reversing utility ordering reverses the tested context-gradient direction.
- Existing X7 objective tests still pass unchanged.

These are mathematical/engineering fixtures, not evidence that either objective
improves learning. Utility calibration, Q-value quality, and capability gains
remain empirical questions for the registered matched cohorts.
