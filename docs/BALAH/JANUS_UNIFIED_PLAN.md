# Phase I | JANUS 2 Unified, CPU development screen

Does one trained learner benefit from using episodic evidence, competing
mapping hypotheses, active acquisition and confidence-directed refinement
together on unfamiliar histories? Preserve Meridian Janus2 unchanged.
Use 8-bit position permutations. Four ordered demonstrations, six yes/no
guesses on one fresh input, then three paid demonstrations chosen from
eight candidates. Score eight unseen words before further feedback.
All words unique up to complements. No schedule or rule IDs enter the model.

Train with fixed random purchases on stays, fresh switches and balanced
two-rule histories. Include random prefix lengths. Evaluate new seeds on
stays, switches, rare returns, alternating returns, a third rule, and
independent rules as a negative control. The latter three structured
return conditions are absent from training. Compare a Meridian causal
backbone trained from scratch with identical examples and updates. Count
parameters, time and refinement separately. The backbone has a different
compute cost. Use paired within-weight controls for component attribution.

Freeze seeds 211, 223, 227. AdamW, 256 updates of 32 episodes each,
96 test histories per family per seed. Smoke uses seed 201 and two updates.
Compare full to random purchases, recent only, hidden rejections,
one pass and always refine. Keep the same purchase and inference ceilings.
Also compare a fixed correlation rule. Report exact words, Brier error,
confidence and fraction refined. Require a strict pooled exact win across
the three unseen structured panels in each seed against each simpler
control, no more than two points lost per structured panel pooled over
seeds, and no loss over one point against always refine while saving work.
Hold on any miss. A pass only warrants matched-cost replication with
independent sealed evaluation. No language or general cognition claim.
