# Frozen transfer challenge

Freeze all three revision B checkpoints before generating new cases. Use
the standard library random generator with seeds 80201 through 80203,
128 histories per seed for each rare, alternating and third-rule return.
Shift the old positions of the returning rule. Use no model feedback for
construction. Each frozen model faces its own block. Include matched
Meridian, exact recent solver, always refine, single pass, recent only,
random choice and hidden rejections. Use identical query budgets. In
addition to the original threshold, decode by preserving input weight
with stable index tie breaking for every policy. Report both and CPU time.

A transfer win requires the full policy to beat every simpler control
in each seed pooled over the three new schedules by both decoders, and
match always-on within one point while saving refinements. Otherwise
hold. Use no evaluation-driven correction on these cases. This test is
independently generated but locally visible and outside sealed custody.
