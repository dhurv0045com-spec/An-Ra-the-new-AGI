# Phase I revision B | Exact rejection conditioning

A missed two checks. Test both fixes together on new training and test
seeds 307, 311, 313, smoke seed 301. Keep all other budgets, controls and
criteria. Compute exact edge marginals over uniform permutations satisfying
the three or fewer recent labels and the yes/no feedback. Never constrain
the old demonstrations to belong to the current rule. If contradictory,
fall back to neural scoring. Multiply learned edge weights by the relative
change in compatible counts due to the feedback. Apply support constraints
also to the positive-only control. Restrict early exit to high confidence
with near-balanced columns. Test against an additional uniform exact solver
that sees the same recent evidence. Screen decisions apply only to this
family of synthetic lessons. No promotion without cost-matched replication.
