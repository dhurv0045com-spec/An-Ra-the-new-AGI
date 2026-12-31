# DIA-39 | Separate the mixed error from the input order

The initial implementation at 6f486753 reused the seed of the public
input shuffle for the early corruption index. The first shuffled value
divided by eight and rounded down equals that index in all 225 worlds.
The learner did not use this relation. The mixed intervention must
still be independent of the shuffle. Detected after inspecting the
first study comparison, before inspecting repeat. Retain those raw
runs for comparison only.

Keep the plan, targets, splits, late turn and decisions fixed. Use a
separate named random stream seeded by the string
`DIA39/early/{seed}` for the mixed early position. Check against a
separate reconstruction of the stream and test that the deterministic
relation is gone. Rerun all campaigns and replays. Require identical
clean and late cases, including all branch scores, against the original.
Only report the corrected mixed outcomes. This correction neither
resets the evidence nor creates fresh independent cohorts.
