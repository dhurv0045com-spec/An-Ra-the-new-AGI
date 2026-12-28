# Milestone 3 | Learning how to learn, DIA-20 to DIA-23

Freeze Janus Unified B checkpoint 307. Use two types of lifetimes in equal
numbers. In one, an earlier wiring persists but new demonstrations have
independent 15% bit errors. In the other, wiring changes and demonstrations
are accurate. Each task draws its own wiring. Match passive inputs and
question budgets. The interface is four past pairs, a reliable six-guess
probe and three paid demonstrations chosen by frozen Janus. The simulator
alone knows wiring and regime. All readers share the same lessons.

DIA-20 infer which explanation fits a lifetime from accumulated prediction
loss after earlier tasks. DIA-21 infer an input parent for each output from
examples, with no supplied graph. Test unseen fan-out wiring where multiple
outputs may copy one input. DIA-22 compare two-step planning and greedy
action under a shared inferred transition. Choose two bit flips with a
world transition after each. Grade final bit agreement with a random goal.
DIA-23 route between Janus and learned-edge readers on the same experience.

Use 32 lifetimes per regime. Fit only on 100 independent permutation lessons
per lifetime. Each provides eight clean target words after prediction.
Select the lowest mean bit Brier loss among Janus, history-only, recent-only
and pooled evidence at one and three purchases separately. Report at birth
(equal mixture), ten and 100. Freeze before 16 fresh tasks per lifetime
on each of permutation, fan-out and reversed-regime fan-out. Use seeds
410000 through 410063 for training and separate 420000,430000,440000 blocks.
Smoke uses separate seeds. Never learn from test outcomes.

Require a positive 95% paired lifetime bootstrap lower bound against Janus
and every fixed reader on fan-out exact words after three purchases. Also
test one purchase against three with Janus. Report every regime including
reversal. A planning gain requires a positive lower bound vs greedy on
fan-out. This program is a development screen with supplied rule families.
