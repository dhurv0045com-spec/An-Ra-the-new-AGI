# Milestone 3C | DIA-24, learning under changing reliability

Freeze Unified B seed 307. Keep the previous four old pairs, six binary
checks, three paid demonstrations and eight clean queries per task.
64 lifetimes, 100 permutation practice tasks and four fresh sequences of
32 fan-out tasks per lifetime. Practice alternates persistent and replaced
wiring across lifetimes. Use seed 610000+i for practice, 620000+1000*j+i
for sequence j and +100000 for smoke. Use independent streams for flips.
Draw noise independently of wiring, even on replaced wiring. Vary the
unobserved bit error rate between 2% and 30%. Sequence types are stable,
immediate reversal, gradual change in persistence probability, and switches
every four tasks. The test learner gets only purchased feedback. Reset
each sequence to the same practice state. Never feed query answers back.

Compare the previous supplied-rate override and neutral control, a uniform
mixture over unknown error rates with no history, a fixed 10% transition
probability, and an online mixture over transition probabilities 1%, 10%
and 50%. Each unknown-rate model marginalizes over input parents and a
task-wide noise grid (0 to 30% by 5%) and predicts with posterior bit
probabilities. Compare a hard choice with averaging explanations. The
adaptive mixture also runs without practice for attribution. Use a single
rate for all outputs within a hypothesis, fit no simulator parameters.

Require positive paired lifetime bootstrap 95% lower bounds in pooled
exact-word accuracy vs the old override and the memoryless grid, and no
panel loss above two percentage points vs either. Only claim learned
switch frequency or practice contributes if the respective contrasts
against fixed 10% and no practice also clear zero. Inspect first four
vs final four tasks, bit calibration, one vs three demonstrations, and
noise estimation. Exploratory replication only.
