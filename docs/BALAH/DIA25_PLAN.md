# DIA-25 | Selective forgetting at transfer

DIA-24 suggested that estimating how often tasks switch from a long,
uniform practice run makes later updates too slow. Separate the current
belief from confidence in how frequently conditions switch.

Use the same frozen model and unknown-noise task interface with new
seeds 810000+i for practice, 820000+1000*j+i for tests (+100000 smoke).
Repeat stable, reversal and gradual panels. Replace fixed four-task
alternation with fresh random dwell lengths from two through nine tasks.
Include an additional periodic panel with a hidden period from two to
nine tasks per lifetime. Keep eight queries and 32 tasks per panel.

Compare full carry, a complete reset, a fixed 10% transition probability,
memoryless marginalization, and two partial resets. The first keeps
the final practice belief about persistence but resets switching odds.
The second resets both and averages the existing Markov filter with a
family of periodic schedules. Assign half mass to each family, equal
weights within each and either initial state. Reweight by the likelihood
of incoming paid labels. The periodic family is a supplied hypothesis.

Require positive paired lifetime bootstrap 95% lower bounds for each new
method against full carry and complete reset pooled, with no panel loss
greater than two points against either. Additionally report periodic vs
random dwell, first four and final four tasks, and separate one-purchase
results. No target feedback in transfer. Do not infer that periodic
success proves autonomous structure discovery.
