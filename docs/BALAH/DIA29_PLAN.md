# DIA-29 | Can shorter descriptions improve predictions?

DIA-28 inferred many long periods but gained only two queries against
reset. A 28-slot template has to learn each slot. A clock needs only a
run length and polarity. Test the value and cost of supplying this bias.

Repeat the DIA-26 protocol with fresh seeds (+400000 to all streams),
including its original controls. Keep the 64-task horizon. Add a ninth
panel (j=8) with run lengths 2 to 9 and starting offset drawn uniformly
from 1 through length minus one. Do not feed lengths, offsets, breaks or
query answers to any learner. Repeat the three earlier checks unchanged.

Give reset, template and a clock bank prior weights 30, 1 and 1.
Use lengths 1 through 32 with either starting polarity. Before every
task after the first, allow each clock to invert polarity unexpectedly
with probability 0.02. Compare with an otherwise identical zero-slip
bank. This generalizes the clock family explicitly and tests a supplied
bias. It is not a test of autonomous invention.

Require positive paired lifetime bootstrap lower bounds vs reset and
template on long runs, vs reset on motif, and vs zero-slip after the
break. Limit observed losses to 0.5 percentage point vs reset on the
first four individual panels, after the break and on offset runs, and
vs template on motif. Report first and second halves of long, early
shock, periodic and offset separately. Same bootstrap and three-purchase
primary outcome as DIA-26. Keep failures visible. This is a fresh-seed
replication and extension in one synthetic environment, not a sealed test.
