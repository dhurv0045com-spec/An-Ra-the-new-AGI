# DIA-41 | Sensitivity to the choice and number of audited replies

Fix this secondary analysis before looking at full-cohort outcomes.
Keep the original one-check realized experiment and decision unchanged.
The learner never changes Guard's questions, only its final choice.
Therefore the archived outcomes can identify expected recovery across
all feasible audit schedules under the registered noise model.

For each previous noisy interview, exactly one of the three replies
was wrong. Checking b distinct replies uniformly at random without
replacement detects the error with probability b/3. Decisions occur
before the current feedback. If k previous interviews in memory
were noisy, independent checks across interviews select Learned
with probability 1 − (1 − b/3)^k. Use only prior interviews when
counting k. This is an offline judge's calculation. The actual
learner sees just audit results. Average outcomes within world,
preserving complete streams as the units for uncertainty.

Compare Recent, Pooled and Lifetime with zero, one, two and three
checks per world. Report reliable and 25% error on the last answer.
Validate that zero checks gives Guard, three gives the recorded
three-check Recent, and that explicit enumeration agrees on small
streams. Report changes in expected exact counts, checks charged,
and one-check Recent versus Guard, Learned and Pooled with the
registered bootstrap. Treat this as a sensitivity analysis on the
same interviews. It cannot count as an independent replication.
