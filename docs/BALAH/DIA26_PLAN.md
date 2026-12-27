# Milestone 3 | Trust and recurrence

Reuse DIA-25 frozen Unified B 307, unknown independent noise, acquisition and
scoring. Run 64 lifetimes after 100 practice exposures (seed 1010000+i).
Use 64 tasks per panel with seed 1020000+1000*j+i for stable, reversal,
gradual, variable, periodic, broken, long, motif in order starting at j=0.
Broken reuses the periodic seed exactly and inverts the hidden regime from
task 33 onward. Long uses run lengths 10 through 14. Motif repeats a
random nonconstant binary string of length 5 through 13. Smoke adds
100000 to seeds. Never reveal panel, period, practice type or query labels
to the filters. Retain full carry as a reference and the DIA-25 reset
and schedule mixture as controls.

Use paired 95% bootstrap intervals over lifetimes (10000 draws, seed 26).
Primary score is exact eight-bit query accuracy after three purchases.
Report one purchase separately. Differences in percentage points.
Each positive contrast requires a strictly positive lower bound.

- DIA-26. Give regular schedules prior odds 1 to 31 against reset.
  Require gain over DIA-25 timing across the first four panels pooled,
  positive gain over reset on periodic, and at most 0.5 point observed
  loss vs reset on each of the first four panels.
- DIA-27. Let 3% of remaining clock probability fall back to reset
  before every task after the first. Start from DIA-25 equal odds.
  Require gain over timing on tasks 33 through 64 of broken, at most
  0.5 point loss vs reset there and vs timing on intact periodic.
  Report the first eight tasks after the break.
- DIA-28. Infer a repeating binary template of unknown length, marginalizing
  independent unknown phases with a uniform prior over lengths 1 to 64.
  Mix equally with reset before observing evidence. Require gains vs
  both reset and timing separately on motif and long. Inspect second-half
  recovery of the shortest true motif period and losses on irregular runs.
  This supplies the recurrence assumption, no specific pattern.

No retuning on these streams. Treat all results as exploratory, without
multiplicity adjustment or claims of general intelligence.
