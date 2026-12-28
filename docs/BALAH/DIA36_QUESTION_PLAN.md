# DIA-36 | Exploratory noise-tolerant question

The noisy smoke interviews all fell back to the baseline question.
Freeze this secondary comparison after smoke and before inspecting
either full cohort. Keep main decisions unchanged.

Use the same 11 purchased answers, pool, 24 initial labels and Flex
proposal search as Last. Require consistency on all 11 purchases.
Among those proposals retain all unique tables with the fewest errors
on the initial labels. With no eligible candidate or no split, use
the original frozen question. Otherwise maximize minority vote, using
pool order on ties. Buy one answer and run exactly the usual Flex refit.
The proposal scorer is never given noise positions, rate, panel,
target size, teacher or reserved set. The assumption that purchases
are reliable is supplied. It may fail elsewhere.

Measure noise-tolerant selection versus Last with the same two refit
budgets, 12 purchased labels and final scoring rule. Report clean
and noisy exact recovery, reserved deltas, changed questions, gains
and losses. Require positive noisy paired 95% lower bound (10000 world
resamples, seed 36) in each full cohort and no panel losing over two
points on clean or noisy reserved accuracy. Check unchanged choices
when zero-error rules exist. Replay all decisions. No primary claim.
