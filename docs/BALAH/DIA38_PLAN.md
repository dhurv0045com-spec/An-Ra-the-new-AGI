# DIA-38 | Recovering after an unreliable answer

Freeze before outcomes. Can a learner spend its last four questions
checking contradictory evidence and recover the exact rule? Compare
identical observation, search and proposal budgets.

## Cases

Use DIA-36 mixed rules and reject functions previously used in DIA-35,
36, 37 or this campaign. Four smoke and 24 full cases per size (four,
five and six relevant inputs). Study seeds 910000 plus panel index
times 1000 plus world index. Smoke adds 10000 and repeat adds 20000.
Use the DIA-35 input shuffle. Start with 24 labels, buy the first eight
pool inputs and then four distinct inputs from the remaining 128.
Reserve the final 96 inputs. All arms see the same prefix per case.

- Clean has no wrong answers.
- Late flips one of the final four answers, using a seeded shuffled
  permutation of turns per block of four worlds to balance timing.
- Mixed also flips one randomly chosen observation among the first 32.

Use the same corrupted turn across policies, even when the input differs.
The learner cannot see condition, error locations, seed, unrevealed
answers, target size, gold table or reserved examples.

## Policies

All policies run the same 5,420-proposal Repair search at 32, 33, 34,
35 and 36 labels. Reuse only identical public fits within a world.
Record logical budgets, actual cache misses and CPU time separately.

- Fixed takes the next four inputs in pool order.
- Last takes three fixed inputs then chooses the fourth by DIA-37
  weighted disagreement.
- Active uses DIA-37 disagreement on each turn, returning the final
  ordinary Repair winner.
- Review uses the identical Active transcript with the correction
  rule below, isolating the final selection change.
- Guard applies the same correction rule and changes the queries.
  Preserve all distinct minimum-error predictions from the 32-label
  search. Keep those wrong on at most one subsequent reply. Weight
  a survivor with no later error by one plus the remaining questions
  including the current one, and a survivor with one error by one.
  Maximize minority vote weight, breaking ties by pool order. Fall back
  to Active's current disagreement rule if no split is possible.

Correction rule. At each checkpoint when exactly one prefix candidate
survives, use it. Otherwise retain the ordinary current Repair winner.
Only flag a specific reply when a unique survivor contradicts exactly
one later answer. Never rewrite the supplied observations. The rule
assumes at most one late error but does not know whether one occurred.

## Outcomes

Primary is Guard versus Active on Late exact recovery over all 256
inputs. Secondary comparisons are Active versus Fixed, Active versus
Last, Review versus Active and Guard versus Review. Require positive
paired bootstrap 95% lower bound (10000 paired world draws, seed 38)
and no loss over two percentage points of reserved accuracy in any
size or condition including Mixed, in each cohort. Report wins, losses,
coverage of the true prefix function, flag localization, false flags,
rule changes after the flip and recovery from an incorrect post-flip
prediction by the end. Separate terminal flips with no later evidence.
Report exact curves, clean versus perturbed gaps and first checkpoint
above or at 80%. Verify scalar evaluation, leakage, saved transcript
resume, matched proposals and deterministic replay. These are symbolic
screens without neural updates or sealed confirmation.
