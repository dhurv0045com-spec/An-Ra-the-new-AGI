# DIA-33B | Reason backward from outcomes

DIA-33 recovered 17/64 four-feature chains in both cohorts and lost to
blind proposals on five-way XOR. Good partial formulas may initially
agree with few labels. Try outer operations first. Keep each context's
outputs when the missing subexpression is zero and when it is one.
Prefer fewer unavoidable mismatches, charging one eighth of an error per
unresolved observation. Merge equivalent contexts and keep up to 30.
Score complete formulas as in DIA-33. Choose between this method and
the original guided result using observation score alone.

Allow 4412 forward candidates plus at most 2136 reverse expansions and
leaf completions. Compare with width-24 guided and blind baselines
(6572 proposals each) and original guidance. Count attempted expansions,
including equivalent contexts. Costs per proposal differ.

Use the DIA-33 panels, observation and scoring rules at seed offsets
40000 (study), 50000 (smoke) and 60000 (repeat) from its original base.
Primary outcome is exact clean truth table recovery on the chain and
noisy chain panels pooled. Require a positive paired 95% lower bound
against each baseline and at most five percentage points observed loss
on balanced expressions vs original guidance, twice. Keep parity as a
stress test. Treat as exploratory and keep original negative evidence.
