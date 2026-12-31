# DIA-37 | Exploratory use of the final four questions

Registered after the first fixed study and before reviewing the repeat.
Repair proposed 65 correct functions on initial noise in the study but
selected only 36. Check whether other questions can resolve this gap.

Reuse DIA-37 worlds and conditions, first 24 labels and first eight
purchases unchanged. All corruption is already present by purchase
eight. The last four answers are clean by design. Do not give the
learner flip locations, condition or knowledge of future reliability.

At 32 observations generate the Repair beam, and repeat after each
new answer up to 36. At each stage rank unique predictions by the
existing unweighted final score, then gate count and expression.
Keep at most 64 unique predictions. Weight each by 2 to the negative
score. Select the remaining pool input whose weighted yes vote is
closest to one half. Break ties in supplied order. No repeated or
reserved question. Use the final ordinary Repair winner.

Compare against the original frozen 12 purchases and Repair refit
on identical worlds. Reuse its verified final answer. Active costs
five searches versus one. As a secondary comparison at the same five
searches, rescore the union of all five candidate lists on all 36
observations. Never use hidden truth to form this union.

Use initial noise exact recovery as primary, plus clean and purchase
noise controls. For each contrast (active versus frozen, union versus
active), require a positive paired 95% lower bound on initial noise
exact recovery (10000 world draws, seed 37) and no reserved losses
greater than two points by size and condition in either cohort.
Report gains, losses, target coverage and costs. Check changed future
answers, scalar scores, proposals and exact replay. These outcomes
remain exploratory, with no independent confirmation claim.
