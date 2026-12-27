# DIA-14 and DIA-15 | What should survive a change of rule?

Registered 2026-12-27 for local symbolic tests on BALAH. This study uses fresh
seeds outside DIA-13 and the Meridian notebook. Do not pool those campaigns.

Each block contains 64 histories starting at the seed below. Each has four old
examples, three purchases selected by the frozen DIA-12 within-group policy
and eight unseen queries. The three purchases cost 21 replies and 144 symbols.
Use the same transcript for all six policies. The learner receives no order,
block name, switch flag, seed or query answer. It makes all eight first guesses
before scoring. The judge uses the inverse permutation to calculate labels.

| Block | Start | Active mapping during purchase 1 / 2 / 3 and subsequent tests |
|---|---:|---|
| rare | 61001 | rare / rare / rare |
| repeat | 61101 | rare / rare / rare |
| recurring | 61201 | A / A / A with two examples of each mapping |
| stable | 61301 | A / A / A with only one old mapping |
| independent | 61401 | Independent permutations on every word, including tests |
| switch | 61501 | A / A / B with two examples of each mapping |
| switch_repeat | 61601 | A / A / B with two examples of each mapping |
| to_rare | 61701 | common / common / rare |
| early | 61801 | A / B / B with two examples of each mapping |

DIA-14 compares positive hits alone with all paid replies. Both arms use one
shared enumeration of compatible mappings, the same predictions on every
purchase and test query, and the same prior weights. Include the DIA-12
positive memory baseline. Replicate only if all-reply accuracy has a strictly
positive lower paired 95% bound against both rivals on each rare block and
loses at most two percentage points against baseline on stable and recurring.

DIA-15 compares the all-reply rule with a filter that mixes 20% prior mass
back in before each subsequent purchase, then conditions on the current reply.
Include two simpler strategies. Use the final purchase alone or retain the
longest consistent suffix. No tuning on these histories. Resolve ties by
DIA-12 rank for the two DIA-14 arms, and original prior rank for the three
change-aware arms. In the absence of support, use the same tie-break ranking.
Require a strictly positive paired lower bound for the filter against all
replies on both late-switch blocks, no loss greater than two points against
all replies on each rare, recurring and stable block, and at least a tie with
last-only and suffix on the combined late-switch blocks. Otherwise hold.
Report early, to-rare and independent stress tests separately.

Resample paired histories 10,000 times with replacement using seed 13013
and the DIA-13 percentile convention. Report fallbacks, matched mapping counts,
time, error cases and wrong turns as well as wins. Check prior immutability,
replay from saved histories in a fresh process, and compare implementation
against original DIA-13 rankings on engineering fixtures. A pass warrants an
independent replication. No sealed confirmation, neural or GPU claims.
