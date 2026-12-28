# DIA-36 | Search without the true number of relevant inputs

Freeze before execution. Ask whether partial explanations can be retained
without knowing which or how many inputs matter. Use fresh functions,
excluding every DIA-35 target. The learner sees eight-bit public examples
only. It receives neither target size nor structure. This is symbolic
induction within a supplied grammar.

## Cases

Use four, five or six different leaves, all three operators AND, OR and
XOR and a random legal operator order. Alternate chains and a left chain
joined to a final pair. Reject duplicate truth tables across smoke, study
and repeat in that order. Use 710000 + 1000 times panel index + world
index, adding 10000 for smoke and 20000 for repeat. Run four smoke or
32 full worlds per size in each cohort. Use the DIA-35 input shuffle.
Start with 24 clean labels and buy 12 from the 136-input pool with
DIA-34 frozen. Reserve 96 inputs. Repeat the interview after flipping
the first two initial answers before selecting any question. Purchased
answers remain clean. Pair the copies by world and keep scores separate.

## Controls and budget

Use a common forward grammar up to six leaves, extending each partial
by one leaf or a pair, without reverse proposals. Keep 16 distinct
predictions per layer. Score final rules by twice the public mistakes
plus gate count, then gate count and expression. All selectors compute
the same three contradiction scores for each candidate. For hypothesized
size s, minimize contradictory public pairs over sets of max(0,s-k)
unused bits for a partial with k inputs, as in DIA-35.

- Five ranks by the five-input score. This adapts the DIA-35 heuristic
  to the larger grammar and narrower beam.
- Six uses the six-input score, testing a fixed larger assumption.
- Flex minimizes twice the contradiction count plus hypothesized size
  over 4, 5 and 6, excluding sizes below k. Break all ties by final score.
- Last uses Flex after 11 purchases to split all exactly consistent
  proposals, breaking ties by pool order. Fall back to the frozen
  question if no informative split exists. Refit Flex after purchase
  12. Charge the prefix search separately.

Compare the first three arms on the same answers. Require equal proposal
counts and a common allowance of 0.25 CPU seconds per refit averaged
over clean and noisy cases within a cohort. Include ranking and candidate
generation. Exclude common acquisition and judging. Record actual CPU
usage separately and require both runs within budget for promotion.
Last gets two refits per case and the same allowance per refit.
Always buy exactly 12 labels. No timed truncation or padding.

## Decision

Primary test is Flex versus Five on exact clean function recovery on
all 256 inputs. Require the paired 95% bootstrap lower bound above zero
(10000 world resamples, seed 36), and no size losing over two percentage
points of reserved accuracy on either clean or noisy copies, in both
cohorts. Apply the same rule separately to Flex versus Six and Last
versus Flex. Report exact input count, identity of relevant bits,
target availability, exact rule, reserved accuracy, noise gaps, gains
and regressions. Check scalar execution, transcript resume, no future
answers, exact replay excluding time. No sealed or neural claims.
