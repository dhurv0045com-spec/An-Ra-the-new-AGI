# DIA-20 | Janus 3, learning to interpret contradictions

Retain the DIA-19 repair policy for two distinct interventions. Replace
its reader with a trainable reliability model. Keep the original fixed
and repair readers on identical replies. Janus 3 considers unchanged
and one-leaf-shifted diagrams under 0.5% and 10% sensor error models.
Compare a neural mixture using log evidence, a residual correction to
Bayesian weighting, equal expert weights and the Bayesian calculation
alone. Optimise the likelihood of five true outcomes, without cause
labels. Aggregate probability over identical outcomes before selecting.

Use 192 training worlds per original panel starting at 301000 plus
1000 times panel index. Fit both models with seeds 41,43,47 and 256
AdamW updates of 32 worlds. Hold out 128 worlds per panel starting at
311000 plus 1000 times index. Append two challenge panels with 20% sensor
noise, with and without rewiring. Use independent random sensor streams.
Smoke seed 37, two updates, eight worlds per panel with offsets +20000.

Compare exact ten-bit outcomes and mean negative log probability. Require
each model to improve exact scores against both single-family readers
and the Bayesian mixture in each seed across original panels, without
losing over two points on any original panel on average against those
three. Report challenges separately. Treat shared test cases as one
sample. Also score change detection on the original panels and test
a second reading of the first action instead of a different action
on fresh sensor draws, at equal cost. No sealed or language claims.
