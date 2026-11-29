# Experiment Result

**2026-11-22.** [Avendi Y3 full 88/88 GPU results & audit](Avendi-V8-Y3/y3-full-88of88/RESULTS.md). Single-session Kaggle 2×T4 run completed all 88 jobs in `4,132.65 s` with verified `CONFIRM_LOCK.json` (`79/88` jobs and `36/50` studies independently verified; `P4-categorical` passes `1.00` on depths `1..2`, `P5` `info` forks reach `~0.79` macro-optimal, while `P2`/`P3`/`P7-s20` miss the `0.80` qualification gate).

**Resumed Y3 GPU run.** [88-job ledger and Gemini repair brief](Avendi-V8-Y3/y3-resumed-88of88/RESULTS_AND_GEMINI_HANDOFF.md). The second export records all 31 previously pending jobs. Scientific verification is still open.

**2026-11-21.** [Avendi Y3 partial GPU audit](Avendi-V8-Y3/y3-partial-57of88/RESULTS.md) covers 57 of 88 jobs. The margin objective improved four-cell development accuracy at all three seeds, but missed the registered improvement and row-order qualification gates.

Permanent research-results archive for **AN-RA / Elendril** on the `Elendril` branch.

This is a **results folder only**. It is not an instruction to Codex and does not define or commission any new experiments.

## Saved results

- **[Avendi V8-Y6 (Y5.5 closure & unified cognitive architecture) owner audit](Avendi-V8-Y6/owner-run/RESULTS.md)**. Confirmed full `60/60 dev` + `57/57 confirm` `2×T4` production run (`3,727.79 s` GPU-time, ~46 min wall-clock; `117/117` evidence-only rescores verified). `Y55-F` passed continual retention (`+100 pp`) with a total plasticity cliff; `Y6-R` solved `16/16` familiar multi-grammar families (`0/16` unseen `G4`/`G5`); `Y6-X` categorical halting beat dense out-of-distribution (`+5.21 pp` depths `4..6`, `3/3` seeds) despite over-abstention; and `Y6-U` was bottlenecked by unseen `G4`/`G5` front-end parsing.

- **[Avendi V8-Y4 frozen checkpoint replay](Avendi-V8-Y4/y4-owner-20261125/checkpoint-replay/REPORT.md)**. Connecting the byte span parser to the typed executor recovered native graph traversal. Paired renderings located the transfer failure in row parsing.

- **[Avendi V8-Y4 owner GPU audit](Avendi-V8-Y4/y4-owner-20261125/RESULTS.md)**. Typed graph traversal generalized to three and four hops. The byte grounding and executive controls exposed failures that change the interpretation of those studies.

- **[Avendi V8-Y2 frozen checkpoint results](Avendi-V8-Y2/avendi-frozen-63c10bbd2f/RESULTS.md)**. All six Y1 S3 checkpoints were restored in the owner run. Every checkpoint solved 0/256 complete one-hop and 0/256 complete three-hop families. F00 seed 7 chose the last rendered value on 1,020/1,024 one-hop cases. The next diagnostic permutes row order on the same facts before P3 acquisition.

- **[Avendi V8-Y2 — CPU P0 instrument qualification and frozen intake](Avendi-V8-Y2/avendi-frozen-0acbe87814/RESULTS.md)**. Full 256-family/panel P0 instrument qualified on CPU (`256/256` oracle, `0/256` shortcuts, destructive goal/bridge erasure and custody checks `PASS`); this earlier intake lacked the Y1 weights. The November 19 owner run above restored all six checkpoints.

- **[V8-Y1 — audited results and next diagnostic](V8-Y1/y1-all-9c80885013/RESULTS.md)**. All S3 candidates failed; S20 did not rescue the recipes. Independent replay covers 464,880 episodes; timestamp and post-query shortcuts limit interpretation.

- **[Hitchhiker — Stage 1 S3 screening](Hitchhiker/hh-stage1-4bfe3a806e3b/RESULTS.md)**. Fifteen verified jobs; no intervention passed, and a four-hop positional shortcut was identified.

- **[V7.17 — S20 optimization and seed investigation](V7.17/f443d3f4141b4163bbc130d46ebd7395/RESULTS.md)**. Eight verified runs; lower LR improves all three matched seeds, while novel chain tasks and alias robustness remain failures.

- **[V6 — Results of all 19 registered panels](V6/RESULTS.md)**: 15 primary evaluations, four exploratory probes, 14 training-arm results, measured failure patterns, limitations, and provenance.

- **[V7.15 — Six-job S8 scale results](V7.15/3981e34a2ffe4b4b9528b4b4d588883b/RESULTS.md)**. Per-seed comparisons with S3, replay verification, failures and the next diagnostic phase.

- **[V7.16 — S20 scale results](V7.16/51f3aeb7cb604c6d8c80f6ae4cd9f3ff/RESULTS.md)**. Six completed jobs, three-size comparison, verified replay, failures and next diagnostic steps.

## Filing rules for future research

Create a new subfolder per campaign or run (for example `V7/` or `YYYY-MM-DD-run-name/`). Save actual observations and evidence before conclusions. State whether each panel was **passed, failed, not qualified, skipped, interrupted, or exploratory**. For every failure distinguish (a) observed metric, (b) tested falsifier, (c) plausible explanation, (d) unresolved alternatives, and (e) raw artifact/source locations. Include dataset, notebook and source hashes when available. Never call an unexecuted panel a failed experiment or claim a causal root cause without a discriminating test.

**Raw-data retention:** The V6 report summarizes the uploaded 11-file analysis archive; its entire 70 MB raw arm-results report and multi-GB checkpoints remain outside this GitHub folder. Preserve the original Kaggle export for full reproduction.
