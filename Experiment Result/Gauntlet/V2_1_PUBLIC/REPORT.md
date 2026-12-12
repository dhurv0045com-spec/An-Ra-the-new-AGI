# Gauntlet 2.1 public instrument audit

**2026-12-12 · Codex · Development only**

**Takeaway.** A system that ignored every correction still answered three quarters of the individual prompts correctly. On the same data, only half of the underlying problems survived all four presentations. Checking only the cases where the correction should change the answer exposed a complete failure. This is a deliberately introduced fault in a public reference solver. No measurement here concerns a trained AN-RA checkpoint.

## Results

Reproduce with `python -m gauntlet selfcheck --out ../gauntlet-controls.json` from this revision. Compare the generated summary to [CONTROL_RESULTS.json](CONTROL_RESULTS.json). The command uses standard T2 on CPU with I01–I05, C12 and C14. It checks the saved artifacts again after each run. Eleven bundles replayed successfully. Raw predictions live in temporary directories for the duration of the check.

| Control | Anchor views / 176 | Anchor problems / 44 | Transfer views / 256 | Transfer problems / 64 |
|---|---:|---:|---:|---:|
| Public reference solver | 176 | 44 | 256 | 64 |
| Family shortcut | 0 | 0 | 0 | 0 |
| Last-row copy | 2 | 0 | 0 | 0 |
| Seeded random bytes | 0 | 0 | 0 | 0 |
| Always abstain fixture | 0 | 0 | 0 | 0 |
| Inject stale evidence | — | — | 192 | 32 |

The reference solver also answered all four C14 memory probes correctly. A zero in this table means zero exact typed matches, including the required payload. It does not imply every high-level action was wrong.

### Deliberate failure

For each edited prompt, the harness substituted the original prompt rendered in the same format. It used hidden pairing information only to inject the fault. The solver saw just the substituted text. Predictions were scored against the actual edited task. The expected outcome was 128/128 correct base views, 64/64 correct irrelevant edits and 0/64 correct relevant edits. The observed counts matched. Each of the four families contained 16 relevant renderer pairs with an unchanged wrong response and 16 irrelevant pairs that stayed correct. These pairs share parents.

A real model might show the same symptom through poor evidence binding, a missing observation, or a decoder preference. **CAUSE UNRESOLVED** for any learned model until matched interventions, raw trajectories and replications distinguish these alternatives.

## What changed

The starting revision was `767eb7a923750148caefe7c2061ca0084aae7229`. Public exercises reproduced acceptance of deleted predictions and a changed rating, qualification without measurements, a crashing deletion oracle, and an ungrounded few-shot target. The standard anchor contained 176 distinct prompts. The legacy deep panel had 332 distinct prompts across 352 views. The original generator remains available. Duplicate prompts now suppress the macro and block paired inference.

- The verifier checks a seven-file digest inventory, recomputes the full task commitment, rescoring each submitted panel prediction, and rebuilds reported scorecards, diagnostics and review. C01–C12 and C14 observed results are reconstructed using the same versioned scoring functions. C13 adaptation, timing and optimizer probes still depend on execution receipts. There is no fresh inference during verification. Save the bundle digest independently.
- C01 now derives its target from compatible modular rules. C14 uses a public event parser with no answer hint. C12 pairs by parent and renderer, measures relevant and irrelevant edits separately, and requires full coverage.
- Graph traversal uses shuffled links without a unique endpoint. Other families test key-specific deletion and rewriting, composition of a fresh symbol dictionary, and the choice of answering, abstaining or buying information under changing fees. The price solver uses rational expected utility. The generator independently constructs labels from the side of the utility threshold. Additional seeds 7, 19 and 41 check generator/solver agreement only.
- Subject, budget and task identity bind replay and resume. Interrupted runs can resume a matching test prefix. Missing scored evidence, duplicate predictions, tampered ratings, changed tasks, corrupt cache entries and unmatched cohorts are regression cases.
- Paired tests use all-views success per parent. View deltas describe marginal accuracy. Holm correction covers candidates within a comparison, with no protection across exploratory reruns. The seed bootstrap is descriptive and suppressed below three pairs. Wilson intervals remain useful at 0% and 100%, where a bootstrap can collapse.

## Scope and next decision

**GO for public development diagnostics.** The controls are deliberately limited. They cannot rule out every shortcut. The two text renderers share a vocabulary. There are only 16 independent task constructions per transfer family in standard mode. A public seed is reproducible, not confidential. Timers and resource checks operate within the process and cannot preempt a hung model call. These tests do not qualify GPU workloads, prove safety of arbitrary adapters, or verify the provenance of owner-supplied metadata.

**Next experiment.** Freeze a matched baseline and candidate at the same training exposure for each seed. Evaluate each on identical fresh private worlds, with renamed entities, altered event order, and distractors. Record parent gains and losses, wrong payloads given the right action, and the rate of stale responses after a correct base answer. Include an observation-removal control, an irrelevant edit and a forced-correct observation at the same checkpoint. A recovery only after forcing the observation implicates acquisition or delivery. Failures that persist leave representation and decoding open. Require agreement across independent seeds and a separately held confirmation set before any promotion. Keep this evaluation separate from the pinned V9.1 campaign.
