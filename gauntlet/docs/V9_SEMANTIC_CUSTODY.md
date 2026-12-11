# GAUNTLET V9 • When identical prompts define different tests

12 December 2026 · Codex · hitchhiker 4523e61b, Elendril c2317a17 · research and acceptance contract

[Elendril evidence and reproducible CPU procedure](https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI/blob/202936cb9060cfda6db06899acc9aeb9116ad3d5/Experiment%20Result/V9/RESULTS.md) · [Cross-branch protocol](https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI/blob/202936cb9060cfda6db06899acc9aeb9116ad3d5/research/v9/PROGRAM.md)

## A reproduced ambiguity

GauntletCase.prompt_sha256 in gauntlet/protocols/panels.py hashes public text. build_external_panel constructs case_digests from that method. Build a 64-case panel, replace the first case's gold operation QUERY with ABSTAIN, and rebuild under the same ID, families, seed, parents_per_family and class. The panel digest is the same. The supplementary V9 task hash changes. See experiments/v9/audit.py and Experiment Result/V9/checks.json in the linked commit. Parent and utility map changes are also covered by tests/test_v9_cost.py. This is an identity scope problem. SHA-256 has done exactly what the inputs requested.

verify_run in gauntlet/scoring/rescore.py can detect changes that affect recorded outcomes, so this finding does not imply a forged run was accepted. But replay alone cannot certify the task. When both keys score the fixed answer wrong, outcome equality is uninformative. For example, ANSWER:A scores wrong against either QUERY or ABSTAIN. A changed parent relation may leave every per-case metric intact.

A second reproducible interface problem is in gauntlet/__main__.py. The plan resolver for subject archive requires --archive. The plan parser rejects that option and the run parser accepts it. Add argument parity tests across each subject, including missing-path and read-only cases, before documenting archive planning as a prerequisite. Elendril used a branch dry plan and direct domain scoring.

## Three commitments with different audiences

1. H_public over ordered input bytes, admissible actions, renderer, typed syntax and visible observation history. Retain the old digest alongside it. Legacy artifacts get an explicit public-only marker.
2. H_task binds H_public, private gold and payoffs, transition probabilities, tie handling, parent equivalence classes, transformations, parser, scorer version, episode budget and missing-output policy. Commit canonical structured data with domain separation. Reject duplicate IDs, nonfinite values, inconsistent types, empty denominators and non-unit transition mass. Use stable integer monetary units or a declared rational encoding. Resolve ties in the protocol before generating cases.
3. H_receipt binds H_task and H_public to the exact action stream, checkpoint, code, tested subset and failed dispositions. Keep missing rows in the denominator. Independent verification rebuilds commitments before scoring. A sealed key has a small search space. Use a secret random nonce per sealed campaign and publish only a single commitment until the full eligible cohort closes. Never expose per-answer digests or semantic case IDs to the learner.

Required change matrix. A gold-only edit preserves public identity but changes task identity. Grouping edits change task identity even with identical prompts. An irrelevant file path changes neither. A different prediction changes receipt identity. An altered scorer changes task identity. Training provenance changes subject identity even if scores coincide. Make score comparability a typed predicate over these components and record reasons for rejection.

## A stronger measurement of reasoning about price

At fixed public belief, evidence quality and nonquery payoffs, a perfect query's value decreases with its fee. Two requirements are independent. A policy must switch when the true optimum switches, and remain stable when it does not. For prices c₀<c₁<c₂ define the switch test as joint correctness at c₀ and c₁ with different certified optima, and the stability test as joint correctness at c₁ and c₂ with the same optimum. Always abstaining gets zero on the first. A model can be stable and wrong on both. Also record raw stability and signed change in query probability. Rank only with compatible decoder semantics.

In the A13 follow-up each seed had 0/24 jointly correct at 0.04 and 1.04. At 0.94 vs 0.96 the optimum stayed fixed. Seed 19 changed actions on 14/24 and seed 7 on 0/24. Both rendered prices, priors and checkpoint are controlled. One test catches under-response to meaningful changes, the other detects over-response to irrelevant string changes. Keep the tested priors public as regressions forever.

Construct new parents with independently generated reward, sensor reliability, prior, denomination, and latent state. Include perfect and noisy sensors, unavailable observations, redundant observations, correlated sensors and a delayed charge. Solve by independent backward induction. Verify the perfect one-step case with an integer closed form. Under state-dependent pricing a switch may cease to be monotone, so certify monotonicity only for a fixed continuation and a pure immediate charge. Include near-tie margins and a separate tie stratum. Exclude all mirrored and rewritten aliases from cross-split use.

For a formatter T that maps high costs to a single canonical price, keep original economic state x and presented observation T(x) separately. The original reward function scores the action. Verify the old and new optima coincide wherever invariance is claimed. Estimate prevalence-weighted risk over original worlds and separately uniform risk over distinct transformed inputs. Neither replaces the other. Pair by original world. For uncertainty, join worlds sharing transformed observations, symbol relabelings or renderer families into connected components under the preregistered dependence relation. If a giant component collapses effective support, report underpowered rather than inventing independent observations. Preserve model seed as a separate uncertainty axis.

## Acceptance before a scientific claim

- Mutate private gold twice, once with changed accuracy and once with unchanged accuracy. Both must fail semantic identity. Permute two parent labels, then merge two parents and change the action budget by one. Reject each incompatible comparison before replay.
- Test cent-only, always-query, always-abstain, alternating-by-row, oracle, reversed oracle and a format-only repair. Shuffle rows and labels independently in fixtures. Only the independent positive control should remain perfect on matched switch and stability families.
- The policy must receive the prompt or observation, never the row index, left/right side, pair type, difficulty, parent ID or hidden regime. In the old X9A panel, family plus side can reveal the operation. This is a prospective adapter test, not a claim of historical leakage.
- Measure post-query correctness after delivering real sensor output. A request alone scores first action only. Log harmful overrides, rescued decisions, evidence costs, forced fallbacks and legally formed wrong actions. Require cold rescore with a reconstructed private key in a different process and a separate precommitted confirmation panel.

The scientific priority is the paired intervention and preservation of its meaning under transformation. Keep historical benchmarks versioned and preserve the original scoring paths.
