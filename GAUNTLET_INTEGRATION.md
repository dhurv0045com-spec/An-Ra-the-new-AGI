# Gauntlet + Palantiri | Agent handoff

14 December 2026 · Integration source [4b4d8fbe](https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI/commit/4b4d8fbe26f3a207dad40012519931b6ef5c1a9f)

**Goal.** Learn which changes improve decisions on unfamiliar problems and which fail. Preserve the full scientific question. Use Palantiri for scheduling, recovery and evidence where useful. Use custom code when needed. Keep Gauntlet evaluation independent.

1. Before a run, specify the comparison, controls, seeds, held-out cases and what would disprove the claim.
2. Save predictions by case ID and keep original weights unchanged. Use `GauntletBridge.verify_decision_receipt` to replay v3 decisions. Missing cases or mismatched panels invalidate the comparison.
3. Report seen and fresh results separately. Show repeated prompts, regret, QUERY and ABSTAIN. Distinguish completed jobs from independent replications. Leave unsupported causes unresolved.
4. Afterward, record a gap, workaround and regression test in the handoff if a tool got in the way.

**Last check.** Seed 223 Value won 5/20 fresh pairs versus Numeric 0/20. Only 17 pairs were distinct. With equal weight per distinct pair, both models chose QUERY correctly 12/17 times. [Evidence and replay](https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI/blob/4b4d8fbe26f3a207dad40012519931b6ef5c1a9f/Experiment%20Result/Gauntlet/V3_1_REPLAY/RESULTS.md).

**Next.** Repeat across matched seeds with unique pairs. Check whether Value still avoids unnecessary queries at high fees. No causal promotion yet.

Run `python -m pytest -q tests/test_gauntlet_panel_integrity.py tests/test_gauntlet_findings.py` in an integrated checkout. Use Elendril for V9.1 checkpoint inference and neon/hexcore-grand-discovery for integrated HEXCORE work. The separate anra-hexcore tree has no Gauntlet package.
