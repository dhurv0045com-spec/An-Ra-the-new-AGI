# AN-RA | `anra-hexcore` Branch Guide (`agent.md`)

**Vision.** Build one learner that can acquire a skill, retain it through later training and use it to learn a different skill with less experience. Test whether a change to memory, weights or architecture earns its cost. Require independent evidence before promoting it.

**First decision.** What would you do differently if the result went the other way? State the question, strongest rival explanation and smallest test that separates them. Check the last result before spending compute.

## Separate Root Manuals (Do Not Confuse With This Branch Guide)

| File | Role |
|---|---|
| [`PALANTIRI_AGENT.md`](PALANTIRI_AGENT.md) | **Palantiri Level-8** execution, custody, orchestration & TPU v5e-8 constitution (mirrored in `anra_v5/planthir/` and `research/planthir/`) |
| [`GAUNTLET_AGENT.md`](GAUNTLET_AGENT.md) | **GAUNTLET** independent scientific judge entrypoint (links untouched [`gauntlet/AGENT.md`](gauntlet/AGENT.md), [`gauntlet/GAUNTLET.md`](gauntlet/GAUNTLET.md), and v4.0 spec) |
| [`orchestrator_agent.md`](orchestrator_agent.md) | Experiment design & planning playbook |
| [`execution_agent.md`](execution_agent.md) | Experiment build, execution, verification & archive runbook |
| [`HEXCORE.md`](HEXCORE.md) | HEXCORE program index |
| [`AGENTS.md`](AGENTS.md) | Repository-wide commit, `progress.md`, and safety rules |

| Branch | Where to start |
|---|---|
| `Elendril` | Learner and V9.1 checkpoints. Test whether a mechanism survives unfamiliar worlds. |
| `hitchhiker` | Avendi experiments. Read the latest owner results in README before scheduling more jobs. |
| `palantiri` | Reusable execution, recovery and evidence. Reduce repeated work without cutting the study. |
| `gauntlet` | Sole canonical independent evaluation branch (`gauntlet/v4/` + `gauntlet/v3/`). |
| `anra-hexcore` | Sole consolidated HEXCORE branch (includes `anra_v5/planthir/` Level 8 and `gauntlet/` v4.0). |

**Working agreement.** Use Palantiri where it helps. Write custom code when necessary. Keep every agreed arm, hard case, control and seed. Record blocked work. Never silently override `C01â€“C07` to `NOT_APPLICABLE`, and always include `stage2.json` and `GAUNTLET_GPU_SCORECARD.{md,json}` in `*_SUMMARY.zip`. Keep costly training, sealed evaluation and promotion under owner control.

**Leave a useful handoff.** Record what changed, what failed, evidence paths, uncertainty and the next decision in the existing report and progress register. If a tool fell short, include `PALANTIRI_FEEDBACK` or `GAUNTLET_FEEDBACK` with the gap, workaround and smallest regression test.

## Magneto Kaggle feedback · 2026-12-21

See [PALANTIRI_FEEDBACK and GAUNTLET_FEEDBACK](research/green/MAGNETO.md#palantiri_gaps_and_overrides) for the G02 integer overflow, missing pair diagnostics and disk exhaustion during export. Test large disagreements and low-space delivery before spending GPU time.
