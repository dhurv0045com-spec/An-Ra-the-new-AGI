# `Elendril` Branch Guide (`agent.md`)

> This file is the **branch-level guide** for `Elendril` only. Platform and judge manuals live separately at the repository root so agents never confuse them:

| Manual | Role |
|---|---|
| [`PALANTIRI_AGENT.md`](PALANTIRI_AGENT.md) | **Palantiri Level-8** execution, custody, orchestration & TPU v5e-8 constitution (mirrored in `anra_v5/planthir/` and `research/planthir/`) |
| [`GAUNTLET_AGENT.md`](GAUNTLET_AGENT.md) | **GAUNTLET** independent scientific judge entrypoint (links untouched [`gauntlet/AGENT.md`](gauntlet/AGENT.md), [`gauntlet/GAUNTLET.md`](gauntlet/GAUNTLET.md), and v4.0 spec) |
| [`orchestrator_agent.md`](orchestrator_agent.md) | Experiment design & planning playbook |
| [`execution_agent.md`](execution_agent.md) | Experiment build, execution, verification & archive runbook |
| [`AGENTS.md`](AGENTS.md) | Repository-wide commit, `progress.md`, and safety rules |

On `Elendril`, focus on learner architectures, X-series/V9.x experiments, and testing whether mechanisms survive unfamiliar worlds. Follow `PALANTIRI_AGENT.md` and `GAUNTLET_AGENT.md` for all execution, custody, and evaluation gates; never silently override `C01–C07` to `NOT_APPLICABLE`, and always include `stage2.json` and `GAUNTLET_GPU_SCORECARD.{md,json}` in `*_SUMMARY.zip`.
