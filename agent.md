# `palantiri` Branch Guide (`agent.md`)

> This file is the **branch-level guide** for `palantiri` only. Platform and judge manuals live separately at the repository root so agents never confuse them:

| Manual | Role |
|---|---|
| [`PALANTIRI_AGENT.md`](PALANTIRI_AGENT.md) | **Palantiri Level-8** execution, custody, orchestration & TPU v5e-8 constitution (mirrored in `anra_v5/planthir/` and `research/planthir/`) |
| [`GAUNTLET_AGENT.md`](GAUNTLET_AGENT.md) | **GAUNTLET** independent scientific judge entrypoint (links untouched [`gauntlet/AGENT.md`](gauntlet/AGENT.md), [`gauntlet/GAUNTLET.md`](gauntlet/GAUNTLET.md), and v4.0 spec) |
| [`orchestrator_agent.md`](orchestrator_agent.md) | Experiment design & planning playbook |
| [`execution_agent.md`](execution_agent.md) | Experiment build, execution, verification & archive runbook |
| [`AGENTS.md`](AGENTS.md) | Repository-wide commit, `progress.md`, and safety rules |

On `palantiri`, preserve `gauntlet/` untouched, keep `PALANTIRI_AGENT.md` / `orchestrator_agent.md` / `execution_agent.md` byte-identical across root, `anra_v5/planthir/`, and `research/planthir/`, and run `python -m anra_v5.palantiri doctor` + `python -m gauntlet calibrate-v4` before making claims.
