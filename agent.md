# `hitchhiker` Branch Guide (`agent.md`)

> This file is the **branch-level guide** for `hitchhiker` only. Platform and judge manuals live separately at the repository root so agents never confuse them:

| Manual | Role |
|---|---|
| [`PALANTIRI_AGENT.md`](PALANTIRI_AGENT.md) | **Palantiri Level-8** execution, custody, orchestration & TPU v5e-8 constitution (mirrored in `anra_v5/planthir/` and `research/planthir/`) |
| [`GAUNTLET_AGENT.md`](GAUNTLET_AGENT.md) | **GAUNTLET** independent scientific judge entrypoint (links untouched [`gauntlet/AGENT.md`](gauntlet/AGENT.md), [`gauntlet/GAUNTLET.md`](gauntlet/GAUNTLET.md), and v4.0 spec) |
| [`orchestrator_agent.md`](orchestrator_agent.md) | Experiment design & planning playbook |
| [`execution_agent.md`](execution_agent.md) | Experiment build, execution, verification & archive runbook |
| [`AGENTS.md`](AGENTS.md) | Repository-wide commit, `progress.md`, and safety rules |

On `hitchhiker`, check the latest Avendi owner results in `README.md` before scheduling new jobs, preserve `anra_v5/palantiri/tpu.py` and `experiments/avendi_y11/`, follow `PALANTIRI_AGENT.md` + `GAUNTLET_AGENT.md` + `research/planthir/TPU_V5E8_GUIDE.md`, and always include `stage2.json` and `GAUNTLET_GPU_SCORECARD.{md,json}` in `*_SUMMARY.zip`.
