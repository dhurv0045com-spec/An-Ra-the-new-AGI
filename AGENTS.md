# Repository instructions

Before designing or executing an experiment, read `anra_v5/planthir/EXPERIMENT_DESIGN.md` from the repository root or run `python -m anra_v5.palantiri design`. Choose relevant sections with `--focus`, record the selection in the existing plan and check it against actual probes before launch. Apply this to custom notebooks too. Reuse the plan across agents. The checklist grants no launch or promotion authority.

## Progress register

After each meaningful change, upgrade or execution in this repository, append an entry to root `progress.md` before the final handoff or commit.

- Include the local date (`YYYY-MM-DD`), AI name (for example, `Codex`) and a short activity title.
- Limit each entry to five nonempty lines, including its heading. Multiple entries on the same date are allowed.
- Describe actual work and verification concisely. Distinguish implemented code, engineering controls and observed research results; state pending execution when relevant.
- Preserve previous entries. Record later corrections as new entries rather than silently rewriting history.

## Curated owner results

In `Experiment Result/V7/` and `Experiment Result/V7.1/`, commit only focused Markdown reports and essential curated JSON metrics/provenance. Keep owner-supplied ZIPs, full raw receipts, plots, duplicate CSV exports and raw intake directories outside Git. Maintain reusable analysis code under `tools/`.

## Universal evaluation (`gauntlet/`)

Read [`gauntlet/AGENT.md`](gauntlet/AGENT.md) and [`gauntlet/GAUNTLET.md`](gauntlet/GAUNTLET.md) before evaluating any AN-RA architecture, learning algorithm, dataset, checkpoint, or branch change (`python -m gauntlet --help`). Keep raw Gauntlet `EVIDENCE.jsonl`, cache directories, and `.pt` checkpoints outside Git; commit only curated summaries under `Experiment Result/Gauntlet/`. Never mutate `gauntlet/` benchmarks or scoring rules to make an experiment pass.

## Palantiri Level 8 Platform & Scientific Completion (`anra_v5/planthir/`)

Follow [`agent.md`](agent.md), [`orchestrator_agent.md`](orchestrator_agent.md), and [`execution_agent.md`](execution_agent.md) (`PLANTHIR_LEVEL = 8`, kept byte-identical across root, `anra_v5/planthir/`, and `research/planthir/`). Follow the Level-8 lifecycle (`Scientific question -> Registered hypothesis -> GAUNTLET qualification -> Palantiri execution -> GAUNTLET measurement -> Diagnostic feedback -> Controlled correction -> Independent confirmation`). Never report `training_complete` as `scientifically_complete` when obligations remain unresolved, never treat `ConfirmLock` unlocking without cold-rescored held-out evaluation as confirmation evidence, and never resume weights-only checkpoints as exact training continuation.

