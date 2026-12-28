# Repository instructions

## Progress register

After each meaningful change, upgrade or execution in this repository, append an entry to root `progress.md` before the final handoff or commit.

- Include the local date (`YYYY-MM-DD`), AI name (for example, `Codex`) and a short activity title.
- Limit each entry to five nonempty lines, including its heading. Multiple entries on the same date are allowed.
- Describe actual work and verification concisely. Distinguish implemented code, engineering controls and observed research results; state pending execution when relevant.
- Preserve previous entries. Record later corrections as new entries rather than silently rewriting history.

## Curated owner results

In `Experiment Result/V7/` and `Experiment Result/V7.1/`, commit only focused Markdown reports and essential curated JSON metrics/provenance. Keep owner-supplied ZIPs, full raw receipts, plots, duplicate CSV exports and raw intake directories outside Git. Maintain reusable analysis code under `tools/`.

## Universal evaluation (`gauntlet/`)

Read [`GAUNTLET_AGENT.md`](GAUNTLET_AGENT.md), [`gauntlet/AGENT.md`](gauntlet/AGENT.md), [`gauntlet/GAUNTLET.md`](gauntlet/GAUNTLET.md), and [`research/planthir/GAUNTLET_INTEGRATION_GUIDE.md`](research/planthir/GAUNTLET_INTEGRATION_GUIDE.md) before evaluating any AN-RA architecture, learning algorithm, dataset, checkpoint, or branch change (`python -m gauntlet --help`, `python -m gauntlet selfcheck`, `python -m gauntlet calibrate-v4`). For GPU experiments, wire the GAUNTLET v4.0 3-stage pipeline (`Stage 0 fail_fast -> Stage 1 hot-VRAM -> Stage 2 scorecard + handoff bundle`), treat `ADAPTER_ERROR` strictly as a wiring/device/schema bug rather than a model failure, keep raw Gauntlet `EVIDENCE.jsonl`, cache directories, and `.pt` checkpoints outside Git, commit only curated summaries under `Experiment Result/Gauntlet/`, and never mutate `gauntlet/` benchmarks or scoring rules to make an experiment pass.

## Palantiri Level 10 Platform & Scientific Completion (`anra_v5/planthir/`)

Follow [`PALANTIRI_AGENT.md`](PALANTIRI_AGENT.md), [`orchestrator_agent.md`](orchestrator_agent.md), and [`execution_agent.md`](execution_agent.md) (`PLANTHIR_LEVEL = 10`, kept byte-identical across root, `anra_v5/planthir/`, and `research/planthir/`), plus [`research/planthir/TPU_V5E8_GUIDE.md`](research/planthir/TPU_V5E8_GUIDE.md) for Kaggle TPU v5e-8 runs and [`research/planthir/V95_EXECUTION_RECOVERY_GUIDE.md`](research/planthir/V95_EXECUTION_RECOVERY_GUIDE.md) for multi-session dual-T4 recovery. Follow the Level-10 lifecycle (`Scientific question -> Registered hypothesis -> Stage-0 causal kill gate (ARCH05) & check-ivil-subject -> GAUNTLET qualification (v4 + IVIL v3.0) -> Palantiri execution -> 3-axis scorecard, iso-quality & shortcut-gap measurement -> Diagnostic feedback & evidence-gated hybrid planning -> Controlled correction -> Independent confirmation -> verify-campaign-bundle`). Never skip mandatory preflight/calibration gates (`doctor`, `shield`, `scientific-shield`, `level9-shield`, `level10-shield`, `check-ivil-subject`, `calibrate-v4`, `calibrate-ivil`), never launch training after a failed Stage 0 or causal-leakage gate, never claim unsupported hardware precision (e.g., BF16/FP4 on `sm_75` T4), never report proxy parameter counts or commit compiled native binaries (`.exe`/`.dll`/`.so`/`.xirs`/`.x12s`/`.xmsk` — verify via `native-audit`), never skip serial-vs-batched parity, L10-RESUME bit-exactness, or ablation weight-hash restoration checks, never report `training_complete` as `scientifically_complete` when obligations remain unresolved or `verify-campaign-bundle` fails, never treat `ConfirmLock` unlocking without cold-rescored held-out evaluation as confirmation evidence, and never resume weights-only checkpoints as exact training continuation.

