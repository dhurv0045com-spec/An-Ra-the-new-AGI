# GAUNTLET Agent Guide (`GAUNTLET_AGENT.md` — Root Entry)

> **Root-visible entrypoint for GAUNTLET** (independent scientific judge for AN-RA). Do not confuse with the branch's [`agent.md`](agent.md) or Palantiri's [`PALANTIRI_AGENT.md`](PALANTIRI_AGENT.md).
> Authoritative package docs remain untouched inside `gauntlet/`: [`gauntlet/AGENT.md`](gauntlet/AGENT.md), [`gauntlet/GAUNTLET.md`](gauntlet/GAUNTLET.md), [`gauntlet/docs/GAUNTLET_MASTER_SPEC.md`](gauntlet/docs/GAUNTLET_MASTER_SPEC.md), and [`gauntlet/docs/PALANTIRI_V4_GPU_HANDOFF_SPEC.md`](gauntlet/docs/PALANTIRI_V4_GPU_HANDOFF_SPEC.md).

---

## 1. Quick Boot & Mandatory Judge Gates

```bash
python -m gauntlet selfcheck
python -m gauntlet calibrate-v4
```

- **GAUNTLET v4.1 (`gauntlet/v4/`, `32` orthogonal, self-calibrated live-GPU testers):**
  - **Stage 0 (`10` testers — Pre-Train Fail-Fast):** `H01` CUDA handshake, `D01–D04` data, `L01–L03` algorithm, `A01–A02` architecture (`run_stage0_preflight(..., fail_fast=True)`).
  - **Stage 1 (`18` testers — Hot-VRAM Checkpoint):** `I01–I03` integrity, `A03–A04` architecture, `C01–C11` cognition, `E01–E02` efficiency (`run_stage1_checkpoint`, supporting explicit `role`, `domain_axes`, `case_scores`, and `continual_metrics`).
  - **Stage 2 (`4` testers — Campaign Integration):** `G01–G04` matched exposure, paired stats (including continuous `G02`), regression matrix (`domain_axes` `G03`), sealed confirmation (`run_stage2_campaign(..., baseline_model_id=...)` → `GAUNTLET_GPU_SCORECARD.{json,md}` + `GAUNTLET_LEADERBOARD.jsonl`).
  - **Universal Offline Handoff CLI:** `python -m gauntlet eval-bundle path/to/bundle.zip --out out_dir --device auto` (`EVALUATION_HANDOFF_MANIFEST.json`, `schema = "gauntlet-handoff-manifest-v1"`).
  - **Strict 4-State Verdicts:** `PASS | FAIL | NOT_APPLICABLE | ADAPTER_ERROR`. Never treat `ADAPTER_ERROR` as a `0%` model score or route it into `G-CORR`.
- **GAUNTLET v2/v3 (`73` testers + `gauntlet-scorer-v2.1` + `v3` knowledge extraction):** Follow the full 9-step procedure and CLI recipes in [`gauntlet/AGENT.md`](gauntlet/AGENT.md) (`plan`, `run --strict`, `verify --strict`, `compare --require-compatible`, `diagnose`, `inventory`, `extract`, `atlas`).
- **GAUNTLET IVIL v3.1.0 (`gauntlet/ivil/`, `41` calibrated probes: 12 algorithm, 14 architecture, 11 cognition, 4 infrastructure + 6 AGI primitives + Rust/C++20/Python cross-runtime engine + multi-seed power guard):**
  - Run `python -m gauntlet calibrate-ivil` (`41/41` PASS) and `python -m gauntlet ivil --list-probes` (or `python -m anra_v5.palantiri gauntlet-ivil-discover`).
  - Run mandatory Stage-0 causal-leakage kill gate before step 1 via `run_ivil_stage0_kill_gate(subject, require_causal_mask=True, fail_fast=True)` (or `GauntletBridge.run_ivil_stage0_kill_gate`).
  - Aggregate multi-seed reports via `aggregate_multiseed_ivil_reports(arm_seed_reports, min_seeds=3, out_dir=...)` (or `GauntletBridge.aggregate_ivil_multiseed`) and check horizon adequacy via `assess_training_horizon_adequacy` (`CONFIRMED_LAW` vs `UNDERTRAINED_HORIZON` / `PRELIMINARY_LOW_SEED`).
  - See [`gauntlet/docs/GAUNTLET_IVIL.md`](gauntlet/docs/GAUNTLET_IVIL.md) for `run_ivil_suite`, 4-stage earliest bottleneck localization, evidence-gated `donor_hybrid_proposals`, and Pareto frontiers.
- **Palantiri Integration & TPU v5e-8 Mirror:** See [`research/planthir/GAUNTLET_INTEGRATION_GUIDE.md`](research/planthir/GAUNTLET_INTEGRATION_GUIDE.md) and [`PALANTIRI_AGENT.md`](PALANTIRI_AGENT.md). For TPU-trained models, Palantiri's `build_tpu_gauntlet_adapter` supplies a SHA-verified `device="cpu"` mirror (`accelerator="tpu_v5e_8"`; `E02` honestly emits `GPU_RUNTIME_UNMEASURED_ON_CPU_HOST`).

## 2. Hard Rules

1. **Never mutate `gauntlet/` benchmarks or scoring rules** to make an experiment pass.
2. **Never silently override `C01–C07` to `NOT_APPLICABLE`** without printing exact `PASS / FAIL / NOT_APPLICABLE / ADAPTER_ERROR` counts and showing native domain benchmarks alongside them.
3. **Always include `stage2.json` and `GAUNTLET_GPU_SCORECARD.{md,json}`** in `*_SUMMARY.zip` and the top-level report.
4. **Keep raw artifacts** (`EVIDENCE.jsonl`, `.pt`, `.zip`, `.gauntlet_cache/`) outside Git; commit only curated summaries under `Experiment Result/Gauntlet/`.
5. **Sole canonical branch:** **`gauntlet`** (former `gauntlet-v3` branch is retired).
