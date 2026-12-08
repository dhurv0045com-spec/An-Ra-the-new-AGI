# Palantiri Level 8 ↔ GAUNTLET Integration Guide

## 1. End-to-End Scientific Workflow

```
Scientific Question
  └─▶ Registered Hypothesis & ScientificObligationLedger
        └─▶ GAUNTLET Pre-Training Qualification (T0/T1: integrity, data, arch, algo)
              └─▶ Palantiri Multi-GPU Execution (DynamicLaneScheduler, exact exposure & receipts)
                    └─▶ GAUNTLET Checkpoint Measurement (T2 frozen + intermediate hooks, T3 opt-in)
                          └─▶ Evidence-Backed Diagnostic Feedback (DIAGNOSTICS.json)
                                └─▶ Controlled Preregistered Correction (job_resolver + PreregisteredCorrectiveRule)
                                      └─▶ Independent Held-Out Confirmation (cold-rescored CONFIRM_EVIDENCE.jsonl + ConfirmLock)
                                            └─▶ Obligation Reconciliation -> SCIENTIFIC_REPORT.{json,md}
```

## 2. Responsibility Boundary (Evaluator Independence)
- **Palantiri (`anra_v5.planthir`)** manages experiment definitions, trainers, exact-resume vs inference-only checkpoints, multi-GPU dynamic scheduling, matched-exposure accounting, session archives, obligation ledgers, and custody locks.
- **GAUNTLET (`gauntlet/`)** remains untouched as an independent judge scoring panels, checking instrument integrity (`I01`–`I06`), running causal/mechanism diagnostics, and detecting fabricated causal claims.
- **[`gauntlet_bridge.py`](../../anra_v5/planthir/gauntlet_bridge.py)** connects both subsystems read-only and fail-closed without mutating `gauntlet/` thresholds or benchmarks.

## 3. Core Level-8 APIs
- `GauntletBridge.discover_testers(...)`: discover applicable GAUNTLET testers read-only (`python -m anra_v5.palantiri gauntlet-discover`).
- `GauntletBridge.qualify_before_training(adapter, out_dir=...)`: returns `GauntletQualificationVerdict` (`QUALIFIED | REJECTED | INVALID_INSTRUMENT`), wired via `CampaignOrchestrator.run_registered_plan(..., gauntlet_qualify_fn=...)`.
- `GauntletBridge.evaluate_checkpoint(adapter, out_dir=..., stage="intermediate"|"final")`: runs frozen T2 evaluation, verifies `weights_mutated == False`, and restores `model.training`.
- `GauntletBridge.compare_subjects(run_dirs, exposure_by_run=...)`: runs `gauntlet.scoring.compare_runs` alongside `audit_matched_exposure()`.
- `GauntletBridge.build_job_resolver(rules)`: connects `PreregisteredCorrectiveRule` + GAUNTLET `DIAGNOSTICS.json` directly into `CampaignOrchestrator.run_registered_plan(..., job_resolver=...)`.
- `GauntletBridge.execute_independent_confirmation(...)`: verifies `ConfirmLock`, checks `SEALED_REPEATED_ACCESS`, loads eligible checkpoints on disk, runs held-out `sealed_confirm_v1` evaluation, writes + cold-rescores `CONFIRM_EVIDENCE.jsonl`, computes McNemar/Holm-Bonferroni/paired bootstrap stats, and stamps `ConfirmLock.record_confirmation_execution(...)`.
- `ScientificObligationLedger` (`obligations.py`): persists cross-campaign obligations and separates `training_complete` from `scientifically_complete`.
