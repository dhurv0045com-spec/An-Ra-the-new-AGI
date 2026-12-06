# Palantiri Gaps & Pre-Authorized Overrides (`gauntlet/`)

Recorded per `orchestrator_agent.md` / `execution_agent.md` guidelines:

1. **Multi-axis capability registry & diff-based test planner:** `anra_v5.planthir` provides campaign-level `ExperimentRegistration` and `CartridgeRunner` for training campaigns, not a 57-test read-only evaluation registry (`I*`, `D*`, `A*`, `L*`, `C*`, `G*`, `E*`) with Git-diff routing and shared single-pass frozen inference caching (`EvaluatedContext`). Gauntlet implements this layer cleanly on top of Palantiri primitives.
2. **Unified `X7CognitiveModel` adapter (`X7ModelAdapter`):** Palantiri's built-in `LegacyByteObservablePolicy` targets older `V8`/`X1` checkpoints. Gauntlet adds `X7ModelAdapter` and `CheckpointArtifactAdapter` (reusing `UTF8.decode_lossy`, `score_typed_output`, `validate_fp16_autocast_forward_backward`, and `CheckpointCatalog`).
3. **Diagnostic anti-fabrication graph (`gauntlet/diagnostics/engine.py`):** Complements `anra_v5.planthir.interpretation.synthesize_scientific_interpretation` (which assumes full Palantiri intervention dicts) with direct symptom->hypothesis->next-test mapping over Gauntlet's `TestResult` contracts and strict `OBSERVED_LIMITATION_CAUSE_UNKNOWN` enforcement when white-box lesion data is absent.
4. **Sealed panel repeated-access audit (`SealedPanelCustody`):** Wraps `anra_v5.planthir.custody.ConfirmLock` with an append-only `SEALED_ACCESS_LOG.jsonl` gate (`SEALED_REPEATED_ACCESS`) so the same cohort cannot silently re-open sealed confirmation splits repeatedly.
5. **Resource measurement return signature (`anra_v5.planthir.resources.measure_process_memory_bytes`):** Returns `(current_rss_bytes, peak_rss_bytes, source_label)` tuple; callers must unpack all three values.
