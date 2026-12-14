# Knowledge Extraction, Incremental Research Atlas & Cross-Branch Integration Spec

## 1. CLI & Programmatic Extraction Modes (`gauntlet/v3/campaign.py`)
`python -m gauntlet extract --archives <ZIP_OR_DIR...> --out <OUT_DIR> --mode <MODE>`
- **`inventory`**: inspects all archives/directories, computes canonical SHA-256 weight deduplication, writes `MODEL_INVENTORY.json`.
- **`qualify`**: checks `strict=True` adapter compatibility & interface matrix (`MODEL_QUALIFICATION.json`).
- **`screen` / `benchmark`**: evaluates qualified checkpoints on `v3_decision_fresh_v1` (disjoint stakes `(70, 110, 165, 230, 380)` + format invariance) & `v3_comp_reuse_ladder_v1` with SHA-256 prediction caching.
- **`deep_diagnostics`**: adds causal branch-mute + norm-matched sham interventions, failure signature scans, and earliest-stage localization.
- **`historical_compare` / `report` / `resume` / `full`**: updates `RESEARCH_ATLAS.json`, detects cross-generation regressions (`NEWLY_MEASURED_NO_PRIOR_BASELINE` never mislabeled `NEWLY_ACQUIRED`), emits all 13 JSON deliverables and 4 human-readable Markdown/TXT summaries.

## 2. Thirteen Machine-Readable Deliverables
`MODEL_INVENTORY.json`, `MODEL_QUALIFICATION.json`, `CAPABILITY_PROFILES.json`, `BENCHMARK_MANIFEST.json`, `EVALUATION_RECEIPTS.json`, `CAUSAL_EVIDENCE.json`, `HISTORICAL_COMPARISONS.json`, `SCIENTIFIC_FINDINGS.json`, `FAILURE_REGISTRY.json`, `CAPABILITY_REGISTRY.json`, `RESEARCH_RECOMMENDATIONS.json`, `EVALUATION_OBLIGATIONS.json`, `FINAL_STATUS.json` (plus `RESEARCH_ATLAS.json`).

## 3. Agent Responsibilities & Feedback Loop
- **Palantiri (`anra_v5.planthir/`):** Preserves `GAUNTLET_VERSION = "2.0.0"` and `rating_profiles` (`9`) compatibility while gaining `EVALUATION_OBLIGATIONS.json` tracking so `training_complete` stays strictly separate from `scientific_completion`.
- **HEXCORE (`neon/hexcore-grand-discovery`):** `D20`–`D23` (`HX14`–`HX19`) now run permanently in native GAUNTLET testers (`I09`, `D12`, `A18`, `L11`, `C15`, `C16`); future theoretical work targets unseen-stake numeric scaling without fragile parser branches (`K-1.5`).
- **Elendril (`Elendril`):** Receives structured negative/positive trade-off findings (e.g., V9.1 `value` vs `numeric` vs `byte_value` vs `raw`, format-flip rates `0.000`–`0.688`, and `CLAIM-X9A-A13-EXECUTED-METACOG = REVOKED`) plus `notebooks/GAUNTLET_V3_KNOWLEDGE_EXTRACTION_KAGGLE.ipynb` for owner-authorized full 251-hash GPU extraction.
