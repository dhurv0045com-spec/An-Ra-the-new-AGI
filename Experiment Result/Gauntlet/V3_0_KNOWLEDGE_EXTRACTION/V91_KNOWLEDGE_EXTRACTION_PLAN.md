# V9.1, V9 & X9A Frozen Knowledge Extraction Plan (GAUNTLET v3.0)

## 1. Objective & Zero-Training Policy
Extract comparable 18-axis cognitive profiles, fresh unseen-stake decision performance, causal pathway attributions, and historical regressions from the `256` completed checkpoints (`92` V9.1, `110` V9, `54` X9A) with **zero new model training** (`training_launched = false`).

## 2. Inventory & Deduplication Summary (`MODEL_INVENTORY.json`)
- **Total Checkpoints Inspected:** `256`
- **Distinct Canonical Parameter Hashes:** `251` (`5` exact weight duplicate artifacts identified via `compute_canonical_parameter_sha256` and prevented from inflating statistical sample size under `I09` / D23).
- **Hydration & Format Separation:**
  - `V9.1` (`92` `Utility` checkpoints): `QUALIFIED_DECISION` (`strict=True` against `experiments.v91.model.Utility`, open-ended byte generation explicitly `UNSUPPORTED`).
  - `V9` (`110` `PriceReadout` & `A-legacy` checkpoints): `QUALIFIED_DECISION` / `QUALIFIED_FULL`.
  - `X9A` (`54` `X9` byte-LM checkpoints): `QUALIFIED_FULL` (supports both 4-candidate logprob decision scoring and open byte-level `v3_comp_reuse_ladder_v1`).

## 3. Staged Execution Schedule
1. **CPU Screening Cohort (`completed` — `16` representative models):** Matched seed `223` across V9.1 `core:*`, seed `1223` (`rep1:value` vs `rep1:numeric`), V9 `A-full`/`A-free`, and X9A `A01`, `A02`, `A05-Sham`, `A13`, `A15-AdamW`.
2. **Full 251-Unique-Model GPU Queue (`235` tracked in `EVALUATION_OBLIGATIONS.json`):** Execute via `notebooks/GAUNTLET_V3_KNOWLEDGE_EXTRACTION_KAGGLE.ipynb` with SHA-256 cache resume:
   - Phase A: Evaluate remaining 83 V9.1 models (all 5 seeds across `raw`, `byte_value`, `value`, `numeric`, `sham`, `paired`, `cents`, `scale`, `rep1`/`rep2`) on `v3_decision_fresh_v1` (stakes `(70, 110, 165, 230, 380)` cents) and `run_numeric_branch_intervention`.
   - Phase B: Evaluate all 54 X9A models on `v3_comp_reuse_ladder_v1` and `v3_fewshot_ladder_v1` (`T2` + bounded `T3`).
   - Phase C: Merge all results into `RESEARCH_ATLAS.json` and recompute crossed seed x parent bootstraps (`n_seeds >= 3`) + Holm-Bonferroni FWER adjustments.
