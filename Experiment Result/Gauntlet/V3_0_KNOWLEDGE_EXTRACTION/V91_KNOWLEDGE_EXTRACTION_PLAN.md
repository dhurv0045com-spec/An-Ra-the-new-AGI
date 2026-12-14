# V9.1, V9 & X9A Frozen Knowledge Extraction Plan (GAUNTLET v3.0)

## 1. Objective & Zero-Training Policy
Extract comparable 18-axis capability profiles, fresh unseen-stake decision metrics (`fresh_unseen` strictly separated from `seen_contrast`), expanded compositional and few-shot learning-to-learn diagnostics, causal pathway audits, and historical regressions from the `256` completed checkpoints (`92` V9.1, `110` V9, `54` X9A) with **zero new model training** (`training_launched = false`).

## 2. Inventory & Deduplication Summary (`MODEL_INVENTORY.json`)
- **Total Checkpoints Inspected:** `256`
- **Distinct Canonical Parameter Hashes:** `251` (`5` exact weight duplicate artifacts detected via `compute_canonical_parameter_sha256` and prevented from inflating statistical sample size under `I09` / D23).
- **Hydration & Format Separation:**
  - `V9.1` (`92` `Utility` checkpoints): `QUALIFIED_DECISION` (`strict=True` + SHA-pinned semantic probes against `experiments.v91.model.Utility`, generative byte ladders explicitly `UNSUPPORTED` and `internal_computation` kept `UNSUPPORTED`).
  - `V9` (`110` `PriceReadout` & `A-legacy` checkpoints): `QUALIFIED_DECISION` / `QUALIFIED_FULL`.
  - `X9A` (`54` `X9` byte-LM checkpoints): `QUALIFIED_FULL` (supports 4-candidate logprob decision scoring, native `GAUNTLET` suite, `100`-case `v3_comp_reuse_ladder_v2`, and `100`-case multi-control `v3_fewshot_ladder_v2`).

## 3. Staged Execution Schedule
1. **CPU Screening & Multi-Seed Cohort (`completed` — `20` representative models in `839.96s`):**
   - `13` V9.1 checkpoints spanning matched seeds `223, 251, 277` across `core:numeric`, `core:value`, `core:byte_value`, plus `223, 251` across `core:raw` and `core:sham`.
   - `2` V9 checkpoints (`A-full-S1-ce-109`, `A-free-S1-ce-109` on seed `109`).
   - `5` X9A checkpoints (`X9A_DISC_A01_S9_19`, `A02`, `A05-Sham`, `A13`, `A15-AdamW` on seed `19`).
2. **Full 251-Unique-Model GPU Queue (`231` tracked in `EVALUATION_OBLIGATIONS.json`):** Execute via owner-authorized run of `notebooks/GAUNTLET_V3_KNOWLEDGE_EXTRACTION_KAGGLE.ipynb` (pinned commit SHA, dual-GPU scheduling, `CACHE_MANIFEST.json` SHA-256 resume):
   - Phase A: Evaluate remaining V9.1 and V9 checkpoints across all seeds on `v3_decision_fresh_v2` and `run_numeric_branch_intervention` (`mechanism_dependence_audit`).
   - Phase B: Evaluate remaining X9A checkpoints on native `GAUNTLET` (`quick`/`standard`), `v3_comp_reuse_ladder_v2` (100 cases), and `v3_fewshot_ladder_v2` (100 cases, unrestricted + constrained controls).
   - Phase C: Merge cached evidence into `RESEARCH_ATLAS.json`, resolve `COHORT_INCOMPLETE_NO_ARCHITECTURE_RANKING`, and recompute crossed seed x parent bootstraps (`n_seeds >= 3`) + Holm-Bonferroni FWER adjustments bound strictly to `fresh_unseen`.
