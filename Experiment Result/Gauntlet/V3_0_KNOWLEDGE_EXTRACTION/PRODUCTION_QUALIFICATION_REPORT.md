# GAUNTLET v3.0 Production Qualification Report

**Campaign ID:** `gauntlet-v3-abb6e43221` | **Engine:** `GAUNTLET_ENGINE_VERSION = 3.0.0` | **Core Contract:** `2.0.0` | **Scorer:** `gauntlet-scorer-v2.1`

## 1. Real Archive Qualification & Verification Results
All three owner FULL archives (`ELENDRIL_V91_FULL.zip`, `ELENDRIL_V9_FULL.zip`, `ELENDRIL_V8_X9A_FULL (1).zip`) were inspected without launching training (`training_launched = false`):
- **Checkpoints inventoried:** `256` (`V9.1`: `92`, `V9`: `110`, `X9A`: `54`) -> `251` distinct parameter hashes, `5` exact weight duplicates detected.
- **Models hydrated (`strict=True`) & benchmarked locally on CPU:** `16` representative models (`10.29s` cached replay after initial SHA-256 cache population), `235` remaining obligations recorded transparently in `EVALUATION_OBLIGATIONS.json`.

## 2. Empirical Highlights Observed on `v3_decision_fresh_v1` (Unseen Stakes)
- **Top Evaluated Cohort Model (`rep1-value-1223`, `rep1:value`):** fresh joint = `0.393`, single = `0.625`, mean regret = `11.51` cents, format flip = `0.188`.
- **Lowest Mean Regret (`core-value-223`, `core:value`):** fresh joint = `0.250`, single = `0.625`, mean regret = `7.58` cents, format flip = `0.229`.
- **V9.1 `Byte_value` (`core-byte_value-251` vs `core-byte_value-223`):** fresh joint `0.214` / `0.179`, regret `17.07c` / `29.22c`, format flip `0.000` / `0.417` (zero-flip on seed 251, strong seed variance).
- **V9.1 `Numeric` & `Raw` on seed 223:** `core-raw-223` (`joint = 0.000`, regret `102.24c`, flip `0.604`) and `core-numeric-223` (`joint = 0.000`, regret `18.39c`, flip `0.688`).
- **Causal Mute + Norm-Matched Sham Control (`CAUSAL_EVIDENCE.json`):**
  - `rep1-value-1223`: clean `0.393` (`11.51c`) -> muted `0.143` (`19.26c`) vs norm-matched sham `0.250` (`17.82c`), demonstrating genuine pathway signal beyond scale disruption.
  - `core-sham-223`: clean `0.036` -> muted `0.036` (`0.000` action flips), verifying sham null behavior.
  - `rep1-numeric-1223`: muting the numeric branch *increased* joint accuracy (`0.036 -> 0.107`), exposing negative branch interference.
- **X9A Open-Generation Capabilities (`v3_comp_reuse_ladder_v1`):** `X9A_DISC_A02_S9_19` & `X9A_DISC_A13_S9_19` achieved `0.125`, `X9A_DISC_A15-AdamW_S9_19` `0.062`, while `X9A_DISC_A01_S9_19` and `X9A_DISC_A05-Sham_S9_19` measured genuine `0.000` (`MEASURED_ZERO`); V9/V9.1 remained explicitly `UNSUPPORTED` (`None`).

## 3. Open Limitations & Next Required Run
1. Single-seed / subset evaluation (`16 / 251` unique models) has `n_seeds < 3` on individual comparisons; run all `251` unique hashes in `notebooks/GAUNTLET_V3_KNOWLEDGE_EXTRACTION_KAGGLE.ipynb` before population bootstrap claims.
2. `V9.1` 4-action heads only inspect Step-1 VOI logits; closed-loop Step-2 post-observation answer revision requires X9A or generative V9/V10 models.
