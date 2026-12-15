# Avendi V8-Y9 — Release, Owner Run Results & Qualification Evidence

**2026-12-15** · [**Owner Dual-T4 Run Report (`198/207` Completed, `PARTIAL`)**](owner-run/RESULTS.md) · [**Verified Metrics JSON**](owner-run/METRICS.json)

**Status:** Kaggle 2×T4 owner run completed **`198/207`** jobs (`AVENDI_V8_Y9_RUN_FULL.zip`, SHA-256 `074e59bea0dd721611ce82b4afe93d23ba7a9b3912cd40e61a5cf64be88631fc`, `195` `.pt` checkpoints preserved). **`9` legacy-baseline jobs failed** (`6` `multihead_unrepaired` FP16 `-1e9` overflow; `3` `typed_width_only_3091` `relations >= 8` OOB); `ConfirmLock` remained strictly sealed (`confirmation_executed: false`). Key dev findings: fixed-gain cosine rescued `w=3091` (`100%` vs `3.1%`), `multihead_repaired` (`100%`), `hybrid_repaired` (`100%` vs `0%`), and `continuous_repaired` (`96.9%` vs `0%`); `staged_curriculum` beat tier-count-matched `shuffled_curriculum` (`93.4%` vs `53.6%`); `memory_absent_recency` solved `erase_relevant` (`97.1%`) & `conflict_last_write` (`98.3%`); `control_error_recovery` hit `100.0%` restart selection on injected errors (`0%` natural-only); `S2_useful_capacity`, `S3_growth`, `S4_programs`, `S6_reader` unseen syntax, and `acq_learned_belief` remain unresolved.
**Branch:** `hitchhiker`  
**Pinned Source Commit (`CODE_SHA`):** `110e6b7ecabf5756c644b838863eb3b194ad29cf`  
**Protocol SHA-256:** `f52f631ed1cbbc152e654b44bde6a1c3684622573e3f2e015f823faa5cdcff26`  
**Pinned Notebook:** [`notebooks/AVENDI_V8_Y9_T4X2.ipynb`](../../notebooks/AVENDI_V8_Y9_T4X2.ipynb)  
**Scientific Design & Y8B Audit:** [`research/avendi/AVENDI_V8_Y9_DESIGN.md`](../../research/avendi/AVENDI_V8_Y9_DESIGN.md)

---

## 1. Verified CPU Engineering Qualification (Zero GPU Scientific Claims)

| Check | Result | Scope & Exact Counts |
|---|---|---|
| Palantiri Level-8 Self-Checks | **PASS** | `level=8`, `doctor=GREEN_SIGNAL`, `calibrate=6/6`, `shield=5/5`, `scientific-shield=10/10`, `gauntlet-discover=73` |
| GAUNTLET Self-Check | **PASS** | `python -m gauntlet selfcheck` (`passed: true`) |
| `u0000` All-Architecture + FP16 + `0xB5` Smoke | **PASS** | `12/12` Y9 architectures passed `validate_fp16_autocast_forward_backward`; `8/8` `UTF8.decode_lossy` byte decoder shield cases passed |
| Y9 Focused Unit, Custody & Dispatch Suite | **PASS** | `tests/test_avendi_y9.py`: `13 passed in 18.30s` (S4 shortcut bounds `<= 0.16` vs `0.35` gate, S3 exact `expand_modular_fmc` `< 1e-5` max diff + nonzero new-pathway grads, S2 multiset curriculum match, S6 `ABSENT=64` + Bellman DP, production split disjointness + planted leak, batched/serial parity `atol=1e-4`, 207-job mocked dual-GPU deferral/resume + `ConfirmLock`, 3-seed real `score_completed` + `verify_y9_evidence`, 3 targeted recovery/tamper tests) |
| Fresh-Subprocess Palantiri CLI Replay Chain | **PASS** | `--backend-module experiments.avendi_y9.module`: `init -> validate --canary -> run --canary --device cpu -> verify-bundle -> replay-bundle` (`CUSTODY_VERIFIED`, `REPLAY_VERIFIED`, `MATCHED` 16/16 cases) |
| Pre-Push Regression Suite | **PASS** | `43 passed in 95.21s` across `test_avendi_y9.py`, `test_gauntlet_panel_integrity.py`, `test_gauntlet_findings.py`, `test_planthir_level8.py`, `test_planthir_level7.py` |
| Clean `git archive` + Pinned Notebook Check | **PASS** | `verify.py --check` (`verified: true`); extracted `110e6b7ecabf5756c644b838863eb3b194ad29cf` ZIP and verified `--inventory` (`207` jobs) |

---

## 2. How to Run (Kaggle 2×T4)

1. Open [`notebooks/AVENDI_V8_Y9_T4X2.ipynb`](../../notebooks/AVENDI_V8_Y9_T4X2.ipynb) on Kaggle with **Internet enabled** and **2× Tesla T4 GPUs**.
2. Click **Run All** (`OWNER_AUTHORIZED = True`, `SESSION_MINUTES = 600`).
3. If a session stops early, attach only the latest `AVENDI_V8_Y9_RUN_FULL.zip` to continue from verified checkpoints.
4. Once `AVENDI_V8_Y9_RUN_FULL.zip` finishes all `207/207` jobs and `confirmation/scores.json`, verify independently via:
   ```bash
   python -c "from pathlib import Path; from experiments.avendi_y9.verify import verify_y9_evidence; print(verify_y9_evidence(Path('AVENDI_V8_Y9_RUN_FULL.zip')))"
   ```

---

## 3. `PALANTIRI_FEEDBACK` & `GAUNTLET_FEEDBACK`

- **`PALANTIRI_FEEDBACK` (1 — `StaticPromptKernel.structural_signature` key fallback):**
  - `gap_or_bug`: `StaticPromptKernel.structural_signature(world)` checks `canonical_family_key`, `sig`, `family_id`, or falls back to `hops`, ignoring `"family"` and `"live_rows"`, which can silently collapse distinct worlds to `"hops:1"` unless `"canonical_family_key"` is explicitly populated.
  - `rule_overridden`: Populated `"canonical_family_key"` via `canonical_graph_isomorphism_hash(live_rows)` and `"family_id"` in `experiments/avendi_y9/module.py` alongside `verify_split_disjointness`.
  - `local_workaround`: Explicit canonical key assignment in `build_y9_dataset`.
  - `suggested_upstream_fix`: Have `StaticPromptKernel.structural_signature` inspect `"family"` and compute `canonical_graph_isomorphism_hash(world["live_rows"])` as fallback when present.
- **`PALANTIRI_FEEDBACK` (2 — `CampaignOrchestrator.run_waves` schema & multi-stage `validate_paired_arm_records_preflight`):**
  - `gap_or_bug`: `run_waves` returns `"completed_jobs": list[str]` (without `"completed"`/`"failed"` object lists), and `validate_paired_arm_records_preflight` defaults `require_unique_without_scope=True` even when `scope` (`stage`) is present on all records.
  - `rule_overridden`: Wrapped `run_waves` in `experiments/avendi_y9/campaign.py` (`dispatch`) to inspect `"completed_jobs"`, and keyed `arm_id` uniquely by `stage:arm:width`.
  - `local_workaround`: Wrapper logic in `campaign.py` + unique composite `arm_id` in preflight.
  - `suggested_upstream_fix`: Include `"failed_jobs"` in `run_waves` return dict and allow `require_unique_without_scope=False` default when `scope_keys` disambiguate all rows.
- **`GAUNTLET_FEEDBACK`:**
  - `gauntlet/v3` (`73` testers) and `gauntlet selfcheck` ran cleanly with zero modifications to `gauntlet/`. Suggest exposing a direct helper to score Y9 `FactorizedModularCore` and `RegisterSlotExecutor` subjects in a future `gauntlet.v3` adapter once Y9 owner GPU checkpoints are produced.
