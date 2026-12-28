# ASTRA • Xavier 16 Cornerstone v3 — Wave 0 Forensic Audit & Wave 1 Factorial Report

- **Evaluation ID:** `astra-cornerstone-v3` | **Base commit preserved:** `13a741b0414aaf276affd6eefcd9e74dd57bcdea`
- **Local hardware:** RTX 4050 (`sm_89`, `6 GiB`), PyTorch `2.11.0+cu128`
- **Scope note:** All numbers below are verified local Wave 0 / Wave 1 / smoke measurements (`scientifically_complete=False`). Full ~21M multi-seed Wave 2/3 Kaggle 2×T4 (`sm_75`) execution is pending via the pinned amended notebook.

## 1. Wave 0 — All 6 Legacy Audit Findings Reproduced & Repaired

| # | Legacy Defect (`13a741b0`) | Reproduced Count | Repaired `astra-cornerstone-v3` Control |
| :--- | :--- | :--- | :--- |
| 1 | `balah_suite.py:run_neural_continuous_env` answer leakage (`y` in 11/12 queries, `SWAP`/`BAD_SRC`, slot 0 `x+0` ≠ slot 9 `x+2`) | **`12/12`** copy-dummy score | Opaque `(x->y)` history, zero cues, true exact slot-0 return, scored before feedback (`copy=0.0`, blocked) |
| 2 | Prompt/target contract mismatch (`_seg` emits `\|T:...\|A:...` vs `_greedy_decode` bare + EOS) | Confirmed | 4-way evaluation (`direct_bare`, `free_trace` strict parser, `forced_answer_marker`, `teacher_forced_gold` privileged) |
| 3 | Default seed `16201` shard fragmentation across row boundaries | **`500/1833` A, `378/1791` B, `312/1487` C** | Intact episode packing + exact `doc_ids` block-diagonal causal mask (`fragmentation_rate = 0.0`) |
| 4 | Eval overlap with intact training pool, `D` duplicates, `CORR`/`S4` tags | **`30/112` A, `10/112` B, `9/112` C**; `D` `126/136`, `72/80` | Dual-hash dedup vs actual shard exposure (`0` overlaps), tag-free, identifiability-derived abstention |
| 5 | Fabricated IVIL probes (`lb-lb`, hardcoded `1.0` flip, `0.75` acc, `[1,0,1,0]` labels) | All 4 confirmed | Real `h_glob` patching, real context-len acc, real correctness; component 16-d stores tagged `component_unit_probe` |
| 6 | Cyclic-distractor 4-choice shortcut | **`900/900`** dummy score | Unconstrained exact-gen primary + uniform-without-replacement 4-choice + 7 adversarial controls |

## 2. Wave 1 — 9-Cell Factorial (Local RTX 4050, `steps=24`, `B=4`)

- **Overfit-tiny-clean vs fail-randomized-unseen sanity:** loss `5.8561 → 0.1082`, **`clean_direct_acc = 1.000`**, **`rand_unseen_direct_acc = 0.125`** (confirms learning loop works without memorizing random unseen labels).

| Cell (`packing__format__regime`) | Frag Rate | Loss Start→End | Direct Acc | First-Tok `\|`/`T` Mass | Free Trace (Valid) | Forced `A:` | Teacher-Forced |
| :--- | ---: | :--- | ---: | ---: | :--- | ---: | ---: |
| `intact_block_masked__direct__fresh` | `0.00` | `5.78 → 2.45` | `0.000` | `0.006` | `0.000 (0.00)` | `0.000` | `0.000` |
| `intact_block_masked__direct__repeated` | `0.00` | `5.69 → 1.78` | `0.250` | `0.007` | `0.000 (0.00)` | `0.000` | `0.000` |
| `intact_block_masked__trace__fresh` | `0.00` | `5.74 → 2.84` | `0.000` | **`0.327`** | `0.000 (0.00)` | `0.000` | `0.000` |
| `intact_block_masked__trace__repeated` | `0.00` | `5.68 → 2.43` | `0.000` | **`0.322`** | `0.062 (0.38)` | `0.000` | `0.250` |
| `legacy_unmasked__direct__fresh` | `0.31` | `5.80 → 2.86` | `0.000` | `0.005` | `0.000 (0.00)` | `0.000` | `0.000` |
| `legacy_unmasked__direct__repeated` | `0.30` | `5.86 → 2.50` | `0.375` | `0.008` | `0.000 (0.00)` | `0.188` | `0.000` |
| `legacy_unmasked__trace__fresh` | `0.41` | `5.76 → 3.12` | `0.000` | **`0.275`** | `0.000 (0.00)` | **`1.000`** | **`1.000`** |
| `legacy_unmasked__trace__repeated` | `0.39` | `5.88 → 2.93` | `0.000` | **`0.207`** | `0.000 (0.06)` | `0.125` | `0.125` |
| `intact_block_masked__mixed__fresh` | `0.00` | `5.70 → 3.17` | `0.000` | `0.064` | `0.000 (0.00)` | `0.000` | `0.000` |

### Key Empirical Findings from Wave 1
1. **Contract-mismatch mechanism confirmed directly:** `trace`-trained cells place **`0.207–0.327`** first-token mass on `|`/`T` (**~40× higher** than `direct` cells at `0.005–0.008`), causing `direct_bare` to read `0.000` even when `forced_answer_marker` and `teacher_forced_gold` hit `1.000`.
2. **Intact block-masked packing lowers loss across all 4 matched pairs** (`2.45 vs 2.86`, `1.78 vs 2.50`, `2.84 vs 3.12`, `2.43 vs 2.93`) with `0.00` fragmentation vs `0.30–0.41` legacy fragmentation.
3. **Real-text document-level split (`HEXCORE.md` → `EVIDENCE_REGISTRY.md` → `README.md`):** smoothed byte-3gram **`7.0885 bpb`** vs untrained compact neural **`8.3580 bpb`** (fixed `REPO_ROOT = parents[4]` bug caught in smoke).
4. **Honest patching diagnostic (untrained smoke checkpoint):** `real_patch` (`2.22`) did NOT beat `matched_norm_random` (`4.63`) on the 8-step smoke model — proving the control catches spurious norm-driven shifts before training teaches real causal bindings!

## 3. Verification & Unresolved Issues

- **`tests/test_astra_cornerstone_v3.py`:** **6/6 OK (`37.8s`)** — Wave 0 repro (6/6), lossless UTF-8 (`NUL`/Hindi/emoji/invalid UTF-8/truncation), zero-frag zero-overlap packing, `scale_22m` (`20–24M`), block-diagonal `doc_ids` (`<1e-5` BLAS tol in `dispatched_top2`), real `true_early_exit`, carryable belief, all 5 VOI actions uniquely optimal, **bit-exact interrupted-vs-uninterrupted resume**, honest IVIL v3.0.0 (`0` `ADAPTER_ERROR`s, `IVIL-ALG11=PASS`).
- **`campaign_v3.py --mode smoke` + `cold_importer.py`:** **`ASTRA_V3_COMPLETE`**, `sha256_mismatches=[]`, `cold_checkpoint_replay_ok=True`.
- **Unresolved issues (honestly flagged):**
  - Full ~21M multi-seed Wave 2/3 Kaggle 2×T4 training and sealed confirmation have **not yet been executed**.
  - `dispatched_top2` shows `4.77e-7` BLAS cross-batch reduction noise across packed docs in the same expert linear call (`<1e-5`, zero semantic leakage).
  - Real-text byte pretraining corpus is currently a small repo-docs baseline (`HEXCORE.md`/`EVIDENCE_REGISTRY.md`/`README.md`); broader permitted multilingual corpora remain queued for the language track.
  - `gauntlet/v3/` on `anra-hexcore` remains at `ca1ceb43` (vs `fedaea5f` on `origin/palantiri`), kept unmutated by scope.
