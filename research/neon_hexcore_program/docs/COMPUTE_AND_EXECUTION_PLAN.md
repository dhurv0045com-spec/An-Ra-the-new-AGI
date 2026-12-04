# Generation C Compute Budgets, Exact Parameter Receipts & 4-Notebook Kaggle 2×T4 Plan

All local timings and model footprints below were **measured directly** during CPU qualification ([nb1_quick.json](file:///C:/Users/ankit/.gemini/antigravity/worktrees/An-Ra-the-new-AGI-2/anra_hexcore/research/neon_hexcore_program/results/local_qualification/nb1_quick.json)–[nb4_quick.json](file:///C:/Users/ankit/.gemini/antigravity/worktrees/An-Ra-the-new-AGI-2/anra_hexcore/research/neon_hexcore_program/results/local_qualification/nb4_quick.json)). Dual-T4 GPU runtimes are budgeted targets bounded by hard wall-clock cutoffs and checkpoint resumption.

---

## 1. Exact Model Scales (`NeonCDCEModel`, measured via `parameter_receipt`)

| Scale Spec | Width / Layers / Heads | Total Params | Trainable Params | FP32 Params (MB) | Est. FP32 AdamW State (MB) | Measured CPU `--mode quick` Wall Time |
|---|---|---:|---:|---:|---:|---:|
| `micro` | `96 / 2L / 4H` | `325,678` | `325,678` | `1.242` | `3.727` | `1.52 s` (10 steps) |
| `S3` | `256 / 4L / 8H` | `3,520,262` | `3,520,262` | `13.429` | `40.286` | Pending GPU (`NB3`) |
| `S9` | `384 / 6L / 8H` | `11,300,958` | `11,300,958` | `43.110` | `129.329` | Pending GPU (`NB3`) |
| `S20` | `512 / 6L / 8H` | `20,131,310` | `20,131,310` | `76.795` | `230.385` | Pending GPU (`NB3`, `NB4`) |

*(Baseline `micro` `baseline_rope`: `253,700`; `pointer_rope`: `263,013`; `qios_v2`: `270,125`; `hitchhiker_hexcore`: `243,726`; `graft_cdce`: `334,731`.)*

---

## 2. Four Standalone, Source-Pinned (< 1 MB) Kaggle 2×T4 Notebooks

Each notebook is built via [build_notebooks.py](file:///C:/Users/ankit/.gemini/antigravity/worktrees/An-Ra-the-new-AGI-2/anra_hexcore/research/neon_hexcore_program/build_notebooks.py), verified offline via [verify_notebooks.py](file:///C:/Users/ankit/.gemini/antigravity/worktrees/An-Ra-the-new-AGI-2/anra_hexcore/research/neon_hexcore_program/verify_notebooks.py), enforces fail-fast GPU detection in `MODE = 'full'`, logs unbuffered progress (`-u`), and mirrors outputs inside `try / except BaseException (CRASH_RECEIPT.json) / finally`:

| Notebook | Module | Dependencies | Intended Accelerator & Target Budget | Core Scientific Deliverables |
|---|---|---|---|---|
| **NB1** (`NB1_HEXCORE_MECHANISM_RECONSTRUCTION.ipynb`) | `exp_nb1_mechanisms` | None (Standalone) | GPU T4 (`MODE='full'`, ~20–40 min) | Exact theorems (`CE-1..29`), 8-geometry 4-regime bakeoff, `HexCoreMuonV2` vs Gen-B buggy cap, SQFL/Koopman, Procrustes SG-RBA (`CE-24`), 10-seed Point-7 basin sweep |
| **NB2** (`NB2_INTERACTIONS_RETENTION_METACOG.ipynb`) | `exp_nb2_interactions` | None (Standalone) | GPU T4 (`MODE='full'`, ~20–40 min) | Arch×Optimizer interaction grid, competent-parent continual DSR (`dsr_v2` vs `low_rank_dsr` vs EWC/Replay/LoRA across orthogonal & correlated regimes), `VerifierResidualStoppingController` vs `PureInternal` |
| **NB3** (`NB3_COMPLETE_ARCHITECTURES_S3_S9_S20.ipynb`) | `exp_nb3_architectures` | None (Standalone) | **GPU T4 x2** (`BUDGET_MINUTES=420`, ~3–7 h) | All 5 architectures × `{S3, S9, S20}` × `{7, 19}` on `HEX-V3` 4-view (`L=1..3 -> OOD L=8,16,32`) with concurrent 2-GPU wave dispatch, checkpoint resume, process funnel, auto failure-recovery diagnostics, and `S20` cosine-vs-dot Y8 probe |
| **NB4** (`NB4_ELENDRIL_GRAFT_AND_SEALED_CONFIRMATION.ipynb`) | `exp_nb4_graft_and_confirm` | None (Standalone) | GPU T4 (`MODE='full'`, ~1–2 h) | 3-seed (`7, 19, 41`) `S20` `parent` vs `graft_cdce` vs `dense_ctrl` vs `sham_ctrl` with `activity_certificate()`, frozen `disable_donor`/`disable_pointer` causal suite, exact McNemar + Bootstrap + Holm-Bonferroni, and sealed `ConfirmLock` before untouched confirm evaluation |

### Local CPU Qualification Summary (`nb1..nb4 --mode quick`)
- `nb1_quick.json`: `9.30 s`
- `nb2_quick.json`: `10.27 s`
- `nb3_quick.json`: `24.88 s`
- `nb4_quick.json`: `11.59 s`
- Total full local CPU mechanistic qualification: **`56.04 s`** across all 4 suites (`+ 8.71 s` for all 26 pytest unit/shield/oracle tests).
