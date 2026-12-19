# Generation C Compute Budgets, V1 GPU Run Record & Upgraded 2×T4 Campaign Plan

All local timings and model footprints below were measured directly; **V1 T4 GPU NB1 run (`126.54s`)** is archived at [nb1_full_v1_run.json](file:///C:/Users/ankit/.gemini/antigravity/worktrees/An-Ra-the-new-AGI-2/anra_hexcore/research/neon_hexcore_program/results/kaggle_gpu_v1/nb1_full_v1_run.json).

---

## 1. Observed V1 Kaggle T4 GPU Run (`nb1_full_v1_run.json`, `126.54s`)

Running `NB1 (v1)` on a Kaggle T4 GPU immediately delivered two concrete findings:
1. **Optimizer Fix Confirmed on Real GPU:** With healthy `step1_loss = 5.6437`:
   - `certified_v2`: **`val_acc = 0.9375` (`93.75%`), `val_loss = 0.2108`**
   - `muon_v2`: **`val_acc = 0.9375` (`93.75%`), `val_loss = 0.2112`**
   - `adamw`: `val_acc = 0.8125`, `val_loss = 0.4899`
   - `genb_buggy_certified` (exact Gen-B bug reproduction): `val_acc = 0.7188`, `val_loss = 3.2980`
2. **Two V1 Gaps Fixed in V2 (Present Release):**
   - `benchmark_audit` caught `train_dev: 2` canonical overlap on `dyck_stack` at `worlds_per_cell=6` (fixed in [identifiable_worlds.py](file:///C:/Users/ankit/.gemini/antigravity/worktrees/An-Ra-the-new-AGI-2/anra_hexcore/research/neon_hexcore_program/benchmarks/identifiable_worlds.py) via randomized per-world `dyck_stack` ops + `seen_sigs` deduplication + disjoint `SPLIT_WORLD_RANGES`).
   - V1 `MODE = 'full'` budgets (`120–300` steps) finished in ~2 minutes on T4 without streaming fresh procedural worlds. V2 upgrades `MODE = 'full'` across all 4 notebooks to converged multi-seed, fresh-streaming (`stream_execution_batch`) 2×T4 campaigns.

---

## 2. Exact Model Scales (`NeonCDCEModel`)

| Scale Spec | Width / Layers / Heads | Total Params | FP32 Params (MB) | Est. FP32 AdamW State (MB) |
|---|---|---:|---:|---:|
| `micro` | `96 / 2L / 4H` | `325,678` | `1.242` | `3.727` |
| `S3` | `256 / 4L / 8H` | `3,520,262` | `13.429` | `40.286` |
| `S9` | `384 / 6L / 8H` | `11,300,958` | `43.110` | `129.329` |
| `S20` | `512 / 6L / 8H` | `20,131,310` | `76.795` | `230.385` |

---

## 3. Upgraded V2 Four-Notebook Dual-T4 GPU Plan (`< 1 MB` Each, Completely Standalone)

| Notebook | `MODE='full'` Scope & Convergence Budget | Expected 2×T4 Runtime |
|---|---|---|
| **NB1** (`NB1_HEXCORE_MECHANISM_RECONSTRUCTION.ipynb`) | `audit_benchmark_integrity(worlds_per_cell=8)`; **5-seed × 2-dim × 5-regime × 600-step** 8-geometry bakeoff; **3-seed × 600-step** optimizer sweep across `micro` & `S3` (`lr ∈ {3e-4, 1e-3, 3e-3}`); noisy Procrustes SG-RBA (`0..0.10`), 3-seed Koopman `600`-step; **10-seed × 4-arm × 2-arch × 800-step** Point-7 `L=2 / L=10` basin probe | ~25–45 min |
| **NB2** (`NB2_INTERACTIONS_RETENTION_METACOG.ipynb`) | **3-seed × 4-task (`600` dormant steps) × 3-regime** DSR vs EWC/Replay/LoRA; **5-seed × 3-regime × 600-step** metacognitive stopping (`N04` vs `PureInternal`) + `CE-19` bisection `L=8..64`; **3-seed × 800-step** streaming Arch×Opt matrix + **`2^3` CDCE factorial** (`cosine × polar × non_diluted`) | ~30–60 min |
| **NB3** (`NB3_COMPLETE_ARCHITECTURES_S3_S9_S20.ipynb`) | **Dual-T4 parallel streaming** (`stream_execution_batch`): `S3` (5 arch × 3 seeds × **1,600** updates), `S9` (4 arch × 2 seeds × **1,200** updates), `S20` (4 arch × 2 seeds × **1,000** updates) on OOD `L=4,8,16` 4-view families + `S3`/`S20` Y8 Cosine-vs-Dot (`1,000` updates + frozen swap) | ~3–6 hours |
| **NB4** (`NB4_ELENDRIL_GRAFT_AND_SEALED_CONFIRMATION.ipynb`) | **Dual-T4 parallel streaming**: `S20` (`~20M`) across **3 seeds (`7,19,41`) × 4 arms (`parent, graft_cdce, dense_ctrl, sham_ctrl`) × 1,500 updates**, 32 dev + 32 untouched confirm 4-view families (`L=4,8,16`), frozen causal observatory, McNemar + Bootstrap + Holm-Bonferroni, `ConfirmLock` | ~2–4 hours |
