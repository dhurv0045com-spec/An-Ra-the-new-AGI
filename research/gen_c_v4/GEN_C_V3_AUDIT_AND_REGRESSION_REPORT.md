# PROJECT AN-RA — Generation C-V3 Critical Audit & Complete Regression Reconstruction Report

**Audit Date:** 2026-12-07  
**Audited Repository:** `dhurv0045com-spec/An-Ra-the-new-AGI`  
**Verified Remote Branch HEADs at Audit Start:**
- `anra-hexcore`: `fd35efd9967cdab18aa41ddd3e17732d73617a6d`
- `neon/hexcore-grand-discovery`: `ca6f9f63d4eeedea0baa244336f910b2b5e74dc2`
- `Elendril`: `c1626853dcb208c3e2387b31c1dad5709f5dae54` (X7B Session 1 Kaggle 2xT4 report + 319-job ledger)
- `hitchhiker`: `f101d7f42101b5403a3156a4de7de97273f5ed4a` (Y8B scaling reconstruction & frozen memory audit)
- `palantiri`: `576322e95c9d8452fb7e90bc0887cb7c57527dcf` (FP16 AST audit, MultiTurnBellmanKernelEvaluator, split-disjointness gate)

---

## 1. Executive Summary of the Gen C-V3 Critical Audit

Generation C-V3 (`fd35efd`) produced 240 specialized numerical runs (`N07`: 40, `N08`: 60, `N09`: 140), three exact rational theorems (Theorems 28–30 with counterexamples CE-31–CE-33), two new opt-in PyTorch classes (`DecoupledCompetenceRouter`, `GSNPExpandableDSRLayer`), and Registry `v1.1`.

However, an independent forensic audit reveals **two categories of serious gaps** that must be corrected before claiming production or general neural readiness:

1. **Historical Production Regression in `5c2dfb20d7365868da8363860deaa4e059d07176` (`anra-hexcore`):**
   A workspace-overwrite push accidentally deleted **185 lines** across `anra/core/hexcore_state.py`, `anra_brain.py`, and `tests/test_hexcore_integration.py` (relative to parent `7b6579e0`), silently removing 8 previously qualified production capabilities and breaking `CausalTransformerV2(hexcore_variant="arct")` KV-caching and `test_p0_memoryless_dsr_layer_and_activity_gated_wd`.
2. **Production Lifecycle & Scientific Scope Defects in Gen C-V3 (`fd35efd`):**
   - `GSNPExpandableDSRLayer` (`N09`) suffered from **four production lifecycle defects**: (a) global hidden L2 normalization denominator shift upon expansion (not truly function-preserving even when `new_w2 = 0`), (b) replaced `nn.Parameter` objects without migrating optimizer state, (c) stored adaptation state (`prior_sketches`, `expanded_blocks`, `_w1_snap`, `_w2_snap`) in Python lists/attributes absent from `state_dict()`, and (d) quadratic $O(d^2)$ full Cholesky sketch storage only.
   - `DecoupledCompetenceRouter` (`N07`) was only tested on engineered task-distinguishing router features with one-hot retrieval inputs, lacked ablation switches / Palantiri telemetry / active shortcut-query hooks, and did not yet clarify target-label supervision vs route-label absence.
   - `N08` (`TrajSup-CDCE`) existed only as a JS prototype with explicit transition matrices — no opt-in PyTorch module (`AdaptiveFiberCDCE`), no matched-information-budget comparison vs sparse/active queries, and no raw/unordered/symbolic progression or strong non-MLP baselines.
   - `tests/test_gen_c_v3_pure.py` verified JSON artifacts and AST method presence only — zero executable PyTorch forward/backward/gradient/serialization/optimizer-migration/parity tests.
   - `RESEARCH_KNOWLEDGE_REGISTRY.md/.json` mixed primary and supporting epistemic statuses in flat lists and labeled `D13`/`D14` as `READY_OPT_IN` without separating mathematical witness vs prototype vs PyTorch parity vs GPU replication readiness.

---

## 2. Forensic Regression Ledger (`5c2dfb20` vs `7b6579e0` & Gen C-V3 Production Bugs)

| Regression ID | Origin Commit | Affected File & Symbol | Root Cause | Impact | Gen C-V4 Semantic Repair & Verification |
|---|---|---|---|---|---|
| **REG-01** | `5c2dfb20` | `anra/core/hexcore_state.py` `StinespringCPTPStateBlock.forward` | Reverted `eta = inject[:, t]` (`[B,1,1,1]`) back to `eta = inject[:, t, 0]` (`[B,1,1]`) | Runtime shape crash when `B != 1` and `B != H`; silent batch/head broadcast corruption when `B == H` | Restored `eta = inject[:, t]` (`[B, 1, 1, 1]`); verified across `B=1, 2, 4` and `H=2, 4` in runtime test suite |
| **REG-02** | `5c2dfb20` | `anra/core/hexcore_state.py` `DualFiberStateBlock._project_col_simplex` | Deleted exact Euclidean $\Delta_1$ column simplex projector | Broke Theorem 27 mass-preserving $\Delta_1$ projection for `ARCTStateBlock` | Restored `_project_col_simplex` alongside `_project_col_delta_plus` and `_project_col_l1_ball` |
| **REG-03** | `5c2dfb20` | `anra/core/hexcore_state.py` `ARCTStateBlock.__init__`, `forward`, `aux_loss`, `retract_ops_`, `canonicalize_pgc` | Workspace sync overwrote Theorem 27 kwargs (`mass_preserving`, `allow_skip_slot`, `route_tau`, `reset_tau`, `token_embed`, `inertia_weight`) | Broke all Theorem 27 / CE-27 / Corollary 27A call sites and reverted default `ops` from $\Delta_1$ to sub-stochastic $\Delta_+$ | Semantically reconstructed `ARCTStateBlock` supporting BOTH Theorem 27 (`mass_preserving=True, allow_skip_slot=False, token_embed=...`) AND C4-01 (`disable_state_transport=...`) simultaneously |
| **REG-04** | `5c2dfb20` | `anra/core/hexcore_state.py` `ARCTStateBlock` cache methods | Deleted `enable_state_cache`, `disable_state_cache`, `clear_state_cache` | `CausalTransformerV2(hexcore_variant="arct").enable_kv_cache()` crashed with `AttributeError` | Restored all three compatibility aliases delegating to `enable_cache`/`disable_cache`/`reset_cache` |
| **REG-05** | `5c2dfb20` | `anra_brain.py` `CausalTransformerV2` | Deleted `hexcore_isolate_lm_head`, `token_embed` propagation in `get_hidden_states`/`run_all_layers`, and `apply_norm` LM isolation | Destroyed exact zero LM-loss gradient leakage onto AR-CT `ops` (Theorem 21/27) and token-anchored routing | Restored `hexcore_isolate_lm_head` (default `False`), `token_embed` forwarding (both checkpointed & uncheckpointed), `apply_norm`, and `model_config()` entry; preserved `use_hexcore=False` default |
| **REG-06** | `5c2dfb20` | `anra/core/hexcore_state.py` `MemorylessDSRLayer.consolidate_subspace` | Reverted normalized hidden direction `h_dir = h_batch / ||h_batch||` back to raw `h_batch`, and loosened `energy_ratio` `0.005 -> 0.08` | `Q2` protected unnormalized hidden directions mismatched with the normalized readout `W2 @ (h / ||h||)` | Restored exact normalized readout-feature consolidation (`h_dir`) and tightened defaults `energy_ratio=0.005, abs_floor=0.005` |
| **REG-07** | `5c2dfb20` | `tests/test_hexcore_integration.py` | Deleted `test_theorem27_qios_arct_delta1_token_anchored_and_lm_isolation()`, deleted `import torch.nn.functional as F` in `test_p0_memoryless_dsr_layer_and_activity_gated_wd`, lowered Sinkhorn iters `60 -> 12` | `NameError: F` crashed P0 integration test; Theorem 27 regressions went undetected | Restored `F` import, Sinkhorn `iters=60` + deterministic seed, full Theorem 27 integration test, and AR-CT KV-cache test |
| **DEF-13 (New)** | `fd35efd` | `anra/core/hexcore_state.py` `GSNPExpandableDSRLayer.forward` / `check_rank_saturation_and_expand` | Global L2 normalization `h / ||[h_old, h_new]||` shifted denominator immediately upon expansion even with `new_w2 = 0` | Output drift `||f_after(x) - f_before(x)|| > 0` on old inputs immediately after expansion (Theorem 31 / CE-34) | Replaced global normalization with **Blockwise-Normalized Residual Readout** (`block_ranges`): exact `0.000000` output drift on all inputs upon expansion; `Q2` consolidated on exact readout feature vector `u(x)` |
| **DEF-14 (New)** | `fd35efd` | `anra/core/hexcore_state.py` `GSNPExpandableDSRLayer` | Replaced `nn.Parameter(w1/w2)` in-place without migrating optimizer parameter groups or moment tensors | Existing AdamW/SGD/Muon optimizers kept stale references, leaving newly expanded neurons untrained | Implemented `migrate_optimizer_state(optimizer, old_w1, old_w2)` supporting AdamW, SGD, and HexCoreMuon across repeated expansions |
| **DEF-15 (New)** | `fd35efd` | `anra/core/hexcore_state.py` `GSNPExpandableDSRLayer` | Stored `prior_sketches`, `expanded_blocks`, `_w1_snap`, `_w2_snap`, `block_ranges` in Python attributes outside `state_dict()` | `torch.save`/`load_state_dict` lost all adaptation state and crashed on mismatched dynamic widths | Implemented versioned `get_extra_state()`/`set_extra_state()` + `export_adaptation_state()`/`load_adaptation_state()`/`from_adaptation_state()` with dynamic parameter/buffer resizing and device/dtype safety |

---

## 3. Cross-Branch Provenance Audit (Latest Remote HEADs)

1. **`Elendril` (`c162685`, X7B Session 1):** Confirmed `belief-ce` S20 matches specialized margin objectives (`64/64` familiar, `12/20` mid, `8/32` novel priors across seeds `7, 19, 41`), while zero-shot transfer on the 10-family diagnostic ladder (`DIAG`) sits at `0.00%–0.78%` (`3/384` on `novel-op-induction`, `0/384` on the other 9 families) — proving that a strong relational backbone still needs **explicit reusable operator acquisition (N08) + decoupled routing (N07)** to generalize to novel operators.
2. **`hitchhiker` (`f101d7f`, Y8B):** Confirmed frozen Y8 retrieval scores `384/384` on clean 32-slot reads and single-key overwrites across seeds `7, 19, 41`, drops to `221/384` on conflicting duplicate appends, and `0/384` on queried-key erasure because the readout always forces an entity prediction. This directly motivates combining Hitchhiker's structured key-value executor with **N07 competence routing** and **N04 verifier/absence abstention**.
3. **`palantiri` (`576322e`):** Confirmed latest FP16 AST audit hardening (`autocast(enabled=False)`), `MultiTurnBellmanKernelEvaluator`, split-disjointness pre-launch gate, and compacted weights-only checkpoint verification — integrated into Gen C-V4's Kaggle notebook custody and confirmation isolation design.
4. **Historical Gen B Codex E-Graft (`7b6579e0`):** `e_x6_arms.csv` confirmed the single-seed positive result (`Elendril R-Ref 53.69%` -> `Elendril + AR-CT 58.52%`, vs Dense `46.02%` and Sham `45.45%`). Gen C-V4 Campaign C schedules the **faithful multi-seed replication** (3–5 seeds, exact R-Ref parent, matched dense & sham controls, sealed post-cohort confirmation) plus N07/N08/N09 upgrades on top of the reproduced parent.
