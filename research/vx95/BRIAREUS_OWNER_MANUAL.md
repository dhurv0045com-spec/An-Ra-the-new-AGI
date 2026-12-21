# ELENDIL VX9.5 · Build Briareus — Owner Manual

**Branch:** `Elendril` | **Baseline preserved:** `a42fbf14c2e917b1594cd48d59be3699b6460832` | **Protocol:** `ELENDIL-VX9.5-BRIAREUS-v1`  
**Status:** `implemented` · `CPU-verified` · **GPU pilot pending owner launch** · No V10 promotion without independent results.

---

## Page 1 · Start Here (Executive Summary)

- **What we built:** **Briareus** (`experiments/vx95/`), a single loadable, reproducible learner covering `R0` (reference anchors), `R1` (shared execution), `R2` (relational execution), `R3` (rule induction on mod-7 + novel non-affine mod-11), `R4` (protected continual memory `A→B` and `B→A`), `R5` (integrated candidate with joint vs staged training, ablations, and interaction cells), and **`Briareus-DG`** (Open Invention: task-ID-free JSD disagreement-gated dual-path protection & abstention).
- **What it inherited:** Verified mechanisms across `Elendril` (`v5_model/core.py`, `P-Ref+`, `R-Ref`, `X4 P1-OpBank`, `X9-Triplet`, `HexCoreMuonV3`, `V9.3 Byte Value`, `V9.4` shared 1-step transition), `hitchhiker` (`Avendi Y10` register endpoint), `anra-hexcore` (`LowRankSubspaceDSR` / `Magneto` contractive bank), `gauntlet` (`gauntlet-v95-1.0.0`), and `palantiri` (`anra_v5.planthir.v95_campaign`). See [`EVIDENCE_LEDGER.md`](EVIDENCE_LEDGER.md), [`COVERAGE_AND_UNRESOLVED.md`](COVERAGE_AND_UNRESOLVED.md), and [`LINEAGE_MAP.md`](LINEAGE_MAP.md).
- **How it computes:** Raw bytes/initial registers → `P-Ref+` evidence & copy path → optional `R-Ref` directed messages → optional demo-inferred contractive operator bank → learned soft `(dst, src, op)` selector → coupled local + shared 1-step register update → optional **`Briareus-DG`** JSD gate → answer logits, calibrated `ABSTAIN` logit, and 4-way decision logits. Zero task ID and zero gold labels enter inference.
- **Why this arrangement exists:** Each past campaign failed at a specific boundary (see §2): dropped wrapper modules (`Utility`), routing drift/interference (`V9.4` regret `+5.34¢` S20 / `+30.92¢` S50), fixed-length layout collapse (`BILLION` `369/384 @12` vs `0/384 @8`), overlap memorization (`A13`), or excluded candidates (`demo_pointer` barred from original V9.5 scale whitelist). Briareus tests each repair alongside its cheapest falsifier.
- **What would defeat it:** Edge-permuted `R2` matching `r2_rel_pre`; shuffled/unpaired `R3` matching clean; `r1_terminal_ctrl` matching `r1_shared`; `fixed_mix`/`conf_only`/`shuffled`/`dense_ctrl` matching `dg_gated`; any seed violating the **2¢ decision regret guard** or **2pp retention guard**; or any single-component ablation matching `r5_integrated_joint`.
- **Where results go next:** Imported via `experiments/vx95/importer.py`, independently cold-rescored by `gauntlet.v95`, and routed openly by `experiments/vx95/selection.py` (`historical`, `pointer`, `briareus`, and `invention` compete equally; zero confirmation-split leakage).
- **What the owner should run first:** Run **`ELENDRIL_VX95_WAVE1_AUDIT_AND_ANCHORS_KAGGLE_T4X2.ipynb`** with `PILOT_ONLY = True` (2-job hardware pilot, safe 480-min default cap) to measure real T4 step time, VRAM, eval overhead, and checkpoint I/O before unlocking full waves. *(Legacy `ELENDRIL_V95_*.ipynb` launchers remain untouched and reproducible.)*

---

## 1. Pre-Coding & Post-Trace Design Review (`X9-Metacog -> Utility`)

**Verified defect (CPU-verified in [`EXECUTION_SURVIVAL_AUDIT.json`](EXECUTION_SURVIVAL_AUDIT.json)):**
Tracing `experiments/v94/scaling.py:build` → `build_x9_model("X9-Metacog", scale="tiny", seed=7)` → `experiments/v91/model.py:Utility(core, mode)` proved that `Utility.__init__` retains **`self.core = base.core` ONLY**:
- **23,438 / 77,774 parameters (30.14%) silently excluded** across **13 wrapper modules**: `_x7_evidence`, `_x7_evidence_gate`, `base_proj`, `copy_gate`, `ctx_proj`, `executor`, `lm_bias`, `metacog`, `ptr_dec_q`, `ptr_k`, `router_v5`, `uncert_head`, `uncert_to_ctx`.
- Furthermore, even when `complete_wrapper` actively runs `router_v5` and `executor`, **8 trainable parameters receive zero gradient** (`base.router_v5.gate_net.{0,1}.{weight,bias}` and `base.metacog.stopping.net.{0,2}.{weight,bias}`), directly explaining why `router_v5` alpha stayed stuck near `0.503` in X9A!

**Optimizer identity verified strictly from code (never inferred from router names):**
- `AdamW` (PyTorch) — `Elendril` `experiments/x9/objectives.py`
- `HexCoreMuonV2` (PyTorch) — `Elendril` `experiments/x8/hexcore.py`
- `HexCoreMuonV3` (PyTorch) — `Elendril` `experiments/x9/donors.py` (Weyl refresh=24, hybrid fallback)
- `HexCoreMuonV4` — **pure-Python reference only** on `anra-hexcore` (`a509ab60`) `research/gen_c_v10_nextgen/hexcore_muon_v4.py` (not a `torch.optim.Optimizer`)
- `HexCoreMuonV5` — **not found** in Python source on any scanned branch

---

## 2. Worked Example Trace (Input → State Updates → Answer or Abstain)

Example episode: `r3_novel_nonaffine_mod11` (`f(x) = (2x² + 1x + 3) mod 11`, unseen query `x = 5`, true answer `y = (50 + 5 + 3) mod 11 = 3`).

| Stage | Operation / Tensor | Value / Shape | Label |
|---|---|---|---|
| 1. Input | Initial slot register `initial`, syntax `raw_tokens`, demos `[(1,6), (2,2), (3,1)]` | `[1, 1]`, `[1, K, 2]` | **SUPPLIED** (public view only; `private_coeff` stripped) |
| 2. Evidence & Copy | `slots = value_emb(initial) + gate * evidence_copy_proj(slots)` | `[1, S, W]` | **LEARNED** |
| 3. Relational (R2/R5) | Directed message passing over `adj[dst, src]` before routing | `[1, S, W]` | **LEARNED** (ablated by `r2_rel_permuted`) |
| 4. Demo Bank (R3/R5) | Centered displacements `(x-x₀, y-y₀) mod 11` → `ContractiveBank` | `[1, 11, 11]` row-stochastic | **LEARNED** (zero modular inverse or solver) |
| 5. Routing (R1–R5) | GRU encodes syntax/context → soft `(dst_w, src_w, op_w)` | `[1, S]`, `[1, S]`, `[1, 4]` | **LEARNED** (oracle `r1_supplied_anchor` = **DIAGNOSTIC**) |
| 6. 1-Step Update | Local path `read @ op_mat` + Shared path `shared_update(dst,src,op)` | `local_logits`, `shared_logits` `[1, S, M]` | **LEARNED** |
| 7. Briareus-DG Gate | `D_JS(p_local ‖ p_shared)` + entropies + margins → `(mix_local, abstain_logit)` | scalar `[1]` | **LEARNED** (zero task ID, zero gold labels) |
| 8. Output | Blended logits → argmax answer (or `ABSTAIN` if `sigmoid(abstain_logit) ≥ 0.5`) | `"3"` or `"ABSTAIN"` | **PUBLIC PREDICTION** |
| 9. Cold Judge | `gauntlet.v95.cold_rescore_bundle` independently checks digest + exact oracle | `PASS` / `FAIL` | **DIAGNOSTIC** (separate cold process) |

---

## 3. Arrangement Diagrams & Registered Predictions

```mermaid
flowchart LR
    X["Raw Input + Demos"] --> E["P-Ref+ Evidence/Copy"]
    E --> R2["R2: Directed Rel Msgs (pre-route)"]
    R2 --> RT["Soft (dst, src, op) Router"]
    X --> D["R3: Centered Contractive Op Bank"]
    D --> LOC["Local Transition Path"]
    RT --> LOC
    RT --> SHR["Shared Neural Update"]
    LOC --> DG["Briareus-DG: JSD Gate (no task ID)"]
    SHR --> DG
    DG --> OUT["Answer / ABSTAIN / Decision"]
    SHR -. "DSR-N09 / CSB-GSNP" .-> MEM["R4 Protected Subspace"]
```

- **Briareus R1:** Moves beyond terminal prediction by iterating a shared 1-step register update. Beats `r1_terminal_ctrl` if iterative reuse helps once routing must be learned.
- **Briareus R2:** Moves `R-Ref` directed relational messages ahead of the `R1` register selector. Executor, loss, examples, and optimizer remain fixed. We predict fewer source-selection errors on unseen bindings. If `r2_rel_permuted` or `r2_rel_dense` preserves the gain, extra capacity — not relational structure — explains it.
- **Briareus R3:** Infers the operation map from demonstrations on both mod-7 and genuinely novel non-affine mod-11 families, crossing encoders (`direct`/`raw_pair`/`diff`/`center`/`hexcore`) with `supplied`/`learned` routes. `r3_pointer` is explicitly admitted to open scaling.
- **Briareus R4:** Tests `A→B` and `B→A` crossing `{none, DSR-N09, CSB-GSNP}` × `{noreplay, primreplay}` plus target ablations (`op_bank`, `router`, `shared_proj`). Probes `B+0/+2/+4/+8/+16/+32/final`.
- **Open Invention (`Briareus-DG`):** Uses inference-time Jensen-Shannon divergence `D_JS(p_local ‖ p_shared)` (zero task ID) to gate mixing, trigger calibrated abstention, and modulate EMA plasticity against `fixed_mix`, `conf_only`, `shuffled`, and `dense_ctrl`.

---

## 4. Failure-to-Next-Test Decision Table

| Observed Outcome | Classification | Exact Next Discriminating Experiment |
|---|---|---|
| `r2_rel_permuted` ≈ `r2_rel_pre` | `UNSUPPORTED_HYPOTHESIS` | Test whether parameter count explains gain; drop relational routing overhead |
| `r3_center_shuffled` ≈ `r3_center_supplied` | `MEASUREMENT_FAILURE` | Model ignored demos; audit demo-to-query binding and label balance |
| `r4_*` beats `none` on accuracy but any seed `regret > +2¢` | `REGRESSION` | Hold promotion; run R4 target-scope ablation + decision rehearsal isolation |
| `dg_gated` ≈ `dg_conf_only` or `dg_fixed_mix` | `UNSUPPORTED_HYPOTHESIS` | JSD adds nothing over confidence/fixed mixing; keep simpler control |
| Cold rescore `digest_verified == False` | `MEASUREMENT_FAILURE` | Reject archive immediately; inspect worker serialization before scoring |
| `r5_integrated_joint` < `r5_no_mem` or negative interaction `I < 0` | `REGRESSION` | Localize antagonistic pair via `r5_pair_rel_only` / `r5_pair_mem_only` / `r5_pair_neither` |

---

## 5. One-Page Kaggle Session Plan (8h Safe Default, Dual T4, Resumable)

*All runtime figures below are **pre-pilot planning ranges** until measured on target T4×2 hardware with `PILOT_ONLY = True`.*

| Wave / Notebook | Required Inputs | Jobs (Full) | Lane Packing | Est. T4×2 Range (min) | Safe Cap / Reserve | Output Bundles | Next Gate |
|---|---|---:|---|---:|---:|---|---|
| **Wave 1:** `ELENDRIL_VX95_WAVE1_AUDIT_AND_ANCHORS_KAGGLE_T4X2.ipynb` | None (fresh start) | 57 (S9) | LPT 2×T4 | 180–360 (1 sess) | 480 / 25m | `_RESUME.zip`, `_ANALYSIS.zip` | Audit + R0 anchors + `byte_plain_low` |
| **Wave 2:** `ELENDRIL_VX95_WAVE2_BRIAREUS_CORE_KAGGLE_T4X2.ipynb` | None (fresh start) | 75 (S9) | LPT 2×T4 | 240–460 (1–2 sess) | 480 / 25m | `_RESUME.zip`, `_ANALYSIS.zip` | R1/R2/R3 screen (`selection.py`) |
| **Wave 3:** `ELENDRIL_VX95_WAVE3_MEMORY_AND_INVENTION_KAGGLE_T4X2.ipynb` | None (fresh start) | 66 (S20) | LPT 2×T4 | 420–860 (2–3 sess) | 480 / 25m | `_RESUME.zip`, `_ANALYSIS.zip` | R4 + `Briareus-DG` screen |
| **Wave 4:** `ELENDRIL_VX95_WAVE4_INTEGRATION_AND_REPLICATION_KAGGLE_T4X2.ipynb` | Waves 1–3 `_ANALYSIS.zip` + `PRIOR_SELECTION.json` | 50 (S20, 5 seeds) | LPT 2×T4 | 360–720 (2 sess) | 480 / 25m | `_RESUME.zip`, `_ANALYSIS.zip` | Open qualification to Wave 5 |
| **Wave 5:** `ELENDRIL_VX95_WAVE5_OPEN_SCALE_AND_CONFIRM_KAGGLE_T4X2.ipynb` | Wave 4 `_ANALYSIS.zip` + `PRIOR_SELECTION.json` | 15 (S50, dynamic) | LPT 2×T4 | 300–600 (1–2 sess) | 480 / 25m | `_RESUME.zip`, `_ANALYSIS.zip` | Independent cold confirmation |

- **Total amended registry:** **263 jobs** across 5 waves (mapped cleanly from all **264** original `research/v95/registry.json` fits in [`OLD_TO_NEW_REGISTRY_MAP.json`](OLD_TO_NEW_REGISTRY_MAP.json)). Zero fresh legacy S50 `BILLION` reruns.
- **Resume:** Attach previous `_RESUME.zip` as Kaggle input and run again — restores model, optimizer, scheduler, RNG, cursor, and data identity via Palantiri V9.5.
- **Export-only:** Set `EXPORT_ONLY = True` to package and verify existing outputs with **zero training calls**.
- **Explicit hold point:** No automatic crossing into Wave 4 or Wave 5; requires owner review of `_ANALYSIS.zip` + `PRIOR_SELECTION.json`.

---

## 6. Three Self-Audit Proofs (Tested on CPU)

1. **Can a strong result from a historical branch or invention actually change what runs next?**  
   **YES** — proven by `test_selection_historical_winner_advances`, `test_selection_new_invention_winner_advances`, and `test_selection_tie_resolved_by_cost` in `tests/test_vx95_selection.py`. Confirmation leakage is blocked fail-closed by `test_selection_blocks_confirmation_data_leakage`.
2. **Would a broken component, wrong answer, or corrupt checkpoint be detected?**  
   **YES** — proven by `test_execution_survival_audit_detects_silent_exclusion_and_verifies_variants` (flags all 13 dropped modules + 8 zero-grad params), `test_deliberately_wrong_answer_fails_gauntlet_cold_rescore`, `test_corrupt_and_mismatched_checkpoint_fails_closed`, and nonzero-grad + save/reload checks across **every single recipe** in `tests/test_vx95_briareus_models.py`.
3. **Does a negative result tell us what to build next?**  
   **YES** — proven by `test_selection_nobody_passes_returns_diagnosis_and_next_test`, which returns `NO_CANDIDATE_QUALIFIED`, isolates `decision_regret_spillover` (when a single seed violates the 2¢ guard), and emits the exact next discriminating experiment.
