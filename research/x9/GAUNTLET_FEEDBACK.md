# GAUNTLET_FEEDBACK — V8-X9A (`gauntlet v2.0.0` + `2.0.0-hx13`)

**Target Branch:** `Elendril`  
**GAUNTLET Version:** `2.0.0` (`61` registered permanent testers, `9` rating profiles)  
**X9A Extension Version:** `HEXCORE_GAUNTLET_EXT_VERSION = "2.0.0-hx13"` (`experiments/x9/hx_pack.py`)  
**Pinned X9A Code Commit (`CODE_SHA`):** `a248bc73ed273de18446b3fe5d6ce34b48c95d04`

---

## 1. How GAUNTLET v2.0.0 Was Used in X9A

1. **Native `SubjectAdapter` (`experiments/x9/gauntlet_adapter.py`):**
   - Implemented `X9SubjectAdapter(SubjectAdapter)` exposing `generate_batch`, `score_candidates_logprob`, `forward_logits`, `ablate_mechanism`, `get_mechanism_parameters`, `get_stopping_controller`, and `clone_isolated`.
2. **Lifecycle Qualification & Frozen T2 Evaluation:**
   - Wired `GauntletBridge.qualify_before_training` before training and `GauntletBridge.evaluate_checkpoint(..., stage="final")` after saving `checkpoint.pt`, verifying `weights_mutated == False`, `integrity_gate_passed == True`, and `verified == True` on CPU (`tests/test_x9a_discovery.py`).
3. **Machine-Readable Diagnostic Routing (`G-CORR-1`, `G-CORR-2`):**
   - `worker.py` stores `gauntlet_diagnostics` directly on each job `receipt.json`; `launch_x9a.py` routes `dynamic_gauntlet_routed` jobs through `GauntletBridge.build_job_resolver(X9_PREREGISTERED_CORRECTIVE_RULES)` to patch `architecture`, `objective`, `recipe`, `optimizer`, and `continual_mode` deterministically.
4. **Read-Only Versioned Extension (`experiments/x9/hx_pack.py`):**
   - Implemented `13/13` passing HEXCORE specialist checks (`HX01`–`HX13`) and `7/7` passing X8 defect regression guards (`REG_X8_01`–`REG_X8_14`) using `gauntlet.adapters.base.score_case_prediction(GauntletCase, PredictionOutput)` without modifying core `gauntlet/` scoring.

---

## 2. Concrete Friction Points & Benchmark Blind Spots Identified

1. **Frozen `SubjectManifest` Mutation Ergonomics:**
   - *Observed:* Attaching post-training `checkpoint_path` and `checkpoint_sha256` to an existing `X9SubjectAdapter.manifest` raised `FrozenInstanceError: cannot assign to field 'checkpoint_path'`, requiring full re-instantiation of `eval_adapter` in `worker.py`.
   - *Recommendation:* Add `SubjectAdapter.with_checkpoint(checkpoint_path, checkpoint_sha256, *, subject_kind="checkpoint")` returning a shallow clone with updated frozen `SubjectManifest`.

2. **Late `value_kind` Schema Validation (`anra_v5/planthir/scoring.py:302`):**
   - *Observed:* Constructing `GauntletCase(..., value_kind="int", ...)` succeeded at instantiation time and only failed later deep inside `score_case_prediction` with `ValueError: unsupported value_kind: 'int'` (supported kinds: `exact`, `tokens`, `grid`, `rational_unit`).
   - *Recommendation:* Validate `value_kind` eagerly inside `GauntletCase.__post_init__` so invalid test fixtures fail immediately at construction time.

3. **CPU Runtime Cost of `evaluate_checkpoint(profile="quick", max_tier="T2")`:**
   - *Observed:* Executing full T2 evaluation across `tiny` (`~66K`-param) models took ~45–75 seconds per model on CPU (`tests/test_x9a_discovery.py` took `366.81s` total, dominated by the 4 CPU canary jobs in `test_x9a_registry_and_cpu_canary_end_to_end_custody`). Multiplied across 54 jobs on Kaggle GPU it is manageable, but CPU CI / preflight iteration is slow.
   - *Recommendation:* Expose a documented `"smoke"` / `"canary"` subset profile (still `verified == True` and `weights_mutated == False`) for sub-10-second CPU CI while keeping `"quick"` / `"full"` mandatory for production checkpoints.

4. **Missing Custom Panel Constructor Helper for Domain Extensions:**
   - *Observed:* `external_panel` on `GauntletBridge` requires a `PanelManifest`/panel object with `.panel_id`, so X9A's specialized Mod-13 bijective/coprime-depth, dynamic-memory, and VOI panels had to be evaluated in `worker.py` rather than merged into GAUNTLET's `scorecard` and `rating_profiles`.
   - *Recommendation:* Provide a public `build_external_panel(panel_id, cases)` utility in `gauntlet.protocols.panels` so custom panels receive GAUNTLET's `verify_run` receipt and `rating_profiles` natively.

5. **Native Diagnostic Blind Spots Still Covered Only Externally by `HX01`–`HX13`:**
   - Core GAUNTLET v2.0.0 (`61` testers) verifies T1/T2 integrity, shortcut resistance, causal ablations, stopping, and memory, but still lacks native first-class testers for six HEXCORE Gen C-V5/V6/V7 mechanisms verified in `experiments/x9/hx_pack.py`:
     1. **`HX06` Weyl-Amortized Spectral Efficiency vs Exact Clipping:** Counting amortized skip rate and exact norm invariant (`||W||_2 <= tau`) instead of treating all spectral regularizers equally.
     2. **`HX12` Coprime-Depth Operator Identifiability (`Thm 49b`) & `CE-52` Non-Invertible Semigroup Absorption:** Separating genuine bijective Mod-13 factorization from semigroup rank collapse.
     3. **`HX07` / `HX13` Layerwise Backbone Representation Preservation vs Output-Head-Only Retention:** Verifying zero frozen-delta drift across intermediate transformer layers rather than final logits alone.
     4. **`HX11` Non-Monotonic Tombstone Memory (`PDTAM` `Thm 48`):** Stress-testing repeated overwrite + delete/tombstone sequences beyond recency sinks.
     5. **`HX09` Function-Preserving Capacity Expansion (`SFPE`):** Measuring max logit shift before/after capacity expansion on frozen probes.
     6. **`HX02` Router Competence Gradient Flow Under Confidence Skew:** Checking non-starving state-stream gradients (`grad_norm`) when `log_p` streams have mismatched scales.
