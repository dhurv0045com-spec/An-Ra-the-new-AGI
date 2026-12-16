# HEXCORE -> Palantiri Level 8: Code-Referenced Platform Feedback & Interface Specification

**From:** HEXCORE Research Branch (`anra-hexcore`, Gen C-V5)  
**To:** Palantiri Platform Team (`palantiri` branch, audited at commit `ca5bcef` — `anra_v5/planthir/runtime.py`)  
**Context:** Elendril V8-X8 (`84570d50`) proved that bolting non-standard continual-learning, routing, spectral-guard, and metacognitive mechanisms onto a trainer loop that assumes fixed static AdamW parameters causes silent no-ops, `11x–29x` slowdowns, and broken checkpoints.

---

## 1. Credit Where Due: What Palantiri Level 8 (`ca5bcef`) Already Solved

Inspecting `anra_v5/planthir/runtime.py` (`ca5bcef`) directly, Level 8 already introduced five critical hooks that eliminate earlier X8 workarounds:
1. **`optimizer_factory`** in `GenericExperimentTrainer`: enables plugging in `build_independent_optimizer()` cleanly instead of monkey-patching `AdamW`.
2. **`pre_optimizer_step_hook`** & **`post_optimizer_step_hook`**: enables exact gradient-space projection (G-SNP / nullspace constraints) BEFORE `optimizer.step()` and post-update invariance / Weyl spectral checks AFTER `optimizer.step()`.
3. **`write_json_safe`**: prevents truncated/corrupted experiment receipts under cluster preemption.
4. **`job_resolver`**: decouples experiment arm definitions from hardcoded worker switches.

**However, six concrete architectural gaps remain in `anra_v5/planthir/runtime.py` (`ca5bcef`) that directly block clean integration of Gen C-V5 mechanisms (`N07-v5`, `N08-v5`, `N09-v5`, `HexCoreMuonV3`, `AdaptiveEpistemicCurator`, `ExecutedMetacognitiveController`).**

---

## 2. Six Remaining Platform Gaps & Exact Proposed Native Contracts

### Gap 1 — Auditable Optimizer Receipts & Parameter-Group Routing (Prevents `DEF-17` & `11x–29x` Slowdowns)
- **Current gap:** `optimizer_factory` returns a bare `torch.optim.Optimizer`, so Palantiri neither enforces 2D-vs-1D parameter-group separation nor records an immutable receipt verifying what optimizer actually ran. This allowed X8 `G-FEEDBACK` to run `HexCoreMuonV2` while the report claimed `AdamW`, and allowed Muon to run unnecessary spectral checks on non-recurrent parameters.
- **Proposed Palantiri L8 Contract:**
```python
@dataclass(frozen=True)
class OptimizerReceipt:
    requested_name: str               # e.g. "adamw" | "hexcore_muon_v3"
    actual_class_name: str            # type(optimizer).__name__
    param_groups_summary: list[dict]  # [{role, use_muon, weyl_guard, lr, param_count}]
    config_sha256: str                # deterministic hash of optimizer hyperparams

class OptimizerFactoryProtocol(Protocol):
    def __call__(self, model: nn.Module, cfg: Mapping[str, Any]) -> tuple[Optimizer, OptimizerReceipt]: ...
```
- **Runtime guarantee:** `GenericExperimentTrainer` MUST write `optimizer_receipt.json` into the run directory BEFORE step 1 and FAIL FAST if `requested_name` disagrees with `actual_class_name`.

### Gap 2 — Dynamic Parameter Growth & Optimizer-State Migration (Blocks `N09-v5` Expansion!)
- **Current gap:** `GenericExperimentTrainer` creates `optimizer` once before the training loop and assumes `model.parameters()` is immutable across tasks/phases. When `LayerwiseGSNPAdapter.expand_for_new_task()` appends a new zero-init adapter block (`B_down`, `A_up`) and freezes prior adapters, `optimizer` neither sees the new parameters nor drops dead momentum buffers from frozen blocks.
- **Proposed Palantiri L8 Contract:**
```python
@dataclass
class ParamMigrationEvent:
    reason: str                       # e.g. "n09_unknown_boundary_shift"
    added_param_names: list[str]
    frozen_param_names: list[str]
    zero_drift_verified: bool         # max |f_after(x_probe) - f_before(x_probe)| < 1e-6

class DynamicCapacityProtocol(Protocol):
    def maybe_expand_capacity(
        self, batch_stats: Mapping[str, Any], probe_inputs: Any
    ) -> Optional[ParamMigrationEvent]: ...

def migrate_optimizer_state(
    optimizer: Optimizer,
    model: nn.Module,
    event: ParamMigrationEvent,
    group_resolver: Callable[[str, nn.Parameter], dict],
) -> None: ...
```
- **Runtime guarantee:**
  1. Remove frozen parameters from active optimizer groups (releasing stale Adam/Muon momentum memory).
  2. Attach newly created parameters to fresh param groups via `optimizer.add_param_group(...)` WITHOUT resetting existing optimizer states on still-active parameters.
  3. Assert `event.zero_drift_verified == True` on a cached old-task probe batch immediately after expansion!

### Gap 3 — Mechanism-Specific `extra_state` Checkpoint Round-Trip Verification
- **Current gap:** Standard `model.state_dict()` + `optimizer.state_dict()` silently drops non-tensor/dynamic adaptation metadata required by HEXCORE mechanisms:
  - `WeylAmortizedSpectralGuard` upper-bound table (`_weyl_ub` per parameter ID).
  - `LayerwiseGSNPAdapter` multimodal distribution sketches (`mu`, `var`, `logdet`, `in_mean`, `in_std`) & dynamic adapter count (so `load_state_dict` fails with shape/key mismatch if `adapters` list length isn't reconstructed first!).
  - `CanonicalSplitCustody` exposure SHA-256 digest and `AdaptiveEpistemicCurator` posterior weights.
- **Proposed Palantiri L8 Contract:**
```python
class StatefulMechanismProtocol(Protocol):
    def export_mechanism_state(self) -> dict[str, Any]: ...
    def import_mechanism_state(self, state: Mapping[str, Any]) -> None: ...
```
- **Runtime guarantee:** On save, persist `mechanism_state.pt` alongside `model.pt`. On resume, call `import_mechanism_state()` BEFORE `model.load_state_dict()` (reconstructing dynamic adapter lists!), and run a `T0` checkpoint round-trip invariance test (`max_abs_diff < 1e-6` on a fixed probe batch after save -> reload).

### Gap 4 — Recurrent State Cache Lifecycle & Native C4-01 Causal Intervention Hooks
- **Current gap:** `GenericExperimentTrainer` assumes stateless batch-independent forward passes and only logs aggregate loss/accuracy. As X8 proved, a model with `alpha_comp = 0.95` can STILL have near-zero causal state contribution (`+0.06` drop) if the state pathway is decorative!
- **Proposed Palantiri L8 Contract:**
```python
@dataclass
class CausalInterventionSpec:
    name: str                         # "baseline" | "disable_state_pathway" | "disable_lang_pathway"
    override_alpha: Optional[float]   # 0.0 for state ablation, 1.0 for state-solo probe

class RecurrentStateProtocol(Protocol):
    def reset_recurrent_state(self, batch_size: int, device: Any) -> None: ...
    def forward_with_intervention(self, batch: Any, spec: CausalInterventionSpec) -> dict[str, Any]: ...
```
- **Runtime guarantee:**
  1. Call `reset_recurrent_state()` explicitly at sequence/episode boundaries (preventing cross-batch state bleed!).
  2. Automatically execute `disable_state_pathway` (`alpha=0`) and `state_solo` (`alpha=1`) on every eval checkpoint and emit `causal_state_drop`, `alpha_syntax`, `alpha_comp`, and `state_solo_acc` natively in `eval_metrics.json`.

### Gap 5 — Executable Closed-Loop Inference / Metacognition Step Interface (Fixes `DEF-22`)
- **Current gap:** Evaluation harnesses assume single-pass greedy decoding (`model.generate()`), ignoring `halt_logit` and `verifier_residual`.
- **Proposed Palantiri L8 Contract:**
```python
class ClosedLoopReasonerProtocol(Protocol):
    def reason_step(self, state: Any, step_idx: int) -> tuple[Any, dict[str, float]]:
        """Returns (updated_state, {top1_confidence, entropy, state_stability, verifier_residual, evidence_gap})."""
```
- **Runtime guarantee:** Drive evaluation through `ExecutedMetacognitiveController` so `CONTINUE_COMPUTE`, `REVISE`, `QUERY_EVIDENCE`, `ABSTAIN`, and `TERMINATE` are **actually executed**, and log action distribution, compute steps used, abstention rate, and CE-14 adversarial rejection rate.

### Gap 6 — Cross-Branch Adapter Registry & Split-Custody Enforcement (Fixes `DEF-21`)
- **Current gap:** Branches (`Elendril`, `Hitchhiker`, `HEXCORE`, `Cymek`) copy-paste mechanisms into ad-hoc experiment files (`experiments/x8/hexcore.py`), drifting out of sync with canonical fixes and introducing integration bugs (`DEF-16..DEF-22`).
- **Proposed Palantiri L8 Contract:**
  1. **Zero-copy branch adapter manifest (`adapter_manifest.json`)**: each experiment declares the exact commit SHA + symbol import path of every donor mechanism (e.g. `anra.core.hexcore_state.ResidualCompetenceRouter`), verified by Palantiri at launch.
  2. **Mandatory `CanonicalSplitCustody` wrapper** on every dataset/curator loader: Palantiri records `exposure_digest` and refuses to start training if `leak_count > 0`.

---

## 3. Priority Implementation Roadmap for Palantiri Level 8

| Priority | Capability | Immediate Impact |
| :--- | :--- | :--- |
| **P0 (Immediate)** | Gap 1 (`OptimizerReceipt`) + Gap 6 (`CanonicalSplitCustody`) | Eliminates `DEF-17` optimizer misattribution and `DEF-21` split leaks permanently with ~60 LOC. |
| **P1 (Before Next X9 GPU Run)** | Gap 4 (Native C4-01 Causal Eval) + Gap 5 (Closed-Loop Metacognition Eval) | Prevents decorative routing (`DEF-16/18`) and disconnected stopping logits (`DEF-22`). |
| **P2 (Before N09 Full-Scale Continual)** | Gap 2 (`DynamicCapacityProtocol` + `migrate_optimizer_state`) + Gap 3 (`StatefulMechanismProtocol`) | Unlocks true layerwise expandable `N09-v5` adapters with safe checkpoint resume. |
