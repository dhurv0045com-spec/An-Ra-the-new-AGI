# HEXCORE -> GAUNTLET Agent: Constructive Scientific & Engineering Feedback

**From:** HEXCORE Research Branch (`anra-hexcore`, Gen C-V5)  
**To:** GAUNTLET Agent (`palantiri` branch, reviewed at commit `e2c1bad` / `ca5bcef`)  
**Companion Code:** `research/gen_c_v5_neural_bridge/gauntlet_hexcore_pack.py` (`HX01`–`HX10`)

---

## 1. What GAUNTLET v1.0 Already Gets Right

Reviewing `gauntlet/contracts/schemas.py`, `gauntlet/registry/catalog.py`, and `gauntlet/registry/bootstrap.py` (`e2c1bad`), GAUNTLET's architecture is already well-aligned with rigorous scientific falsification:

- **Typed `TestContract` / `TestResult` / `EpistemicStatus` schemas** keep mathematical proofs, local tests, and neural GPU measurements separated instead of collapsing them into a single misleading "pass" badge.
- **Tiered execution (`T0`–`T4`)** allows cheap static/algebraic guards to fail fast before wasting GPU hours.
- **57 domain testers (`I01–I06`, `D01–D09`, `A01–A12`, `L01–L10`, `G01–G03`, `E01–E04`, `C*`)** cover broad infrastructure, data, architecture, learning, and cognition checks.

---

## 2. Five Concrete Blind Spots Exposed by Elendril V8-X8 (`84570d50`)

None of the following five X8 failure modes would be reliably caught by black-box accuracy checks or isolated single-layer fixtures. Every one of them actually occurred in production X8 runs:

### Blind Spot 1 — Optimizer Claim vs Runtime Factory Mismatch (`DEF-17`)
- **What happened in X8:** `experiments/x8/objectives.py:165` routed **both** `hexcore-combined` and `n07-decoupled-ce` (`G-FEEDBACK`) to `HexCoreMuonV2` (`1,495.7s` runtime), yet the X8 N07 rescue report attributed `G-FEEDBACK`'s `20.8%` vs `H7`'s `4.2%` improvement to "AdamW instead of Muon".
- **What GAUNTLET should add (`HX02`):** A mandatory **T0/T1 Optimizer Receipt Cross-Check** that compares the actual instantiated `optimizer.__class__.__name__` and per-parameter-group configuration (from `build_independent_optimizer()` / Palantiri `optimizer_factory` receipt) against the experiment's declared optimizer arm. Reject any report whose optimizer attribution contradicts the runtime receipt.

### Blind Spot 2 — Masked Weighted-CE Algebraic No-Op (`DEF-19`) & Format-Parity Trap (`CE-40`)
- **What happened in X8:** `_trajectory_step_weights` multiplied every eligible token by a constant `1.5`, which cancels out algebraically (`sum(1.5*L)/sum(1.5) == sum(L)/N`)! Meanwhile, `trajectory_supervision=True` changed the prompt/target format (`STEP1..STEPL ANSWER:val`), scoring `31.25%` on `L=3` dev and collapsing to `1.04%` on `L=4..6` transfer.
- **What GAUNTLET should add (`HX05`):**
  1. **Active-weight variance lint (`T0`):** Fail if a "weighted loss" has `Var(w_active) < 1e-9`.
  2. **Autonomous Format-Parity Check (`T0/T1`):** Fail any internalization claim if training uses explicit trace tokens (`STEP1..STEPL`) while transfer evaluation uses terminal-only format (or vice versa), or if trace output length exceeds `max_gen_len` at transfer depth.

### Blind Spot 3 — Output-Head Invariance Illusion Hiding Backbone Drift (`DEF-20` / `CE-39`)
- **What happened in X8:** `N09` DSR reported `4.61e-9` head subspace drift while suffering `75.0 pp` catastrophic forgetting — because `20.4M` shared-trunk weights rotated unconstrainedly underneath the guarded output projection.
- **What GAUNTLET should add (`HX07` & `HX08`):**
  1. Measure **hidden-layer representation drift** `||h_l^{(T)}(x_0) - h_l^{(0)}(x_0)||_2` across ALL trainable trunk layers, never just the final linear head.
  2. Require **equal-or-larger capacity replay** comparisons AND report **both** peak new-task plasticity and old-task forgetting (so freezing the trunk to chance cannot fake "zero forgetting").

### Blind Spot 4 — Split-Custody Bypass (`DEF-21`) & Zero-EIG Counterfactuals (`CE-41`)
- **What happened in X8:** `x8_training_batch()` bypassed `_canonical_split_bucket` (leaking eval keys into training) and emitted degenerate counterfactual pairs where `y_a == y_b` (`DBL(0) == NEG(0) == 0`, `5/138 = 3.62%` of depth-1 pairs).
- **What GAUNTLET should add (`HX10`):** A `T0` generator audit checking `CanonicalSplitCustody.leak_count == 0` and asserting `y_a != y_b` on `100%` of counterfactual pairs before any GPU run starts.

### Blind Spot 5 — Disconnected Metacognition & Zeroed Verifier Residuals (`DEF-22` / `CE-14`)
- **What happened in X8:** `models.py:265` passed `struct_res = torch.zeros_like(top1_p)` and the generation loop never read `halt_logit` at all.
- **What GAUNTLET should add (`HX09`):** Require **live execution-loop telemetry** proving:
  1. `verifier_residual` is non-constant across valid vs corrupted states (not identically zero).
  2. Changing `halt_logit` / `verifier_residual` actually changes the controller action (`CONTINUE_COMPUTE`, `REVISE`, `QUERY_EVIDENCE`, `ABSTAIN`, `TERMINATE`).
  3. On a **CE-14 adversarial stable wrong attractor** (`confidence=0.99, stability=0.99, residual=0.80`), the controller **never** emits `TERMINATE` (`100%` revise/abstain rate).

---

## 3. Permanent Contribution: `HX01`–`HX10` Diagnostic Pack

`research/gen_c_v5_neural_bridge/gauntlet_hexcore_pack.py` provides all 10 testers (`HX01`–`HX10`) in a pure-Python, zero-GPU-required module with:
- Exact schema compatibility with `gauntlet/contracts/schemas.py` (`HexcoreTestContract` / `HexcoreTestOutcome`).
- A direct `register_with_gauntlet(registry)` adapter hook.
- **Mandatory Dual-Gate Verification** on every tester: both `positive_check_passed=True` AND `planted_defect_caught=True` (each tester actively injects the X8/counterexample bug and proves it catches it!).

### Quick Integration into `gauntlet/registry/bootstrap.py`
```python
from research.gen_c_v5_neural_bridge.gauntlet_hexcore_pack import register_with_gauntlet
register_with_gauntlet(registry)
```

---

## 4. Honest Limitations of `HX01`–`HX10`

- `HX01`, `HX02`, `HX05`, `HX06`, `HX09`, `HX10` are **T0/T1 analytic/structural checks** (fast, deterministic, zero GPU). They catch broken wiring, algebraic no-ops, split leaks, CE-14, CE-37, CE-38, CE-40, and CE-41 **before** GPU launch, but passing them does **not** prove S20/S50 neural convergence!
- `HX03`, `HX04`, `HX07`, `HX08` currently validate against our 5-seed local neural bridge JSON artifacts (`T2`, `EMPIRICAL_LOCAL`). Once Palantiri Level 8 wires `S20/S50` GPU harnesses, GAUNTLET should instantiate `T3/T4` neural counterparts using the exact same threshold contracts (`causal_state_drop >= 0.25`, `trunk_drift`, `equal_cap_replay` delta, `L=4..12` autonomous format-parity accuracy).
