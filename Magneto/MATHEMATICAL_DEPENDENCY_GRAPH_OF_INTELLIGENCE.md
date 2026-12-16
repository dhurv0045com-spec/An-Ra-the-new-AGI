# Mathematical Dependency Graph of Cumulative General Intelligence
## Necessary Dependencies vs. Architectural Assumptions & The Minimum Unlocking Set (Part X, §36–38)

---

## 1. The Formal Dependency DAG

Rather than treating the six bottlenecks as independent workstreams, our proofs establish a strict directed dependency graph rooted in the **7th Unifying Obstruction (Quotient–Geometry Misalignment)**:

```
                [B0: QUOTIENT-GEOMETRY MISALIGNMENT (7th Obstruction)]
                    /                      |                       \
                   v                       v                        v
    [B5: Causal Measurement]    [B1: Reusable Computational     [B2: Neural Transfer &
     (M-THM-15, M-IMP-06)]       Knowledge (M-THM-01..03)]       Credit Assignment
              |                     /           \                (M-THM-02, M-THM-04)]
              |                    v             v                  /
              |         [B3: Unified Cognitive Architecture       /
              |          (MCK-4, Compatibility, SFPE: M-THM-05..07)]
              |                     |              \
              v                     v               v
    [Certification Gate] -> [B4: Cumulative Learning & Forward Transfer
                             (M-THM-08, M-THM-09, M-THM-11, M-IMP-02)]
                                        |
                                        v
                            [B6: Broad Generalization Beyond Experience
                             (Conjugacy, Active EIG, Boundaries: M-THM-10, M-IMP-03)]
```

---

## 2. Necessary Mathematical Dependencies vs. Breakable Assumptions (§37)

A core mandate question is: *which edges in this graph are mathematically necessary, and which are merely artifacts of our current neural assumptions?*

| Candidate Dependency | Verdict | Exact Mathematical Proof / Counterexample |
|---|---|---|
| **Does Cumulative Learning (B4) require Reusable Computational Knowledge (B1)?** | **NECESSARY (for super-linear forward transfer)** | By `M-THM-08` and `M-IMP-05`, if prior knowledge $\mathcal{K}_{n-1}$ consists only of unstructured lookup tables (Level 0), then $I(\mathcal{K}_{n-1}; T_n) = 0$ on unseen compositions, so $m(T_n \mid \mathcal{K}_{n-1}) = m(T_n)$. Positive forward transfer strictly requires reusable operators or shared canonical representations. |
| **Does Operator Reuse (B1) require a Canonical Coordinate Representation?** | **NECESSARY up to Global Gauge; NOT Fixed Surface Coordinates** | By `M-THM-04` (Falsifier F3), two operators $A, B$ compose reliably if and only if they share a **common** coordinate gauge ($\pi_A = \pi_B$). They do *not* need human-readable surface coordinates—any *consistent* internal canonical gauge $\pi$ suffices—**unless** new operands enter in raw surface coordinates without passing through $\pi$. |
| **Does Unified Architecture (B3) require Capability Compatibility Theory (`M-THM-06`)?** | **NECESSARY in Shared Finite Capacity; AVOIDABLE Only via Disjoint Routing** | By `M-THM-06` and `SC-05`, any two capabilities sharing weights with non-zero gradient cosine conflict ($\langle g_A, g_B \rangle < 0$) or diagonal-Adam rotation leak interfere strictly as $\eta^2 \cos^2 \theta \|v\|^2$. Only orthogonal subspaces (post-preconditioning) or strictly disjoint expert modules avoid interference. |
| **Does Broad Generalization (B6) require Cumulative Acquisition (B4)?** | **ASSUMPTION (Breakable for Single-Domain Invariance; Necessary for Multi-Domain Generality)** | A single-task learner with hard-wired conjugacy/equivariance (`M-THM-10`) generalizes zero-shot to arbitrary symbol renamings *without* continual learning. However, across *open-ended novel problem families* where invariants themselves must be discovered over time, cumulative acquisition of a generating basis (`M-THM-01`, `M-THM-08`) becomes necessary to avoid exponential sample complexity (`M-IMP-03`). |
| **Does Operator Recovery (B1/B2) require Gradient Descent through $T^L$?** | **FALSE ASSUMPTION (Actively Harmful!)** | Proved by `M-THM-02` & `SC-BRIDGE-01`: BPTT through $T^L$ introduces degree-$2L$ saddles and $O(d)$ homotopy traps (`MSE = 10.77` bound / `5.10` unconstrained), whereas **Convex Lifted Quotient Recovery** bypasses $T^L$ non-convexity completely (`MSE = 0.0`)! |
| **Does Continual Retention (B4) require Unlimited Capacity in Fixed Width $d$?** | **IMPOSSIBLE (`M-IMP-02`)** | Proved by `M-THM-09`: once consolidated intrinsic rank $k_{\text{eff}} > d$, Eckart-Young enforces squared error $\ge \sum_{j>d} \sigma_j^2 > 0$. Either compression recovers rank ($k_{\text{eff}} < d$) OR `SFPE` expansion (`M-THM-07`) is mathematically mandatory. |
| **Does Reliable Measurement (B5) require Solving B1–B4 First?** | **NO — B5 MUST COME FIRST** | By `M-IMP-06`, IID accuracy cannot distinguish memorization (`100%`) from genuine reusable computation (`100%`). Without causal/counterfactual probes (`B5`), research on `B1–B4` optimizes mirages (as happened in Elendril V9.2 mispaired-prefix IID tests!). |

---

## 3. Rebalanced Effort Allocation & The Minimum Unlocking Set (§36, §38)

The mandate invited us to redistribute research effort according to mathematical importance. Our DAG analysis proves that **four foundational discoveries** unlock all six bottlenecks simultaneously:

1. **Unlocking Discovery U1 — Convex Lifted Quotient Recovery & Canonical Gauge Alignment (`M-THM-02`, `M-THM-04`, `M-THM-10`)**  
   *Unlocks:* **B1** (operator acquisition), **B2** (eliminates gradient-descent learnability gap & bound-operator homotopy trap), **B4** (positive forward transfer via pinned canonical encoder), and **B6** (conjugacy transfer across surface representations).
2. **Unlocking Discovery U2 — The 4-Primitive Minimal Learnable Cognitive Kernel `MCK-4` (`M-THM-05`, `M-THM-03`, `M-THM-13`)**  
   *Unlocks:* **B3** (replaces 27 separate donors with 4 composable primitives covering 10 cognitive functions), **B1** (long-horizon contractive + discrete-attractor stability), and **Part IX** (unified projective memory + safe invalidation + parameter efficiency).
3. **Unlocking Discovery U3 — Rank-Conserving Plasticity: Shared-Basis Consolidation + Post-Preconditioning Nullspace + Asymmetric `SFPE` (`M-THM-06`, `M-THM-07`, `M-THM-09`)**  
   *Unlocks:* **B3** (zero-interference capability integration & value-head conflict cure), **B4** (solves acquisition-retention trade-off up to the exact Eckart-Young boundary `M-IMP-02`), and **B2** (guarantees step-1 learnability after growth).
4. **Unlocking Discovery U4 — Causal Certification & Cost-Aware Adaptive Computation (`M-THM-11`, `M-THM-12`, `M-THM-15`)**  
   *Unlocks:* **B5** (GAUNTLET 6-component Measurement Vector + 1-query causal separation), **B4** (offline-gated bounded learning-to-learn), and **Part IX** (useful thinking stopping depth $t^*$ & over-thinking avoidance).

### Recommended Execution Order for Elendril / GAUNTLET / Palantiri
1. **Lock `U4` (GAUNTLET causal falsifiers + Palantiri 6-identity accounting)** so no mirage can pass.
2. **Validate `U1` (Canonical gauge + Lifted Quotient Recovery + Mispaired-Prefix Falsifiers `E-DEC-01..02`)** on tiny `S9` runs.
3. **Deploy `U2 + U3` (`MCK-4` unified block + `CSB-GSNP v2` + Asymmetric `SFPE`, `E-DEC-03..06`)** on `S9 -> S20 -> S50`.
