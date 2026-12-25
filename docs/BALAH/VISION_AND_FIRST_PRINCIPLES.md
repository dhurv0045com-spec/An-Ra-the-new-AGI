# BALAH · Developmental Intelligence Architecture (DIA) — Vision & First Principles

> **Branch:** `BALAH` (branched from `origin/Elendril` at `1f771785`)
> **Official Unified Model Name:** **`Optimus-1`** (`AnRqUnifiedMind`, alias `Optimus1`)
> **Protocol:** `ANRQ-DIA-01-BALAH-v1` · **V11 Companion Protocol:** `ELENDIL-V11-BRIAREUS-V5-v1`
> **Scientific Status:** Local RTX 4050 mechanism proofs complete (`Briareus V5` + `DIA-01 Stage 0.5` + `DIA-02`). **Not consciousness, not sentience, and not solved AGI.**

---

## 1. Core Thesis — Developing Systems, Not Static Snapshots

Conventional machine learning follows a single-pass lifecycle:

```text
Architecture -> Static Dataset -> Pretraining -> Benchmark Evaluation -> Frozen Deployment
```

That paradigm encodes capability up front inside a fixed parameter vector. The **Developmental Intelligence Architecture (`DIA`)** research programme investigates a different computational lifecycle:

```text
Observation -> Representation -> Uncertainty -> Active Query / Exploration
  -> Execution / Reasoning -> Feedback -> Learning -> Atomic Consolidation
  -> Compositional Transfer -> Revised Beliefs -> Lower Future Learning Cost
```

The objective is strictly **computational and falsifiable**:

> **Does an architecture possess internal mechanisms through which acquiring Skill A measurably reduces the experience, computation, and forgetting required to acquire Skill B, while adapting to unfamiliar interfaces, asking informative questions under uncertainty, and revising contradicted beliefs?**

We do **not** claim software becomes conscious, sentient, or biologically equivalent to a human child. "Child vs robot" is used purely as a **developmental metaphor** (in Turing's 1950 "child machine" sense): starting with small initial knowledge and measuring the *capacity for cumulative, verified learning*.

---

## 2. The Six First Principles of `BALAH`

Every architectural choice on `BALAH` derives from six principles validated or falsified across our prior branches (**Elendril**, **X9A**, **Hexcore/Xavier**, **Hitchhiker/Avendi**):

### Principle 1 — Separate *Interface* From *Reusable Internal Skill*
- Raw syntax, token formatting, and symbol labels change constantly; underlying relational/algebraic structure stays invariant.
- **Implementations:**
  - `Briareus V5` **Shared-Symbol Bridge**: `raw_router_dst/src` + `raw_a_head/raw_b_head` map raw bytes and mini-Python UTF-8 into the exact same `prog_op_emb`/`prog_const_emb` tables and `step_op_bank` as structured programs (`T2 L4/L8 = 100%/100%`, `T5 branch_paired = 90.6–93.8%`).
  - `DIA-01/DIA-02` **Sinkhorn `InterfaceBridge`**: doubly-stochastic alignment matrix ($U \in \mathbb{R}^{M \times M}$) with `0.05 * entropy` sharpening recovers an exact bijection out of $23! = 2.58 \times 10^{22}$ permutations using 3 symmetry-breaking skills (`[0, 1, 4]`), achieving **`100.00%` zero-shot transfer** across 15 unseen skills and **`100.00%` adversarial polarity-flip recovery** with a frozen core.

### Principle 2 — Consolidate Atomically & Compose Differentiably
- Flat neural networks overwrite old skills when learning new ones (`flat_continual` retention: `16.93%` over `GF(23)`).
- Consolidating a stage **atomically** (snapshotting all sibling skill tables *before* flipping any protection bit) prevents intra-stage corruption and turns every learned skill into a frozen, reusable building block for differentiable composition ($M_{\text{comp}} = M_1 M_2$).
- **Verified outcome (`F1`):** Over `GF(23)` (`529` entries/skill), `DIA-0` hit `90%` full-domain accuracy in **`12.83` steps** (`batch=8`, ~`17` examples/skill) vs **`180.0` cap** for both `from_scratch` and `extra_flops_control`, with **`98.65%` zero-shot accuracy on strictly unseen inputs `x ∈ {18..22}`** (`from_scratch`: `5.21%`) and **`100.00%` retention** across `S1..S3`.

### Principle 3 — Functional Curiosity Requires Calibrated Uncertainty, Not Heuristics
- A learner should identify *what* it does not know and choose which observation minimizes uncertainty under a fixed query/bit budget.
- **Implementation:** Learned EM hypothesis libraries (`LearnedHypothesisBayesSynthesizer` in V11; `ActiveBayesLearner` in DIA) compute exact deduplicated Bayesian posteriors $q(h \mid D)$ (invariant to observation order and duplicate padding) and zero-oracle Expected Information Gain (`EIG`) / Learning Progress (`LP`).
- **Verified outcome (`F2`):** At budget $K=2$ with teacher removed at evaluation, **`LP = 91.62%`**, **`naive_ent = 91.43%`**, **`EIG = 90.77%`** (`oracle = 92.00%`) vs **`random = 60.42%`** (`+30.35pp`) and **`passive = 27.98%`** (`+62.79pp`).

### Principle 4 — Ground Metacognition in Counterfactual Utility Regret, Never Surface Validity
- **Lesson from `X9A A13`:** An auxiliary halt head trained on *surface format validity* collapsed from `83.3%` seen accuracy to `37.5–40.6%` on fresh counterfactual pairs.
- **Implementation:** `MetacogControllerDIA` takes **only 8 observable zero-oracle features** and trains directly on expected utility regret over single-variable-flipped pairs (`ACT_FAST ↔ QUERY_TEACHER`, `QUERY_TEACHER ↔ ABSTAIN`, `ACT_FAST ↔ COMPUTE_MORE`).
- **Verified outcome (`F4`):** **`100.00%` paired-both-correct (`288/288` pairs across `3` seeds)**, **`utility_regret = 0.0000`** (vs `always_act = 0.1766`).

### Principle 5 — Targeted Revision Without Collateral Destruction
- Real developmental learning requires *replacing* incorrect knowledge when contradicted without destabilizing unrelated skills.
- **Implementation:** `unlock_skill_for_revision(k)` clears **only** the invalidated skill's own protection bit, residual logits, and compositional routing logits.
- **Verified outcome (`F4` & `F5`):** **`100.00%` post-revision accuracy** and **`0.00%` collateral forgetting** across all `3/3` seeds.

### Principle 6 — Inductive Bias Beats Raw Width; Never Hide Negative Results
- **Honest result (`F3_growth`):** Exact zero-output-column `ExpandableSwiGLUBlock` widening achieved **bit-for-bit preservation (`max_preservation_diff = 0.00e+00`)** and **`2.95×` fewer lifetime FLOPs** (`90.59 GF` vs `267.36 GF`). Yet widening a flat MLP `16×` (`22,771 → 386,803` params) only moved 2-step `GF(23)` multi-register accuracy from **`58.89%` to `59.15%` (`+0.26pp`)**.
- Scaling raw parameter width does **not** substitute for compositional representation. `F3_growth` remains honestly marked **`HOLD_OR_REJECT`**.

---

## 3. Scientific Discipline Contract (`GAUNTLET-DIA` + `Palantiri`)

Every experiment on `BALAH` obeys five non-negotiable rules:
1. **Measure trajectories (`A–J`), not just final accuracy:** acquisition efficiency, retention, transfer efficiency ratio, compositional/bridge generalization, order sensitivity, autonomous query gain, belief revision, lifetime GFLOPs, structural preservation, and developmental stability.
2. **Zero hidden oracle leakage at inference:** no gold labels, utility oracles, parse hints, or teacher access during evaluation.
3. **Separate engineering bugs from scientific failures:** classify every failure accurately (e.g., intra-stage consolidation loop bug vs flat-MLP representational ceiling).
4. **Control for hidden compute and teacher bits:** match total query budgets, report lifetime FLOPs, and compare against `from_scratch`, `extra_flops`, `plain_continual`, `replay_only`, `flat_continual`, and `episodic_only` baselines.
5. **No overstated claims:** finite discrete worlds (`GF(13)` / `GF(23)`, synthetic byte traces) validate *mechanisms*, not real-world language/code mastery or AGI. See [ROADMAP_TO_DIA03_AND_OPEN_WORLD.md](./ROADMAP_TO_DIA03_AND_OPEN_WORLD.md) for the exact gap to open-world systems.
