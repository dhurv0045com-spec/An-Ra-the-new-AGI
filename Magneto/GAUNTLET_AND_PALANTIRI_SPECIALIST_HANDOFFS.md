# Specialist Research Handoffs to GAUNTLET and Palantiri
## Part XIII (§48) — Formal Measurement Contracts, Resource Accounting & Execution Guarantees

> **Source Proofs:** `cert_03` (`M-THM-09, 11`), `cert_04` (`M-THM-14, 15`, `M-IMP-05, 06`), `cert_05` (`SC-15, SC-16`)  
> **Scope Notice:** Per mandate §48, this handoff publishes formal mathematical specifications inside `/Magneto/` without modifying executable code owned by the GAUNTLET or Palantiri agents.

---

## PART A — SPECIALIST HANDOFF TO GAUNTLET

### 1. Mandatory Six-Component Capability Measurement Vector (`M-THM-15`)
By `M-IMP-06`, any scalar IID accuracy metric can score `100%` on a pure lookup table while assigning `0%` causal competence (`TV = 0` on IID vs `TV = 1` on 1 counterfactual). GAUNTLET MUST therefore never summarize an agent by a single scalar intelligence score. Every evaluation report MUST emit the **irreducible 6-component vector**:

| Component | Formal Definition | Necessary Causal Probe | Pass / Failure Discriminator |
|---|---|---|---|
| **$I_{\text{stored}}$ (Stored Info)** | Factual recall on static, non-compositional lookups | Standard held-out retrieval | Baseline factual capacity (bounded by `M-IMP-05`) |
| **$M_{\text{mem}}$ (Mem vs Comp Gap)** | $\text{Acc}_{\text{IID}} - \text{Acc}_{\text{CF}}$ across 1-step counterfactual edits | Relevant-edit swap (`CE-60`), units-digit price swap (`C4-01`), colliding-prefix probe (`M-THM-04` F1) | Gap $\approx 0$ with high $\text{Acc}_{\text{CF}}$ required; `75%` aggregate / `0%` relevant-edit is auto-FAIL |
| **$C_{\text{comp}}$ (Compositionality)** | Accuracy & drift across unseen depth $L > L_{\text{train}}$ and unseen operator orderings | Weight-tied depth shift $L \to L+1, L+2$ (`M-THM-04` F2) & cross-composition $(H \cdot T)^4$ (`M-THM-04` F3) | Separates Level-3 reusable banks from Level-1 terminal approximators (`M-THM-01`) |
| **$G_{\text{gen}}$ (Abstraction Transfer)** | Zero-/few-shot accuracy under unseen symbol conjugacy $\phi$ & variable-stake shifts | Fresh symbol alphabet renaming ($2$-transition conjugacy, `M-THM-10`) & 5× OOD price distractors (`Thm 54`) | Separates canonical computational structure from surface syntax memorization |
| **$F_{\text{fwd}}$ (Forward Transfer & Retention)** | Cumulative sample ratio $\gamma = \frac{\sum m(T_i \mid \mathcal{K}_{i-1})}{\sum m(T_i \mid \emptyset)}$ AND max retention drift $\delta_{\text{ret}}$ | Sequential task switch (`T0 -> T1 -> T2 -> T3`) vs from-scratch reference (`M-THM-08`, `E-DEC-03`) | Strictly requires $\gamma < 1$ (positive transfer) AND $\delta_{\text{ret}} \le \tau$ (no forgetting!) |
| **$E_{\text{res}}$ (Total-Resource Efficiency)** | Capability achieved per **total active bits** (weights + external memory + index) $\times$ **inference FLOPs** $\times$ **training samples** | Full resource ledger (`M-THM-14`) | Prevents "small parameter" claims that hide complexity in uncounted KV banks or infinite CoT steps |

### 2. Mandatory Causal Evidence & Identifiability Rules (`M-THM-04`, `M-THM-15`)
1. **No Capability Claim From IID Alone (`M-IMP-06`):** Every claim of "reusable operator acquisition" MUST include at least one **out-of-fiber causal intervention** (unseen depth $L+1$, unseen cross-operator composition, or unseen symbol conjugacy).
2. **Mandatory Bijective-Mispair Control for Auxiliary Supervision (`M-THM-04`):** Whenever an auxiliary/prefix loss is claimed to teach internal computation, GAUNTLET must require a **bijective derangement sham** tested on **weight-tied rollout (F2)** and **cross-operator composition (F3)** so pure rank-regularization is never mistaken for semantic grounding.
3. **Adaptive Counterfactual Verification (`M-THM-15`):** Replace brute-force sequential shortcut suites ($O(K)$ evaluations) with binary-splitting adaptive counterfactual trees ($O(\log_2(K+1))$ evaluations: `4` probes instead of `15` for $K=15$ shortcuts — **`3.75×`** eval speedup with identical statistical power).
4. **Cluster-Corrected Certification Sample Size (`M-THM-15` & `Thm 57`):** Every confidence interval and significance gate MUST compute:
   $$n_{\text{eff}} \;=\; \frac{nm}{1 + (m-1)\rho} \;\ge\; \left\lceil \frac{\ln(2/\delta)}{2\varepsilon^2} \right\rceil,$$
   using `10,000`-resample **whole-pair / whole-cluster bootstrap CIs**. Adding correlated prompt variants ($\rho \to 1$) NEVER inflates $n_{\text{eff}}$ (`cert_04`: `n=10, m=10, rho=1 => n_eff = 10`).

---

## PART B — SPECIALIST HANDOFF TO PALANTIRI

### 1. Honest Total-Resource Accounting Identities (`M-THM-09`, `M-THM-14`, `M-IMP-05`)
Palantiri's run receipts and efficiency leaderboards MUST enforce **total-resource conservation** so no branch can game parameter-efficiency metrics by offloading state into uncounted external memory or unbounded inference loops:
1. **Total Active Storage Bits:**
   $$B_{\text{total}} \;=\; B_{\text{neural\_weights}} \;+\; B_{\text{external\_bank/KV}} \;+\; B_{\text{routing/program\_index}} \;+\; B_{\text{replay\_reservoir}}.$$
   *(Verified by `M-THM-09` & `SC-08`: external Knowledge Banks must honestly report higher $B_{\text{total}}$ below break-even $T < k$ and exact `4.62x` savings above break-even!)*
2. **Space–Time Trade-Off Reporting (`M-THM-14`):** Every parameter-compression ratio MUST be paired side-by-side with its **inference FLOPs multiplier** (sequential depth $L$) and **training-experience sample ratio**—never report parameter count without compute and external-memory columns!
3. **Training-Cost Deduplication Identity (`D23` / `Thm 57`):** Deduplicate canonical prompt evaluations in inference caches while logging `reported_effective_independent_items` separately from raw cached hits (preventing `n_eff` inflation while capturing `>60%` real compute savings).

### 2. Six-Identity Scientific Replication & Offline-Gated Promotion Rules (`M-THM-11`, `D23`)
1. **6-Identity Canonical Receipt Contract:** Preserve `D23`'s mandatory 6-field provenance custody (`init_param_digest`, `eval_digest`, `cluster_id`, `seed_group`, `pre_post_sha256_zero_mutation`, `cas_worker_lease`) across all Elendril `E-DEC-01..06` runs. Reject any promotion whose `eval_digest` shifted or whose checkpoint fork spoofed an independent seed (`UNKNOWN_DEPENDENCE` gate).
2. **Offline-Gated Meta-Promotion Threshold (`M-THM-11`):** Whenever Palantiri automates model/architecture/hyperparameter promotion across $M$ candidate runs evaluated on an independent validation bank of effective size $N_{\text{eff}}$, enforce the Hoeffding–Bonferroni promotion margin:
   $$\hat{\Delta}_{m^*} \;\ge\; \sqrt{\frac{2 \ln(2M / \delta)}{N_{\text{eff}}}},$$
   with human-authorized promotion for structural changes. Reject $\tau = 0$ naive argmax selection (proven in `SC-09` to have `75%` false-promotion probability on just $M = 2$ null candidates!).

### 3. Mathematically Optimal Experimental Scheduling Principles (`M-THM-02`, `M-THM-08`, `M-THM-12`)
Palantiri's scheduler should enforce **four zero-GPU preflight gates** before dispatching any paid CUDA run:
1. **Preflight Identifiability Gate (`K-1.1`, `M-IMP-01`):** Run exact rational SNF/Hankel & coprime/catalyst condition-number audit ($\kappa(G) \approx 1$, `SC-12`) on CPU (`< 1s`). Abort any unidentifiable training spec before burning GPU minutes!
2. **Basis-First Curriculum Scheduler (`M-THM-08`):** Order sequential continual-learning jobs by maximum new generating-basis coverage per sample (`2x` cumulative sample savings over reverse composite-first schedules).
3. **Useful-Thinking Compute Cap (`M-THM-12`, `M-IMP-04`):** Bound adaptive test-time compute sweeps by the analytic stopping depth $t^*$ and halt immediately if estimated accuracy exceeds refinement ceiling $p_\infty$ (preventing wasted compute on destructive over-thinking).
4. **Decisive-First Queue Priority:** Schedule Elendril's **6 smallest decisive experiments (`E-DEC-01..06`)** strictly ahead of broad `S50` scaling sweeps—each experiment tests a single mathematically sharp falsifier capable of ruling out an entire hypothesis class in minimal T4/A100 hours.
