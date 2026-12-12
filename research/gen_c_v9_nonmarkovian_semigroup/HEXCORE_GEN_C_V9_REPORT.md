# HEXCORE Gen C-V9 — Group-Catalyzed Semigroup Recovery, Non-Markovian Pointer-Tombstone Stack-Graph Compilation & Palantiri V9 6-Identity Replication Accounting

**Date:** 2026-12-12  
**Program:** NEON / AN-RA / HEXCORE (`anra-hexcore`)  
**Sibling Synchronization Anchors:**
- **Elendril `19a3e69`:** `Experiment Result/Gauntlet/V2_1_PUBLIC/REPORT.md` (stale-evidence control achieves `192/256 = 75%` aggregate view accuracy, `32/64 = 50%` paired problem accuracy, and `0/64 = 0%` relevant-edit responsiveness across shuffled graph traversal, key deletion/rewriting, fresh symbol composition, and VoC choice).
- **Palantiri `386c26f` & `ceec62e`:** Promoted 6 native HEXCORE testers into GAUNTLET v2.0.0 (`67` total) and published `research/v9/REPLICATION_ACCOUNTING.md` (A15/G-CORR `n=2, m=2, rho=1` -> exact $\sqrt{2}$ SE underestimation, 6-identity canonical receipt contract, 5 specialist acceptance fixtures).
- **Hitchhiker `41de50d`:** Y8B scaling & donor custody updates.

---

## 1. Epistemic Classification (Strict Honesty Discipline)

| Discovery / Artifact | Category | Provenance / Verification | Limitation / Remaining Work |
|---|---|---|---|
| **Theorem 55 & `CE-58`** (Group-Catalyzed Semigroup Recovery & Purely-Singular Boundary) | **Proven Exact Mathematics** (`fractions.Fraction`) + **5-Seed Bridge (`exp_v9_1`)** | Exact rational proof (`proof_gen_c_v9_theorems.py`); `100.0%` `L=1` & `(H*T)^4` recovery at $\sigma \in \{0.00, 0.05, 0.15\}$ vs `10.0%` `L=1` / `42.5%` cross-comp for no-catalyst GD | Requires at least one invertible catalyst $G$ observed at coprime depths $\gcd(a,b)=1$ alongside $G^k T$; purely singular alphabets (`CE-58`) remain algebraically unidentifiable from $L \ge 2$ words alone |
| **Theorem 56 & `CE-59A/B`, `CE-60`** (`DTSG-Core` / Donor `D22`) | **Proven Exact Mathematics** + **5-Seed Prototype (`exp_v9_2`)** (`PROTOTYPE_VERIFIED_NEEDS_GPU_REPLICATION`) | Exact Hankel rank $2^h$ (`CE-59A`), Pop-Ghost weight $>0.5$ (`CE-59B`), Tombstone Margin Inequality $\beta_{\text{mask}}(1-\tau_{\text{mask}}) > \beta(1-\tau_{\text{null}}) + \ln(1/\varepsilon)$, and `100%` Gauntlet 2.1 4-view accuracy (`3.9e-5` deleted live mass) | **NOT YET GPU-VALIDATED ON S20/S50 LLM BACKBONES.** PyTorch `DifferentiableTombstoneStackGraphBlock` (`anra/core/hexcore_state.py`) is opt-in (`use_hexcore=False`) and requires end-to-end learned key-projection training on real text-encoded Gauntlet 2.1 prompts |
| **Theorem 57 & `CE-61`** (Cluster Effective Sample Size & Palantiri V9 6-Identity Ledger / Donor `D23`) | **Proven Exact Mathematics** + **Production Audit Infra (`READY_NOW`)** | Exact rational double-sum covariance proof (`n_eff = nm / (1 + (m-1)*rho)`), 5-seed Monte Carlo Type-I audit (`exp_v9_3`), and `5/5` Palantiri V9 specialist acceptance fixtures (`HX19`) | Pure evaluation/accounting infrastructure; does not improve model weights directly, but prevents pseudoreplication false positives and enforces comparability across all branches |

---

## 2. Theorem 55 & `CE-58`: Group-Catalyzed Semigroup Recovery (Advancing `Q-P2.1`)

### Mathematical Result
- **`CE-52` Recap:** Monogenic non-invertible absorbing/merge semigroups ($T_1 \ne T_2$ with $\operatorname{Im}(T_i) \subseteq \ker_{\text{sink}}$) satisfy $T_1^L = T_2^L$ for **all** $L \ge 2$, making $L=1$ recovery impossible from $T^L$ alone.
- **Theorem 55 (Group-Catalyzed Bézout Left-Cancellation):** Whenever a non-invertible operator $T$ is observed in a length-$L \ge 2$ composite word $W = G^k T$ alongside an invertible catalyst $G$ observed at coprime depths $G^a, G^b$ ($\gcd(a,b) = 1$, $u a + v b = 1$), then with **ZERO `L=1` examples and ZERO intermediate step labels**:
  $$G = (G^a)^u (G^b)^v, \qquad T = G^{-k} (G^k T).$$
- **Sharp Boundary (`CE-58`):** When **every** generator in an alphabet $\{A, B\}$ is singular and shares an absorbing image subspace ($A(\operatorname{Im}) = B(\operatorname{Im}) = \{0\}$), distinct generators $A_1 \ne A_2$ collide on **100% of all $L \ge 2$ words** over $\{A, B\}$. `detect_purely_singular_barrier()` flags this condition with `100%` accuracy.

### Controlled 5-Seed Experiment (`exp_v9_1_group_catalyzed_semigroup_recovery.mjs`)
Across 5 seeds `[41, 73, 109, 151, 197]` on $d \in \{4, 6\}$ absorbing semigroups and coprime pairs `(2,3)`, `(3,4)`, `(3,5)`:

| Method / Condition | `L=1` Exact Acc | `L=1` Col Acc | Frobenius Error | `L=16` Self-Rollout | Cross-Comp `(H*T)^4` Acc |
|---|---:|---:|---:|---:|---:|
| `CE-52` Monogenic Identifiability | `0.0%` | — | — | — | — |
| `CE-58` Purely-Singular Word Collision / Barrier Detection | `0.0%` (`100%` collide) | — | — | — | `100%` barrier detected |
| GD on $L \in \{2,3,4\}$ (No Catalyst) | `10.0% ± 9.4%` | `67.7%` | `1.583` | `100.0%` (fiber mirage) | **`42.5%`** |
| **Theorem 55 Catalyst (`D22a`, $\sigma=0.00$)** | **`100.0% ± 0.0%`** | **`100.0%`** | **`0.000`** | **`100.0%`** | **`100.0%`** |
| **Theorem 55 Catalyst (`D22a`, $\sigma=0.05$)** | **`100.0% ± 0.0%`** | **`100.0%`** | `0.245` (pre-snap) | **`100.0%`** | **`100.0%`** |
| **Theorem 55 Catalyst (`D22a`, $\sigma=0.15$)** | **`100.0% ± 0.0%`** | **`100.0%`** | `0.741` (pre-snap) | **`100.0%`** | **`100.0%`** |

Key insight: No-catalyst GD achieves `100%` on monogenic `L=16` rollouts by landing anywhere inside the `CE-52` equivalence fiber, yet collapses to `42.5%` on held-out cross-operator compositions `(H*T)^4`. Group catalysis breaks the fiber completely.

---

## 3. Theorem 56 & `CE-59A/B`, `CE-60`: Non-Markovian `DTSG-Core` & Gauntlet 2.1 (Advancing `Q-P2.3`)

### Mathematical Result & Horizon-Independent Tombstone Margin Inequality
1. **`CE-59A` (Fixed-State Hankel Rank Wall):** Exact depth-$h$ binary LIFO stack tracking requires Hankel rank $\ge 2^h$ (verified exact rank `8` at $h=3$), causing any fixed-dimension linear recurrence of width $d$ to hit an exponential capacity cliff once $h > d$.
2. **`CE-59B` (Pop-Ghost Interference):** Recency-biased softmax attention without explicit tombstones assigns weight $w_{\text{ghost}} > 0.5$ (`0.832` at $\beta=2, \gamma=0.8$) to the most recently popped item over the true exposed top-of-stack.
3. **`CE-60` (Gauntlet 2.1 Stale-Evidence Mirage):** Answering from unedited base evidence yields `192/256 = 75.0%` aggregate view accuracy, `100%` on `base_r1`, `base_r2`, and `irrel_edit`, yet `0/64 = 0.0%` on `rel_edit` and `0.0%` paired 4-view problem accuracy.
4. **Vectorized Horizon-Independent Associative Tombstone Masking (Donor `D22`):** Instead of linear recency bias $\gamma t$ (which suffers $\beta = \Omega(T)$ drift at long horizons!), each slot's log-liveness is computed differentiably from strictly-future matching slots:
   $$\log \text{alive}_i = \sum_{j > i} \log \sigma\!\Big(\beta_{\text{mask}}\big(\tau_{\text{mask}} - \langle k_i, k_j \rangle\big)\Big) + \log(1 - \text{tombstone}_i + \epsilon).$$
   Suppressing a deleted/popped/overwritten slot to live mass $\le \varepsilon$ against null sink $\beta \tau_{\text{null}}$ requires the exact **Tombstone Margin Inequality**:
   $$\beta_{\text{mask}}(1 - \tau_{\text{mask}}) \;>\; \beta(1 - \tau_{\text{null}}) + \ln\!\left(\frac{1}{\varepsilon}\right).$$
   At $\beta=28, \tau_{\text{null}}=0.72, \beta_{\text{mask}}=120, \tau_{\text{mask}}=0.85$, deleted-key live mass drops to **`3.9e-5`**, while live stack reads retain **`0.9996`** mass with zero horizon drift.

### Controlled 5-Seed Experiment (`exp_v9_2_non_markovian_stack_graph_dtsg.mjs`)

| Model | Stack $h=16$ | Stack $h=32$ | Shuffled 8-Hop Graph | Key Deletion | Gauntlet 2.1 View Acc | Gauntlet 2.1 Paired Acc | **Rel-Edit Resp.** |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed-Dim Linear (`d=8`, `CE-59A`) | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `51.9%` | `27.5%` | `54.7%` |
| Recency Softmax No-Tombstone (`CE-59B`) | `13.3%` | `14.0%` | `100.0%` | `0.0%` | `68.8%` | `50.0%` | `50.0%` |
| Stale-Evidence Mirage (`CE-60`) | — | — | — | — | `75.0%` | `0.0%` | **`0.0%`** |
| **`DTSG-Core` Soft ($\beta=12$, `D22`)** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** |
| **`DTSG-Core` Exact (`D22`)** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** |

---

## 4. Theorem 57 & `CE-61`: 6-Identity Replication Accounting (Palantiri V9 Implementation, Donor `D23`)

### Mathematical Result
For $n$ independent initialization groups each replicated $m$ times with within-group correlation $\rho \in [0, 1]$:
$$\operatorname{Var}(\bar{X}) = \frac{\sigma^2 \big(1 + (m-1)\rho\big)}{nm}, \qquad n_{\text{eff}} = \frac{nm}{1 + (m-1)\rho}, \qquad \frac{\text{SE}_{\text{true}}}{\text{SE}_{\text{naive}}} = \sqrt{1 + (m-1)\rho}.$$
For A15/G-CORR ($n=2, m=2, \rho=1$), naive job-count SE underestimates true SE by exact $\sqrt{2} \approx 1.4142\times$ and inflates $n_{\text{eff}}$ from `2` to `4`.

### Controlled 5-Seed Monte Carlo & A13 Audit (`exp_v9_3_replication_accounting_and_pseudoreplication.mjs`, 2,000 trials/seed, $\alpha=0.05$)

| Design & $\rho$ | Exact $n_{\text{eff}}$ | Empirical $\text{Var}/\text{Var}_{\text{naive}}$ (Theory) | Naive $z$-FPR | Corrected $z$-FPR | Naive Emp-$t$ FPR | Cluster-$t$ FPR |
|---|---:|---:|---:|---:|---:|---:|
| A15/G-CORR (`n=2, m=2`, $\rho=0.0$) | `4.00` | `1.022` (`1.000`) | `0.054` | `0.054` | `0.048` | `0.051` |
| A15/G-CORR (`n=2, m=2`, $\rho=0.5$) | `2.67` | `1.506` (`1.500`) | `0.106` | `0.051` | `0.109` | `0.051` |
| A15/G-CORR (`n=2, m=2`, $\rho=1.0$) | **`2.00`** | **`2.008` (`2.000`)** | **`0.166`** (`3.3x`) | **`0.052`** | **`0.327`** (`6.5x`) | **`0.049`** |
| Cluster (`n=4, m=3`, $\rho=1.0$) | **`4.00`** | **`2.981` (`3.000`)** | **`0.254`** (`5.1x`) | **`0.048`** | **`0.334`** (`6.7x`) | **`0.050`** |

- **A13 Deduplicated Inference Cache Audit:** `88` edited rows collapse to `32` unique canonical prompt evaluations (`56` cache hits = `63.64%` compute savings), while reporting `reported_effective_independent_items = 32` (`inflated_n_prevented = true`).
- **Donor `D23` (`hexcore_replication_ledger.py`):** Passes **5/5 Palantiri V9 Specialist Acceptance Fixtures** inside `HX19` (A15/G-CORR replay + paired AdamW comparability, checkpoint fork with both fixed-seed and spoofed-seed detection via `init_param_digest`, simultaneous worker CAS crash-resume with zero double-billing, eval-swap rejection, and missing-anchor `UNKNOWN_DEPENDENCE`).

---

## 5. Verification Artifacts
- Exact Rational Proofs: `research/gen_c_v9_nonmarkovian_semigroup/proof_gen_c_v9_theorems.py` (`3/3` VERIFIED)
- Donors: `hexcore_dtsg_and_semigroup.py` (`D22`), `hexcore_replication_ledger.py` (`D23`), PyTorch `DifferentiableTombstoneStackGraphBlock` (`anra/core/hexcore_state.py`, opt-in)
- Experiments: `exp_v9_1_results.json`, `exp_v9_2_results.json`, `exp_v9_3_results.json`
- GAUNTLET Pack: `gauntlet_hexcore_v9_pack.py` (`HX17`, `HX18`, `HX19` — `3/3` PASS, cumulative `19/19` PASS)
- Unit Tests: `tests/test_gen_c_v9_pure.py`
