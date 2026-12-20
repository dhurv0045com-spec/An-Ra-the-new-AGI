# ELENDIL V9.5 — Independent `anra-hexcore` Research Memo & Handoff

> **Branch:** `anra-hexcore` (repo `dhurv0045com-spec/An-Ra-the-new-AGI`, base HEAD `e369266`, launcher pin `a243d574d011316fbe201a22a2e70c01bdd2f6a9`)  
> **Reproducible Artifacts:**
> - Candidate + Matched Sham: `Magneto/v95_campaign/v95_candidate_and_sham.py` (`self_test`: `PASS`)
> - Proofs, Enumerators & CPU Probes: `Magneto/v95_campaign/v95_proofs_and_probes.py`
> - Verified Output Receipt: `Magneto/v95_campaign/v95_results.json` (`sha256=0ec3ec0694af3d997659088e1a48b01af141d9b3bf741ec16e2b48f275847c27`)
> - **GPU Evidence Status:** **NO completed GPU training results** exist in `anra-hexcore` (`training_complete: false`, `devices: []`, `confirmation: "CLOSED"`). Zero GPU runs were launched.

---

## 0. Audit of Branch State, Dec 21 CPU Smoke, 5 `G02` Flags & Access Gaps

### Pinned Revisions Verified Directly (`research/green/magneto_smoke.json`)
| Component | Revision / Hash |
|---|---|
| `anra-hexcore` launcher source | `a243d574d011316fbe201a22a2e70c01bdd2f6a9` (design baseline `bee0c2ce4c67a84e813caa4f0b8ce8c0dea84029`) |
| `Elendril` (`x7_source.py` pin) | `0bd08a0660085fd5a31a0f48784a6460dbd82c69` *(note: prior V9.4 `BILLION.md` notes cite `fead598`)* |
| `gauntlet` | `55321e89b4b4bf255bc4e5bcc31addde7d9aa802` |
| `hitchhiker` | `2ee42f3744169725c7a7cc15c413cfc2e2841230` |
| `palantiri` | `8cc53733f68b8794498e12bc961ccfabb2579025` |

### Read-Access Boundary (`[UNVERIFIED-SOURCE]` — Zero Fabrication)
- Read verbatim on `anra-hexcore`: `agent.md`, `AGENTS.md`, `PALANTIRI_AGENT.md`, `progress.md`, `research/green/{MAGNETO.md,README.md,magneto_smoke.json,smoke.json,pilot.json,x7_source.py,check_warm.py,graft7.py,policy.py,design.py,evidence.py,verify.py,y8_donor.py}`, `gauntlet/v4/testers.py` (`_run_g02`), `anra/core/hexcore_state.py`, `research/avendi_five_problems/AVENDI_FIVE_PROBLEMS_REPORT.md` (head).
- **Private repo access gap:** `dhurv0045com-spec/Elendril` returns HTTP `404` anonymously and is not cloned locally. Thus **`Elendril Experiment Result/V9.4/REPORT.md` (the six dense students, 576 cross / 384 long readout recovery) and raw `BILLION.md` could NOT be re-read verbatim in this turn.** Claims from `REPORT.md` use only the facts stated in this prompt; `BILLION.md` numbers come from the preserved `Magneto/ITERATION_4_ELENDRIL_V94_HITCHHIKER_Y10_SYNTHESIS.md` summary. Both are kept strictly separate until tested jointly.

### December 21 CPU Smoke & Exact Resolution of All 5 `G02` Flags
- **Engineering receipt (`[EMPIRICAL]` — execution smoke only, 4 optimizer updates/fit):** `432` jobs, `121` contrasts, `114,120` case rows, `1,680` optimizer updates, `351` matched Stage 2 calls. `Stage 0`: `567 PASS / 0 FAIL / 3,633 N/A / 0 ADAPTER_ERROR`. `Stage 1`: `1,680 PASS / 0 FAIL / 4,200 N/A / 0 ADAPTER_ERROR`. `Stage 2`: `643 PASS / 5 FAIL / 756 N/A / 0 ADAPTER_ERROR`. Warning: **`GAUNTLET_NO_COGNITIVE_BENCHMARKS_MEASURED`** (`C01–C07` N/A). Both ZIPs verified (`GREEN_SMOKE_FULL.zip`: `164b782d...`, `GREEN_SMOKE_SUMMARY.zip`: `c8759b1f...`).
- **Resolution of the 5 `G02` flags:**
  1. **Flags 1–3 — `Mpolicy_pooled` vs `Mpolicy_oracle` (seeds `7, 19, 41`):** deltas **`-0.219`**, **`-0.167`**, **`-0.172`** (`p=0.0000`). **Meaning:** `Mpolicy_oracle` (`research/green/policy.py`) reads privileged ground-truth `q - p > c`, while `Mpolicy_pooled` sees only noisy finite history (`n in {6,16,64}`) + a 4-update prior `qq`. Flagging a finite-sample learner against an omniscient upper bound is **expected**, NOT an engineering bug or loss to an attainable baseline.
  2. **Flags 4–5 — `E01_true_prefix` vs `E01_bijective` & `E01_terminal_only` (seed `19`):** deltas **`-0.090`**, **`-0.083`** (`p=0.0000`). **Meaning:** Same 2 flags appeared in the earlier 204-job smoke (`smoke.json`, `README.md`: `true_prefix 9.375%`, `bijective 18.403%`, `terminal_only 17.708%`) at **4 optimizer updates**. Under-trained smoke noise — cannot rank full-training objectives.
- **`GAUNTLET_FEEDBACK` (real statistical bug found in `gauntlet/v4/testers.py:981`):** `_run_g02` calls `holm_bonferroni_adjust([p_mcnemar])["adjusted_list"][0]` on a **1-element list**, so reported `"Holm p"` is **unadjusted** across the 121 contrasts / 351 pairs. Also `research/green/evidence.py` omits `n_seeds`, causing `G02` to report `n_seeds=1` (`SUPPRESSED_BELOW_MIN_SEEDS`) per-seed rather than pooling 3 seeds.
- **X7 Warm-Parent Correction (`aabeba1` / `a243d574`):** Original Kaggle smoke failed at ~266s with `ValueError: Unmatched warm parent Mx7-Mx7_parent-41` because variants trained parents separately. Fix (`graft7.share_parent`, tested by `check_warm.py`) atomically publishes parent params, buffers, and AdamW moments per seed; all arms reload before treatment step 1 and verify digest on resume. GPU retest remains pending.
- **Dec 20 Mcore CPU Pilot (`pilot.json`, 12 fits × 1,024 updates, `[EMPIRICAL]`):** `joint` (`68.32%`) beat `additive` (`55.14%`, `+13.17 pp` mean), wrong key (`47.37%`), scrambled op (`32.38%`), no purchase (`62.04%`). **Critical caveat:** `fixed` (`68.40%`, utility `0.6488`) and `no_whitening` (`68.42%`, utility `0.6439`) matched or beat `joint`, with large domain skew (`d0: 90.02%`, `d1: 45.92%`, `d2: 46.44%`, `d3: 90.89%`). Do **not** assume dynamic growth or whitening helped yet.

---

## 1. Minimal Forward Model, Margin Condition, Counterexample & Identifiability

Grounded in the actual forward equations read on `anra-hexcore`:
- **`research/green/graft7.py` (`Graft.forward`):** `z_out(x) = z_shared(x) + delta_local(h, emb(x_idx))`, where `z_shared` is `parent` `log_p_unified[end, digits]` and `delta_local` is the CDCE donor logit correction.
- **`research/green/y8_donor.py` (`IndependentHeads._step`) & `anra/core/hexcore_state.py` (`HexCoreStateBlock`):**
  - Local routing scores: `s_{h,n} = (1/sqrt(d)) <q_h(s_t), k_n> * g_h^2`, `w = softmax(s)`.
  - State update: `s_{t+1} = sum_n mean_h(w_{h,n}) v_n` (or gated `alpha_t M(w_t) s_t + beta_t E_in x_t`).
  - Final decision: `l(x) = l_loc(x) + l_sh(x)`, `y_hat = argmax_c l_c(x)`.

1. **`[THEOREM]` Exact Margin Survival Condition:** Let `y* = argmax_c l_loc[c]` with local margin `gamma_loc = l_loc[y*] - max_{c != y*} l_loc[c] > 0`. Define shared adversarial spread `Delta_sh = max_{c != y*} (l_sh[c] - l_sh[y*]) <= 2 ||l_sh||_inf`.
   - **Necessary & sufficient:** `argmax_c (l_loc + l_sh) = y*` iff `gamma_loc > Delta_sh` (assuming unfavorable tie-breaking).
   - **Sufficient norm bound:** `gamma_loc > 2 ||l_sh||_inf` (verified: `0/1,000` violations in `v95_results.json`).
   - **`[CONDITIONAL]` Pre-readout perturbation:** If shared bias shifts state `s~ = s_loc + eta_sh` before an `L_R`-Lipschitz readout `R`, `gamma_loc > 2 L_R ||eta_sh||_2` suffices.
2. **`[COUNTEREXAMPLE]` Intact Local Mapping, Wrong Combined Output (exact rational test vector):**
   - `l_loc = [5, 3, 2]` (`y* = 0`, `gamma_loc = 2`), `l_sh = [0, 3, 0]` (`Delta_sh = 3 > 2`).
   - Combined `l_comb = [5, 6, 2]` → **`y_hat = 1 != 0`**! Scaling `l_sh` by `1/2` gives `Delta_sh = 3/2 < 2` → recovers **`y* = 0`**. At `l_sh = [0, 2, 0]`, exact tie `[5, 5, 2]`.
3. **`[THEOREM]` Final-Answer Non-Identifiability:** Observing only `y_hat` (or even full softmax `softmax(l_loc + l_sh)`) identifies **only the sum** `l_loc + l_sh`, never the decomposition `(l_loc, l_sh)`: for any shift vector `u`, `(l_loc - u, l_sh + u)` yields identical combined logits. Witness in `v95_results.json`: `u = [7/2, -7/2, 1]` flips the *apparent* local winner from `0` to `1` with zero change to combined output. Breaking this requires an independent intervention on `l_loc` or `l_sh`.
4. **Separating the Two V9.4 Observations (`[CONDITIONAL]`):**
   - *Obs A (`REPORT.md`, prompt-cited, `[UNVERIFIED-SOURCE]`):* Alternative readout recovered `576` cross & `384` long cases → consistent with intact internal `l_loc` suppressed by `l_sh` / wrong readout subspace.
   - *Obs B (`BILLION.md`, preserved summary):* Swapping last 4 instructions at `L=12` preserved first 8 (`94/96`), cutting to `L=8` destroyed them (`0/96`) → consistent with a **routing/addressing** shift (`Delta(i, L) = 4L - 3i`, Section 4).
   - **Smallest joint falsifier:** Apply Obs A's alternative readout to Obs B's cut-to-8 hidden states. Recovery ≈ `0/96` separates the two mechanisms; high recovery places Obs B downstream of addressing.

---

## 2. How Local Errors Compound With Depth (`[THEOREM]` + `[CPU-PROBE]`)

| Regime | Exact / Bound Formula | Required Assumption | Test Result (`v95_results.json`) | When the Bound Becomes Uninformative |
|---|---|---|---|---|
| **Independent discrete** | Exact: `1-(1-p)^L`; Union: `Lp` | i.i.d. step errors, no cancel | `p=0.05`: `L=4` (`0.186` vs `0.20`), `L=25` (`0.723` vs `1.25`), `L=40` (`0.872` vs `2.00`) | As soon as `Lp >= 1` (`L >= 20` at `p=0.05`, vacuous `>1`) |
| **Soft-state drift** | `sum_t delta_t prod_{j>t} lam_j` (`delta/(1-lam)` if `lam<1`) | Global Lipschitz `lam` & cap `delta` | `L=30, delta=0.08`: `lam=0.6` (`0.160 <= 0.20`), `lam=0.98` (`0.597 <= 4.00`), `lam=1.05` (`2.067 <= 5.315`) | Near `lam -> 1^-` or `lam > 1` once bound `> 2` (probability simplex diameter) |
| **Correlated routing** | Common shock: `P(any)=pi`; Sticky Markov (`q=0.80`): `1-(1-p)(1-r)^{L-1}` | Known latent correlation structure | `L=25, marg p=0.05`: i.i.d. `0.708`, common shock **`0.0495`**, sticky **`0.275`** (`exact 0.2631`). **Majority-3:** i.i.d. `0.00725` vs common shock **`0.05`**! | Independence overestimates `P(any)` by `14×` under common shock, yet **underestimates** majority-vote error by **`6.9×`**! |
| **Recovery (overwrite)** | Exact reset at step `k`: only steps `k+1..L` matter | Error cannot skip the reset address | `L=12, p=0.15`: no reset `0.858` vs step-6 overwrite **`0.623`** (`emp 0.632`) | Non-Markovian bug where a bad route skips the overwrite itself |

*(Context from literature: non-normal / finite-precision attention drift & depth limits align with RoPE/length analyses [Su et al. 2021; Press et al. 2022; Kazemnejad et al. 2023; Ruoss et al. 2023] and circuit-depth bounds on Transformers [Merrill & Sabharwal 2023].)*

---

## 3. Inference-Time Selector Without Labels: `MCCS` + Matched Sham

**Candidate (`Magneto/v95_campaign/v95_candidate_and_sham.py`):** `MarginCalibratedConsistencySelector` (`MCCS`) uses **zero ground-truth labels** at inference. Given pathway logits on original `x` and one label-preserving nuisance view `x~` (e.g., irrelevant trailing token change or secondary readout view):
$$U_k(x) = \min\!\big(\tilde{m}_k(x),\, m_{\text{cap}}\big) - \lambda_{\text{var}} \frac{D_{\text{JS}}(p_k(x)\,\|\,p_k(\tilde{x}))}{\ln 2}, \qquad \tilde{m}_k = \frac{z_{(1)} - z_{(2)}}{\tau_k}.$$
- **Why saturated margin matters (`[THEOREM]`):** An unbounded linear penalty fails against extreme shortcut spikes (`m = 20` beat `lam_over = 0.5`). Saturating at `m_cap = 3.0` with `lam_var = 5.0 > m_cap` **guarantees** no arbitrarily large brittle logit spike (`m = 1000` tested in `self_test()`) can beat an invariant local expert (`D_JS ≈ 0`).
- **Matched Sham (`MatchedPermutationSham`):** Identical FLOPs, config, and marginals; swaps `logits_loc_nuis <-> logits_sh_nuis` to break causal pathway-to-nuisance pairing.
- **Confidence-failure counterexample (`[COUNTEREXAMPLE]`, exact test vector in `v95_results.json`):** `y*=0`, `loc=[3.0, 1.5, 1.0]` (`nuis [2.9, 1.5, 1.0]`, max prob `0.7361`), `sh=[0.0, 20.0, 0.0]` (`nuis [20.0, 0.0, 0.0]`, max prob **`1.0`**). Raw confidence (cf. MSP [Hendrycks & Gimpel 2017], miscalibration [Guo et al. 2017]) picks **`shared` (`WRONG: class 1`)**; `MCCS` gives `U_loc = 1.4982` (`js = 0.000248`) vs `U_sh = -2.0` (`js = 0.693147`) and picks **`local` (`RIGHT: class 0`)**.

### CPU Benchmark (`[CPU-PROBE]`, `400` mixed episodes + `100` bad-nuisance adversarial episodes)
| Method | Overall (400) | Suppressed Old (150) | New Task (150) | **Bad Nuisance (100 — honest failure!)** |
|---|---:|---:|---:|---:|
| `shared_only` | `0.5600` | `0.0000` | `1.0000` | `1.0000` |
| `const_mix` (0.5/0.5) | `0.6125` | `0.0000` | `1.0000` | `1.0000` |
| `naive_conf` (raw max prob) | `0.6150` | `0.0000` | `1.0000` | `1.0000` |
| `random` | `0.6550` | `0.5400` | `0.6733` | `0.5700` |
| `local_only` | `0.7450` | `1.0000` | `0.3200` | `0.0000` |
| `matched_sham` | `0.8050` | `0.5400` | `1.0000` | `1.0000` |
| **`mccs_candidate`** | **`0.9950`** | **`1.0000`** | **`1.0000`** | **`0.0000`** |
| `diagnostic_oracle` (upper bound) | `1.0000` | `1.0000` | `1.0000` | `1.0000` |

**Honest failure condition:** When the chosen nuisance edit `x~` is **not** truly label-preserving (`Bad Nuisance`), `MCCS` drops to **`0.0000`** — strictly worse than `const_mix`! Elendril **must** validate label invariance of `x~` on held-out calibration inputs before using `MCCS` (and note shortcut learning context [Geirhos et al. 2020]).

---

## 4. Instruction Binding Separation Matrix (V9.4 Prompt Layout)

Causal-LM layout: `family(1) + start(2) + L * [op, a, b, '|'](4) + '?'(1) + (L-1) state bytes`. Query `q_i = 3 + 4L + i` predicts state `y_i` (`q_0` is `'?'`). Trained lag at `L_train = 12`: `Delta(i, 12) = 48 - 3i`.

| Perturbation (First 8 Sites Scored) | `T_abs` (`3 + 4i`) | `T_rel` (`q_i - (48 - 3i)`) | `T_sem` (true `O_i`) | Exact Collision / Separation |
|---|---|---|---|---|
| **P1: Suffix swap (`L=12`)** | `O0..O7` (PASS) | `O0..O7` (PASS) | `O0..O7` (PASS) | All 3 identical (rules out prompt-hash lookup only) |
| **P2: Prepend 1 `NOP` (`L=12→13`)** | `NOP, O0..O6` (FAIL) | **`O0..O7` (PASS)** | **`O0..O7` (PASS)** | **`T_rel == T_sem` collision!** Rules out `T_abs` |
| **P3: Append 4 ops (`L=12→16`)** | **`O0..O7` (PASS)** | `O4..O11` (FAIL) | **`O0..O7` (PASS)** | **`T_abs == T_sem` collision!** Rules out `T_rel` |
| **P4: Insert 1 `NOP` after `O2` (`L=13`)** | `O0,O1,O2,NOP,O3..O6` (FAIL) | `O1,O2,NOP,O3..O7` (FAIL) | **`O0..O7` (PASS)** | **Uniquely isolates `T_sem`!** |
| **P5: Prepend 4 filler bytes (`L=12`)** | `_, O0..O6` (FAIL) | **`O0..O7` (PASS)** | **`O0..O7` (PASS)** | Same as P2 at fixed `L=12` |

*(Verified verbatim in `v95_results.json` → `item4_binding_perturbation_matrix`. Using `P2` alone confuses `T_rel` and `T_sem`; using `P3` alone confuses `T_abs` and `T_sem`. You need `{P2, P3, P4}` together!)*

---

## 5. Exact Raw-Symbol Rule Enumerator & Ambiguity Controls (`Z_4 -> Z_4`)

Exhaustive exact enumeration across 3 declared hypothesis classes for target `add1_mod4 = (1, 2, 3, 0)`:

| Hypothesis Class | Size `|H|` | Min Teaching Size `k` | Witness Demos | Missing `x=3` after `[(0,1),(1,2),(2,3)]` |
|---|---:|---:|---|---|
| **Unrestricted `Z_4 -> Z_4`** | `256` | **`4`** | `[(0,1),(1,2),(2,3),(3,0)]` | `|VS| = 4`, pred **`{0, 1, 2, 3}` (MUST ABSTAIN!)** |
| **Bijections `S_4`** | `24` | **`3`** | `[(0,1),(1,2),(2,3)]` | `|VS| = 1`, pred `[0]` *(forced by bijection prior)* |
| **Affine mod 4** | `16` | **`2`** | `[(0,1),(1,2)]` | `|VS| = 1`, pred `[0]` *(forced by affine prior)* |

- **Even-only ambiguity control (Affine mod 4):** Observing `[(0,1), (2,3)]` leaves **`|VS| = 2`** (`[1,2,3,0]` and `[1,0,3,2]`), predicting **`{0, 2}`** on `x = 1`. An unconstrained missing mapping **must remain explicitly uncertain** — never force a single guess without declaring the inductive bias!

---

## 6. One Independent Idea: `DACC-k` (Bounded Discrete-Attractor Carry Cell)

Rather than importing the full MCK-4/5 stack, we nominate **one minimal primitive**: a `K`-state discrete-snapped carry register (optionally 3-lane with per-step majority refresh for heavy-tail shocks) instead of an unbounded soft-state KV cache.
- **Fair apples-to-apples CPU crossover (`[CPU-PROBE]`, identical noise `[-0.15, 0.15]` + `6%` uniform leak, 400 trials/depth):**
  - `L=4`: `direct_soft = 1.000`, `dacc1 = 1.000` *(tie at short depth)*
  - `L=8`: `direct_soft = 0.878`, **`dacc1 = 1.000`**
  - `L=16`: `direct_soft = 0.568`, **`dacc1 = 1.000`**
  - `L=32`: `direct_soft = 0.320`, **`dacc1 = 1.000`**
  - `L=64`: `direct_soft = 0.253` (chance `0.25`), **`dacc1 = 1.000`**
  - `L=128`: `direct_soft = 0.265`, **`dacc1 = 1.000`** (`dacc3_refresh` under `p=0.01`/step escape kicks: **`0.9575`**)
- **State & compute cost (`K=64`, fp32):** `dacc1` = **`256 B`** (`128×` smaller than `L=128, d=64` KV cache `32,768 B`); `dacc3` = **`768 B`** (`42.7×` smaller); **`O(K)`** per step (`O(1)` in depth `L`).
- **When NOT to use it (honest failure mode):** On stochastic beliefs (`p_true = 0.6`), snapping inflates Brier score **`0.00 -> 0.16`**. Never snap epistemic probabilities or dense non-sparse arithmetic (`mod 61`).

---

## 7. Formal Handoff Contract for Elendril V9.5 (Independently Rejectable)

- **Target repo / revisions:** `anra-hexcore` commit after `e369266`; pinned deps `Elendril=0bd08a06...` (or V9.4 `fead598` for frozen-checkpoint diagnostics), `gauntlet=55321e89...`, `palantiri=8cc53733...`, `hitchhiker=2ee42f37...`.
- **Two independent, low-cost V9.5 candidates (test separately — do NOT bundle!):**
  1. **`MCCS` readout selector** (`v95_candidate_and_sham.py`):
     - *Input shapes:* 4 float tensors `[B, C]` — `(l_loc(x), l_sh(x), l_loc(x~), l_sh(x~))`.
     - *Allowed info at inference:* **Zero ground-truth labels.** Only logits, calibration scalars `(tau_loc, tau_sh)` fit on a disjoint calibration split, and one label-preserving nuisance view `x~` (e.g., `P1`-style suffix swap or benign padding; validate invariance first).
     - *Cost:* `2×` inference forward pass if `x~` is run live (or `O(C)` logit arithmetic if dual views already exist).
     - *Rejection criterion:* **REJECT** if `MCCS` fails to beat BOTH `const_mix` AND `MatchedPermutationSham` across `>= 3` seeds on frozen V9.4 cross/long/cut-8 evaluations (`delta <= +0.02` or Holm-corrected across the full contrast family `p >= 0.05`), OR if it regresses in-distribution `L=12` accuracy by `> 1.0 pp`.
  2. **`DACC-k` discrete carry cell** (Section 6):
     - *Input shape:* discrete state logits `[B, K]` (optional `[B, 3, K]` for 3-lane refresh).
     - *Allowed info:* same step transition inputs as direct soft-state baseline; zero target leaks.
     - *Cost:* `O(K)` per step, `256 B` (`768 B` 3-lane) at `K=64` fp32.
     - *Rejection criterion:* **REJECT** if it fails to beat a direct soft-state update at `L in {16, 32, 64}` across `>= 3` seeds, OR hurts calibration/accuracy at `L <= 8` by `> 1.0 pp`, OR exceeds `1.25×` wall-clock latency of the direct baseline.
- **Smallest falsification tests for every unresolved claim:**
  1. *Do V9.4 `REPORT.md` and `BILLION.md` share a cause?* → Run `REPORT.md`'s alt readout on `BILLION.md`'s `L=8` hidden states (`0` GPU training).
  2. *Is V9.4 RoPE-lag bound (`T_rel`)?* → Run `{P1, P2, P3, P4}` from Section 4 on frozen V9.4 checkpoints (`0` GPU training).
  3. *Do `Mcore` growth/whitening earn cost?* → Wait for full Kaggle T4 run (`a243d574`); keep `fixed` & `no_whitening` controls.
  4. *Does `_run_g02` mis-adjust multiplicity?* → Fix `gauntlet/v4/testers.py:981` to pass the full family p-value vector (plus `n_seeds` from `evidence.py`) and re-score `magneto_smoke.json`.
- **Primary references cited (only where reasoning depends on them):** Su et al. (2021) *RoFormer*; Press et al. (2022) *ALiBi*; Kazemnejad et al. (2023) *Impact of Positional Encoding on Length Generalization*; Ruoss et al. (2023) *Randomized Positional Encodings*; Merrill & Sabharwal (2023) *Parallelism Tradeoff*; Geirhos et al. (2020) *Shortcut Learning*; Guo et al. (2017) *On Calibration of Modern Neural Networks*; Hendrycks & Gimpel (2017) *Baseline for Detecting Misclassified Examples*.
