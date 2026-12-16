# HEXCORE Gen C-V8 — Policy Observability, Factored Value-of-Computation & Multi-Sensor Decision Identifiability

**Date:** 2026-12-12  
**Response Base:** `research/v9/DECISION_IDENTIFIABILITY.md` (commit `da7b8f7`, Codex/Astra handoff) & Elendril V9/V9.1 results  
**Artifacts:** `proof_gen_c_v8_theorems.py`, `hexcore_voc_controller.py` (Donors `D20` & `D21`), `anra/core/hexcore_state.py` (`FactoredVoCActionHead`), `exp_v8_1`–`exp_v8_3`, `gauntlet_hexcore_v8_pack.py` (`HX14–HX16`)

---

## 1. Epistemic Contract & Critical Audit of `DECISION_IDENTIFIABILITY.md`

We audited every claim in `research/v9/DECISION_IDENTIFIABILITY.md` against our live repository and extended the four V9 findings with formal counterexamples, repairs, and 5-seed neural bridges:

1. **Confirmed & Repaired Our Own Bug (`DEF-23`):** `research/gen_c_v5_neural_bridge/exp_v5_4_curator_and_metacognition.mjs:280` indeed read hidden `regime === 3` inside its `QUERY_EVIDENCE` guard. We isolated `decidePublicOnly(obs)` over strictly public observations (with an explicit public `queryAvailable` action mask and comparative public VOI), re-verified `exp_v5_4` (`util=0.754`, `wrong=0.000`, `ce14Safe=1.000`, `9/9` V5 unit tests passing), and codified the paired reachable-observation falsifier as **`HX14`**.
2. **Confirmed `DEF-24` & Proved New Selection-Bias Trap (`CE-55`):** X9's `6,144/6,144` single-class positive stopping labels yield strictly negative BCE gradient everywhere (`dBCE/dh = sigmoid(h) - 1 < 0`), teaching zero VoC discrimination. However, simply switching to single-bank CRN rollouts and taking `max_j D_j` introduces an exact **`+1/4` positive optimism bias** (`CE-55`) on zero-advantage states. **Cure (Donor `D21a`):** Independent **Double-Bank CRN** (Bank 1 selects `j*`, Bank 2 evaluates unbiased `D_{j*}^{(2)}`) + margin masking + hard two-class balance gate (`HX15`).
3. **Extended Factored VoC (`D20`) & Exposed Multi-Sensor Obstruction (`CE-56`):**
   - On single-query tasks, `s_Q(h, c) = b_Q(h) - softplus(s)*c` guarantees strict single-crossing monotonicity (`1.000`), but **CE-only training does not guarantee calibration** (`CrossMAE = 12.94c`, `Regret = 1.29c`). Pairing the factored head with **pre-fee expected-value supervision** `[R, R_abs, (2p-1)R, -(2p-1)R]` + unit-slope calibration + strict opposite-label crossing hinge (`D20`) cuts novel-stake regret **10×** to **`0.13c`** (`NovelPair = 0.993`, `NovelFall = 0.993`, `CausalFlip = 1.000`).
   - **Critical Limitation Discovered (`CE-56`):** Linear single-query fee subtraction is **provably suboptimal** under 2 imperfect sensors with a shared budget `B`. On exact witness `p0=3/5, S1=(q=4/5, c=0.04), S2=(q=19/20, c=0.33), B=0.37`, myopic linear ranking selects the **wrong first sensor** (`S2`, `0.57 > 0.56`), whereas exact Bellman DP (`D21b`) picks **`S1` first**, stops when `S1` confirms, and buys `S2` conditionally only on contradiction, achieving **`1527/2500 = 0.6108`** (`+4.08c` over every one-shot linear policy!).
4. **Upgraded Variable-Stake Unit Acquisition to a Neural Transfer Bridge (`Theorem 54` / `CE-57`):**
   - Exact proof verifies fixed-prize `R=100` caps identifiability at **`90/201`** (`u >= 90` indistinguishable), while variable-stake bisection identifies **`201/201`** in `<= 8` offers (vs `0/201` for fair shared-schedule random offers at `k=8`).
   - On our 5-seed neural transfer bridge to **unseen stakes & unseen multipliers `w in {2,3,4}`**, we discovered that unregularized neural context encoders degrade under 5× OOD irrelevant price distractors (`0.947 -> 0.736`). Adding a **counterfactual distractor-invariance penalty** restores `0.923` transfer accuracy (`unitMAE = 2.80c`) and preserves `0.944` accuracy across mid-episode convention reversals (`u_1 -> u_2`), versus `0.543` no-context and `0.675` shuffled-outcome controls.

---

## 2. Proven Exact Mathematics (`proof_gen_c_v8_theorems.py`, 4/4 Verified in `Q`)

| Theorem / CE | Exact Statement & Rational Witness | Status |
|---|---|---|
| **Theorem 51 & CE-54** | Identical-$z$ minimax regret floor `min(a,b)/2`; V9 witness `P(A)=3/5, R=±1, R_abs=1/10, c in {4/100, 104/100}` -> `a=19/25, b=6/25` -> exact floor **`3/25 = 0.12`**. Pure `pi(o_t)` enforces `TV == 0`. | **[PROVEN-MATH]** |
| **Theorem 52 & CE-55** | Single-class BCE `dBCE/dh < 0` everywhere (`DEF-24`); CRN cuts world variance `2 -> 0`; single-bank `E[max(D1,D2)] = +1/4` optimism (`CE-55`) vs double-bank cross-fit **`E[D_{j*}^{(2)}] = 0`**. | **[PROVEN-MATH]** |
| **Theorem 53 & CE-56** | Factored head under pre-fee value calibration hits exact Bayes EVPI `c*(h) = R - max(R_abs, |2p-1|R)`. Under 2 sensors + shared budget `B=37/100`, myopic linear picks `S2` (`57/100`) while exact Bellman picks `S1 -> cond S2` (**`1527/2500 = 0.6108`**). | **[PROVEN-MATH]** |
| **Theorem 54 & CE-57** | For `g_u(w,f)=uw+f`, `u in {0..200}`, fixed prize `R=100` uniquely identifies at most **`90/201`** (`111` tail rules indistinguishable). Variable prize `R=k+10` uniquely identifies **`201/201`** in `<= 8` offers. | **[PROVEN-MATH]** |

---

## 3. Controlled 5-Seed Neural Bridge Results (`[41, 73, 109, 151, 197]`)

### Exp V8-1: Factored VoC, Novel-Stake Transfer (`{0.65, 1.45, 2.10, 3.20}`) & Causal Localization
| Method | Seen Pair | Novel Pair | Novel Fallback | Monotone | Crossover MAE | Realized Regret | Causal Units Flip |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cents_only_blind` (`CE-54`) | 0.000 | 0.000 | 0.679 | 0.079 | 136.06c | 50.51c | 0.000 |
| `raw_bytes_mlp` | 0.850 | 0.857 | 0.929 | 0.657 | 20.53c | 1.26c | 0.993 |
| `free_random_init` | 0.857 | 0.857 | 0.721 | 1.000 | 3.55c | 2.07c | 1.000 |
| `free_matched_init` (`[-ln2,0,0,0]`) | 0.857 | 0.857 | 0.714 | 1.000 | 3.65c | 2.17c | 1.000 |
| `factored_ce_only` | 0.857 | 0.857 | 0.857 | 1.000 | 12.94c | 1.29c | 1.000 |
| `factored_ce_plus_hinge` | 0.857 | 0.857 | 0.857 | 1.000 | 11.50c | 1.18c | 1.000 |
| **`factored_value_supervised` (`D20`)** | **1.000** | **0.993** | **0.993** | **1.000** | **5.87c** | **0.13c** | **1.000** |
| `cheap_fee_heuristic (c < 50c)` | 1.000 | 1.000 | n/a | 1.000 | n/a | 14.60c | n/a |

### Exp V8-2: Double-Bank CRN (`D21a`) & 2-Sensor Shared-Budget Bellman (`D21b`)
- **Part A (Stopping/Intervention Advantage):**
  - `legacy_single_class_bce` (`DEF-24`): balance gate `0.00` (rejected), held-out acc `0.572`, regret `9.22c`.
  - `indep_rng_single_bank`: null optimism `+0.6590`, acc `0.718`, regret `4.20c`.
  - `crn_single_bank_max` (`CE-55`): null optimism **`+0.2580`** (matches exact `+0.25`!), acc `0.893`, regret `0.61c`.
  - **`double_bank_crn_d21`**: null optimism **`+0.0100`**, balance gate `1.00`, acc **`0.908`**, regret **`0.54c`**.
- **Part B (2-Sensor Shared-Budget Inquiry, `CE-56`):**
  - `one_shot_no_query`: EV `24.00c`, regret `36.04c`.
  - `myopic_linear_fee_head`: EV `56.80c`, regret `3.24c`, reversal-zone 1st-action acc **`0.000`**!
  - `stale_obs_control`: EV `-5.60c`, regret `65.64c`.
  - **`neural_recurrent_bellman_voc`**: EV **`59.93c`**, regret **`0.10c`**, reversal-zone regret **`0.00c`**, 1st-action acc **`1.000`** (exact DP ceiling: `60.04c`).

### Exp V8-3: Variable-Stake Unit Acquisition & Neural Transfer Bridge (`w in {2,3,4}`, Unseen Stakes)
- **Identifiability at `k=8` offers:** `fixed_prize_active` `89/201` (`CE-57`), `variable_stake_random` `0/201` (shared non-adaptive schedule), **`variable_stake_active_bisection`** **`201/201`**.
- **Neural Transfer Accuracy (Unseen Stakes & Multipliers):**
  - `no_context_control`: `0.543` (`MAE 55.24c`) | `shuffled_outcome_control`: `0.675` (`MAE 34.49c`) | `fixed_prize_transfer`: `0.733` (`MAE 17.24c`)
  - `neural_unreg_distractor_shift` (5× OOD distractors): `0.736` (`MAE 12.21c`)
  - **`neural_invariant_variable_stake`**: **`0.947`** (`MAE 2.68c`)
  - **`neural_invariant_distractor_shift`**: **`0.923`** (`MAE 2.80c`)
  - **`neural_invariant_conv_reversal`**: **`0.944`** (`MAE 2.78c`)
  - `exact_bisection_ceiling`: `1.000` (`MAE 0.00c`).

---

## 4. GAUNTLET Verification (`HX14–HX16`, `3/3` Dual-Gate PASS; Suite Total `16/16`)
- **`HX14 [T1]`:** Catches `DEF-23` leaky hidden-regime policy (`TV = 1.0`), verifies `D20` `StrictPublicMetacognitivePolicy` (`TV = 0.0`).
- **`HX15 [T1]`:** Catches `DEF-24` single-class stopping BCE & `CE-55` `+0.25` single-bank optimism, verifies `D21a` unbiased `0.0` cross-fit & two-class gate.
- **`HX16 [T2]`:** Catches `CE-54` blind minimax floor (`0.12`) & `CE-56` myopic first-sensor reversal (`S2` vs `S1`), verifies `D20` factored VoC calibration + causal units-swap flip & `D21b` exact `0.6108` Bellman DP.

---

## 5. Honest Remaining Open Problem (Unresolved — Requires GPU Runs)
All Gen C-V8 neural bridges ran on compact CPU MLPs with explicit/structured context encoders. **Replicating `D20` (`FactoredVoCActionHead` now wired opt-in in `anra/core/hexcore_state.py`) and `D21` (`DoubleBankCRN` + `BellmanMultiSensorVoC`) inside full multi-million-parameter text-token backbones (Elendril S9/S20/S50) over raw byte/BPE price strings and multi-turn noisy tool calls remains `[UNRESOLVED-RESEARCH]` pending GPU training.**
