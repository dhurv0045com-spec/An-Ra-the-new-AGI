# DIA-74 | Fast Tier-2 Gating, Zero-Correlation 6-Input Retrieval & High-Power Active Confirmation

31 December 2026. Registered local CPU development study following [DIA-73](DIA73.md). Zero changes to `gauntlet/`, `anra_v5/`, `experiments/nova/bma.py`, `experiments/nova/hbma.py`, or prior DIA-69/70/71/72/73 benchmarks or defaults. No sealed confirmation or general intelligence claim.

## Scientific motivation

DIA-73 passed 3 of 4 pre-registered criteria: `IncrementalBMA` hit `4.005×` speedup with `0.0` EIG diff (`c1`), normalized 3-tier `hier_bma` gained `+13.22 pp` clean and `+8.66 pp` at `15%` flips on higher-order families (`c2`), and controls/integrity passed (`c4`). Three specific gaps remained:
1. **Zero-correlation blind spot in Tier 3 (`comp`):** Correlation-based latent gate selection misses 6-input circuits where every individual 2-input gate has zero marginal correlation with `y` (such as `parity6` and 3-way XOR of gates `xor_gates6`).
2. **Tier-2 (`gated`) runtime bottleneck:** `active96_hier_eig` took `1,948.9 ms` median versus `288.1 ms` for `IncrementalBMA` because `_fit_tier2_gated` built full `(E, 4090)` conditional tables for all 16 gates including zero-weight ones.
3. **Statistical power on `c3`:** With only 6 reps/cell (`84` worlds), `active96_hier_eig` doubled 15%-noise perfect worlds (`23.8% → 57.1%`) and led echo by `+7.16 pp` `[−0.002, 13.80]`, yet mean-accuracy CIs vs `passive96_hier` spanned zero.

## Mathematical specification (frozen before opening fresh worlds)

### 1. Fast Tier-2 Gating (`fit_tier2_fast` / `eval_tier2_fast`)
- Evaluates the exact same strictly normalized `L15_3` depth-1 split posterior $w_{g,\epsilon} \propto P(\epsilon) P(D_0 \mid \epsilon) P(D_1 \mid \epsilon) / 16$ as DIA-73.
- Computes per-branch counts with `int32` addressing and a single `np.add.reduceat` per side.
- Folds `w2[g]` **only** for gates with $\sum_\epsilon w_{g,\epsilon} \ge 10^{-7}$ directly into four `(4090,)` vectors `(p0_sum, q0_sum, p1_sum, q1_sum)` via contiguous per-order `np.einsum("eg,egc->gc", ...)`. Exact `< 1e-12` parity vs DIA-73 `_fit_tier2_gated`.

### 2. Meet-in-the-Middle Retrieval for Zero-Correlation 6-Input Circuits (`retrieve_comp_xor`)
- Precomputes all $\binom{16}{4} = 1,820$ quadruples `QUADS` and their 3 disjoint unordered pairings `QUAD_PAIR_IDS` `(1820, 6)`.
- Over `n_slices = 48` deterministic random subsets of `slice_len = 16` observations (`seed = 74074 + N`, using `14` when `32 <= N < 64`), hashes complement-invariant `slice_len`-bit signatures:
  - `q_keys`: parity of each 4-column quadruple `x[:, q0] ^ x[:, q1] ^ x[:, q2] ^ x[:, q3]`.
  - `f_keys`: each of the 600 latent 2-input gates XORed with `y`.
- Builds a dictionary over the 600 `f_keys` and matches disjoint `(fi, qi)` pairs (`p0 not in qc and p1 not in qc`), counting exact slice hits `triple_hits[(fi, qi)]`.
- If the top triple satisfies `hits >= min_hits` (`min_hits = 3`), `select_diverse_mi_retrieved` chooses the disjoint pairing `(p1, p2)` of `QUADS[qi]` maximizing exact 1-feature Noisy-Boolean marginal log-likelihood `pair_score[p1] + pair_score[p2]`, puts `[fi, p1, p2]` first (3 distinct unordered pairs), and fills the remaining 9 slots with top-MI distinct pairs.
- Exact 1-feature Noisy-Boolean marginal log-likelihood replaces Pearson correlation in Tier 3 (`ll_tab[:, n0_f0, n1_f0] + ll_tab[:, n0_f1, n1_f1] + LOG_EPS_PRIOR`, log-sum-exp over `E = 9`).
- Same conservative full-space prior $\log\!\left(\binom{616}{k} - \binom{16}{k}\right) + \log 3$ as DIA-73, pure-raw groups masked (`-1e18`).

### 3. Unified `hierarchical_bma_v2` & `active_discover_hier_v2`
- Default tier prior `(0.55, 0.25, 0.20)` over `(flat, gated, comp)`.
- Echo-safe active discovery (`allow_repeat=False`, strictly disjoint from `exclude_rows`), `IncrementalBMA` updated every step for Tier 1, `fit_tier2_fast` + `_fit_tier3_v2` refreshed every `refresh_every = 4` steps (and once post-loop), with retrieval enabled once `N >= 32`.

## Fresh disjoint seed blocks (16 binary inputs, 64 disjoint clean test queries)

- **DIA-74A (`74a` — Speed/parity & zero-correlation 6-input):**
  - Speedup/parity: 20 `cascade` `15%` worlds (`881000000..881000019`, `48 + 48 = 96` labels), comparing `active_discover_hier_v2` vs DIA-73 `active_discover_hier` and `fit_tier2_fast` vs `_fit_tier2_gated`.
  - Zero-correlation circuits: 48 fresh worlds (`881500000+`, `parity6` + `xor_gates6` × `{0%, 15%}` × `12` reps), comparing `flat_bma`, `hier_v1_corr`, `hier_v2_retrieved`, `active96_hier_v2`, and `shuffled_v2`.
- **DIA-74B (`74b` — High-power noisy active confirmation):**
  - 144 fresh `15%`-flip worlds (`882000000+`, 6 families `novel`, `fork`, `cascade`, `major_pairs`, `unseen_gated6`, `unseen_comp6` × `24` reps = 96 higher-order + 48 guard worlds), `48 + 48 = 96` labels, `allow_repeat=False`. Arms: `passive96_flat`, `passive96_hier_v2`, `active96_flat_eig`, `active96_hier_v2`, `shuffled_hier_v2`.
- **DIA-74C (`74c` — Higher-order echo confirmation):**
  - 48 fresh `15%`-echo worlds (`883000000+`, `cascade` + `major_pairs` × `24` reps), `48 + 48 = 96` labels, `allow_repeat=False`. Arms: `passive96_hier_v2`, `active96_hier_v2`.

## Pre-registered `ADOPT_HIERARCHICAL_V2_RESEARCH_DEFAULT` vs `HOLD` criteria

Intervals: 5,000-resample paired 95% percentile world bootstraps. All four criteria must pass for `ADOPT_HIERARCHICAL_V2_RESEARCH_DEFAULT`; otherwise `HOLD`:
1. **`c1` (Speed, parity & zero-corr retrieval):** `fit_tier2_fast` matches DIA-73 `_fit_tier2_gated` within `< 1e-12`, `active_discover_hier_v2` achieves `>= 1.5×` median speedup over DIA-73 `active_discover_hier`, AND `hier_v2_retrieved − hier_v1_corr` has strictly positive 95% LB on pooled `parity6` + `xor_gates6` at **both** `0%` and `15%` noise.
2. **`c2` (High-power noisy active confirmation, DIA-74B):** `active96_hier_v2 − passive96_hier_v2` has strictly positive 95% LB overall (144 worlds) **and** on the 96 pooled higher-order worlds, AND `active96_hier_v2 − active96_flat_eig` has strictly positive 95% LB overall.
3. **`c3` (Echo confirmation, DIA-74C):** `active96_hier_v2 − passive96_hier_v2` has strictly positive 95% LB across the 48 higher-order `15%`-echo worlds.
4. **`c4` (Controls & integrity):** `shuffled_v2` and `shuffled_hier_v2` inside `[45%, 55%]`, cold replay `< 1e-6`, and GAUNTLET Stage 2 logs `0` `ADAPTER_ERROR`s.

All raw receipts, platform logs, and compressed world files stay outside Git in `../Nova74-20261231`.
