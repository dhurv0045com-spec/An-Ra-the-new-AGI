# DIA-73 | Fast Incremental Exact BMA & Hierarchical Compositional Active Discovery Beyond Order 4

31 December 2026. Registered local CPU development study following [DIA-72](DIA72.md). Zero changes to `gauntlet/`, `anra_v5/`, `experiments/nova/bma.py`, or prior DIA-69/70/71/72 benchmarks or defaults. No sealed confirmation or general intelligence claim.

## Scientific motivation

DIA-72 solved the weighted-Hamming readout collapse and broke the noise-active barrier (`dense_eig_full` beat equal-label `passive72_bma` by `+2.95 pp` at `15%` flips and `+7.47 pp` at `30%` flips; `eig_full_distinct` neutralized echo corruption by `+8.59 pp`), but left two concrete bottlenecks:
1. **Unbatched latency:** `noisy_bool_bma` and `eig_scores` recompute full `(N, 2516)` bit addresses and `bincount` cell counts from scratch on every active query (`624.8 ms` median per 24-query world at `15%` noise).
2. **Order-≤4 representational ceiling:** On mixed families containing 6-input rules (`cascade`, `major_pairs`), flat order-≤4 BMA misattributes higher-order structural mismatch to label noise (`eps_hat = 0.0429` on clean data), limiting accuracy well below exact rule recovery.

## Mathematical specification (frozen before opening fresh worlds)

### 1. Exact normalized group prior & `IncrementalBMA`
- Noise grid & prior: unchanged from DIA-72 (`EPS_GRID`, `EPS_PRIOR`, `H_EPS`).
- Strictly normalized group prior: for a group list of orders $k \in \{1, \dots, K\}$,
  $$\log P(S) = -\log\binom{d}{k} - \log K,$$
  so $\sum_S P(S) = 1.0$ strictly (preventing unnormalized multi-tier evidence bias).
- `IncrementalBMA` maintains `(neg, pos, ll_e, p1_vals, q1_vals)` across all `ncell` cells and `E = 9` noise levels. Each observation `(x_row, y_bit)` updates only `ng` addresses in $O(ng \cdot E)$:
  - `ll_e += ll_tab[:, n0', n1'] - ll_tab[:, n0, n1]`,
  - `p1_vals[:, a_new]` and `q1_vals[:, a_new]` updated in place,
  - Predictions & `eig_full` fold `w_eg[:, act]` × `p1_vals`/`q1_vals` once into a single vector (eliminating the inner `E`-loop over candidate/query rows). Active-group pruning uses `w_g > 1e-14` in exact mode so omitted mass is `< 3e-11` (`< 1e-10` parity).

### 2. Three-tier Hierarchical Compositional BMA (`hierarchical_bma`)
- **Tier 1 (`flat`):** Strictly normalized order-1..4 BMA over 16 raw inputs.
- **Tier 2 (`gated`):** Depth-1 branch on gate bit $x_g$ ($g \in \{0,\dots,15\}$, requiring $\min(|D_0|, |D_1|) \ge 4$), fitting strictly normalized order-1..3 BMA on each branch over the 15 remaining columns under a *shared* flip rate $\epsilon$:
  $$\log P(D \mid g, \epsilon) = \log P(D_0 \mid \epsilon) + \log P(D_1 \mid \epsilon) - \log 16.$$
  Joint posterior $w_{g,\epsilon} \propto P(\epsilon) P(D \mid g, \epsilon)$ weights both clean `p_2` and noisy `q_2`.
- **Tier 3 (`comp`):** All $\binom{16}{2} = 120$ unordered pairs × 5 Boolean gate equivalence classes (`a^b`, `a&b`, `a&~b`, `~a&b`, `~a&~b`) = 600 latent binary features. Using *training rows only*, keep the single highest-`|corr(f, y)|` gate per unordered pair (pair-diverse selection), pick top `12` distinct pairs + top `4` raw inputs (`16` features), fit order-1..3 BMA masking pure-raw groups (`-1e18`), and apply the exact full-space combinatorial penalty:
  $$\log P(S_{\text{comp}}) = -\log\!\left(\binom{616}{k} - \binom{16}{k}\right) - \log 3.$$
- **Tier combination:** Default tier prior `(0.55, 0.25, 0.20)` over `(flat, gated, comp)`, renormalized when ablating subsets (`("flat",)`, `("flat","gated")`, `("flat","comp")`, `("flat","gated","comp")`).
- **Hierarchical noise-aware EIG:** `q_hier(x) = sum_t w_t q_t(x)`, `noise_floor_hier = sum_t w_t (eps_post_t @ H_EPS)`, and
  $$\text{EIG}_{\text{hier}}(x) = \max\!\left(0,\; H_2(q_{\text{hier}}(x)) - \text{noise\_floor}_{\text{hier}}\right).$$
  Default active mode is echo-safe distinct rows (`allow_repeat=False`, strictly disjoint from `exclude_rows`). Tier 1 updates incrementally every step; Tier 2/3 refresh every `refresh_every = 4` steps (and once post-loop).

## Fresh disjoint seed blocks (16 binary inputs, 64 disjoint clean test queries)

Seven families:
- **Order-≤4 guards (3):** `novel` (unfamiliar 4-input random table), `parity4`, `fork`.
- **Higher-order (4):** `cascade`, `major_pairs`, `unseen_gated6` (random 7-input depth-1 branch over two 3-input tables), `unseen_comp6` (three distinct 2-input gates feeding a random 3-input table).

Seed blocks (disjoint from all prior DIA studies):
- **DIA-73A (`73a` — Exact parity & speedup):** 30 fresh `novel` worlds (`871000000..871000029`, 15% flips, 24-step dense `eig_full_distinct`). Compares `IncrementalBMA` exact mode vs DIA-72 `active_discover_bma`.
- **DIA-73B (`73b` — Hierarchical passive scaling):** 168 fresh worlds (`872000000+`, 7 families × `{N=48, N=96}` × `{0%, 15%}` × 6 reps). Arms: `flat_bma`, `gated_bma` (T1+T2), `comp_bma` (T1+T3), `hier_bma` (T1+T2+T3), and negative control `shuffled_hier`.
- **DIA-73C (`73c` — Active vs passive at N=96 & echo stressor):**
  - Main active suite: 84 fresh worlds (`873000000+`, 7 families × `{0%, 15%}` × 6 reps, `48 + 48 = 96` labels, `allow_repeat=False`). Arms: `init48_flat`, `init48_hier`, `passive96_flat`, `passive96_hier`, `active96_flat_eig`, `active96_hier_eig`, and `shuffled_hier96`.
  - Echo stressor: 24 fresh higher-order worlds (`874000000+`, `cascade` + `major_pairs` × 12 reps, `15%` echo noise, `48 + 48 = 96` labels, `allow_repeat=False`) comparing `passive96_hier` vs `active96_hier_eig`.

## Pre-registered `ADOPT_HIERARCHICAL_RESEARCH_DEFAULT` vs `HOLD` criteria

Intervals: 5,000-resample paired 95% percentile world bootstraps. All four criteria must pass for `ADOPT_HIERARCHICAL_RESEARCH_DEFAULT`; otherwise `HOLD`:
1. **Speed & parity (DIA-73A):** `IncrementalBMA` exact mode matches DIA-72 `eig_scores` within `< 1e-10` max abs diff AND achieves `>= 3.0×` median speedup on 24-step dense active discovery.
2. **Hierarchical passive gain without guard regression (DIA-73B, `N=96`):** `hier_bma − flat_bma` has strictly positive 95% LB on pooled higher-order families (`cascade`, `major_pairs`, `unseen_gated6`, `unseen_comp6`) at **both** `0%` and `15%` noise, AND no order-≤4 guard (`novel`, `parity4`, `fork`) drops by `> 1.5 pp`.
3. **Hierarchical active gain (DIA-73C, `N=96`):** `active96_hier_eig − passive96_hier` has strictly positive 95% LB at `15%` noise **and** overall, AND `active96_hier_eig − active96_flat_eig` has strictly positive 95% LB overall.
4. **Controls & integrity:** `shuffled_hier` and `shuffled_hier96` land inside `[45%, 55%]`, cold replay passes (`< 1e-6`), and GAUNTLET Stage 2 logs `0` `ADAPTER_ERROR`s.

All raw receipts, platform logs, and compressed world files stay outside Git in `../Nova73-20261231`.
