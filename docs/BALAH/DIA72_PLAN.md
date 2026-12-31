# DIA-72 | Shared-Noise Complete-Table BMA & Noise-Aware Active Experimentation

31 December 2026. Registered local CPU development study following [DIA-71](DIA71.md). Zero changes to `gauntlet/`, `anra_v5/`, or prior DIA-69/70/71 benchmarks or defaults. No sealed confirmation or general intelligence claim.

## Scientific motivation

DIA-71E left two open bottlenecks after improving exact group visit rates to 80.42% on 160 unfamiliar rules:
1. **Readout bottleneck:** `Nova.predict` collapses posterior mass over candidate groups into per-column inclusion logits $z_i = \operatorname{logit}(P(i \in S \mid D))$ and feeds them to a fixed weighted-Hamming smoother over raw observations. Under 15% flips, 229 of 334 visits still missed the exact input ranking; even on clean data, marginal collapse discards higher-order table structure.
2. **Noise-aware active questioning bottleneck:** Across DIA-63, DIA-69 (−5.88 pp), and DIA-70 (−4.76 pp), counterexample-driven active questioning collapsed below equal-label passive sampling under 15% label flips because a single corrupted bit can fabricate a causal witness.

## Mathematical specification (frozen before opening fresh worlds)

- **Shared-noise grid & prior (Noisy-Boolean Complete-Table BMA):**
  - $\epsilon \in \text{EPS\_GRID} = (10^{-4}, 0.01, 0.03, 0.06, 0.10, 0.15, 0.20, 0.25, 0.30)$.
  - Prior $P(\epsilon) \propto (0.25, 0.14, 0.14, 0.13, 0.11, 0.09, 0.06, 0.05, 0.03)$ (point mass at near-clean plus decaying noise mass).
  - For each candidate group $S$ of order $k \in \{1, 2, 3, 4\}$ with prior $P(S) \propto 1/\binom{d}{k}$ and each cell address $a \in \{0, \dots, 2^k - 1\}$ holding $(n_0, n_1)$ counts of label $(0, 1)$, the marginal log-likelihood of a single noisy-Boolean cell is:
    $$\log P(n_0, n_1 \mid \epsilon) = \log\!\left[\tfrac{1}{2}\!\left((1-\epsilon)^{n_1}\epsilon^{n_0} + \epsilon^{n_1}(1-\epsilon)^{n_0}\right)\right].$$
  - Clean cell posterior: $P(f_S(a)=1 \mid n_0, n_1, \epsilon) = \sigma\!\left((n_1 - n_0)\log\tfrac{1-\epsilon}{\epsilon}\right)$.
  - Joint posterior: $w_{\epsilon, S} \propto P(\epsilon) P(S) \prod_a P(n_{0,a}, n_{1,a} \mid \epsilon)$.
  - **Empty-cell backoff:** when $n_0 + n_1 = 0$ on a query cell, fall back to weighted Hamming using exact inclusion probabilities $P(i \in S \mid D) = \sum_{\epsilon, S: i \in S} w_{\epsilon, S}$.
- **Beta(1/2, 1/2) Complete-Table BMA control:** identical group prior and `lookup(n)` log-evidence from DIA-70/71, predicting $(n_1 + 0.5)/(n_0 + n_1 + 1)$ directly over complete candidate tables (no Hamming collapse).
- **Exact Noise-Aware Active Acquisition (on noisy label probability $q_{S,\epsilon}(x) = (1-\epsilon)p_{S,\epsilon}(x) + \epsilon(1-p_{S,\epsilon}(x))$):**
  - `eig_full`: $I(Y(x); S, \epsilon, f_S \mid D) = H_2(\mathbb{E}_{S,\epsilon}[q_{S,\epsilon}(x)]) - \mathbb{E}_{S,\epsilon}[H_2(\epsilon)]$. Values both structure identification and empty/ambiguous cell resolution under shared noise.
  - `eig_struct`: $H_2(\mathbb{E}_{S,\epsilon}[q_{S,\epsilon}(x)]) - \mathbb{E}_{S,\epsilon}[H_2(q_{S,\epsilon}(x))]$. Targets structure disagreement only.
  - `eig_hybrid`: `eig_full + eig_struct`.
- **Echo-safe & early-stopping controls:**
  - `allow_repeat=False` forbids re-querying any previously observed exact 16-bit row (so under echo corruption, acquisition queries *distinct* 16-bit rows mapping into the same ambiguous cell).
  - `stop_eig > 0` halts active querying early once $\max_x \text{EIG}(x) < \tau$ bits ($\tau \in \{0.05, 0.10\}$).
- **Changepoint detection (`bma_changepoint`):** compares whole-history Shared-$\epsilon$ Noisy-Boolean log-evidence against the average product over candidate splits $(16, 24, 32, 40, 48, 56, 64, 72, 80)$, equal prior on no-change vs one-change, selecting the highest-evidence suffix when one-change wins.

## Fresh disjoint seed blocks (16 binary inputs, 64 disjoint clean test queries)

- **DIA-72A (`fixed_readout`):**
  - Panel A1: 160 unfamiliar 4-input rules paired at 0% and 15% flips (320 worlds, seeds `851000000..851000159`).
  - Panel A2: 144 mixed-family worlds (6 DIA-70 families + `novel`, 0% and 15% flips, seeds `852000000+`).
  - Verifiers: `beta_hamming`, `beta_table_bma`, `noisy_bma_raw` (no backoff), `noisy_bma` (with backoff), held fixed across `exhaustive` (2,516), `adaptive_pair` (frozen `Nova71-20261231/models/pair-{7001,7013,7027}` if present), `adaptive_energy` (zero learned weights, $\le 382$), and `oracle_injected` (diagnostic upper bound injecting the true group if missed).
- **DIA-72B (`active_noise`):**
  - 108 fresh worlds: 6 families (`parity3`, `parity4`, `reuse`, `cascade`, `fork`, `novel`) $\times$ 3 noise levels (`0%`, `15%`, `30%`) $\times$ 6 worlds/cell (seeds `853000000+`).
  - Budget: 48 initial observations + 24 queried labels = 72 total labels across all arms (`init48_bma`, `passive72_old`, `passive72_bma`, `legacy_active72`, `sparse_eig_full`, `dense_eig_full`, `dense_eig_struct`, `dense_eig_hybrid`, and negative control `shuffled_bma`).
- **DIA-72C (`stressors`):**
  - C1 Echo vs independent noise: 60 novel 4-input worlds at 15% flips (seeds `854000000+`), comparing `passive72_bma`, `eig_full_repeat`, and `eig_full_distinct`.
  - C2 EIG early stopping: 60 novel 4-input worlds paired 0% and 15% flips (seeds `854500000+`), comparing full 24-query `eig_full` vs $\tau = 0.05$ and $\tau = 0.10$ bits.
  - C3 Unmarked context switches: 72 paired stable/switched 96-row worlds at 15% flips (seeds `855000000+`), comparing `full_history_bma`, `recent48_bma`, `bma_changepoint`, and `beta_changepoint`.

## Registered pass / hold criteria

- Intervals: 5,000-resample paired 95% percentile world bootstraps.
- Active breakthrough (`ADOPT_RESEARCH_DEFAULT` for active experimentation) requires a strictly positive 95% lower bound for `dense_eig_full` minus equal-label `passive72_bma` on **both** clean (0%) and 15% noisy panels in DIA-72B, and no individual family declining by more than 2 pp versus `passive72_bma`.
- Otherwise mark `HOLD`, report all tradeoffs and negative controls honestly, and keep existing repository defaults unchanged.
- All raw receipts, compressed trials, platform logs, and checkpoints stay outside Git in `../Nova72-20261231`.
