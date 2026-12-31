# DIA-78 Pre-Registered Plan: Breaking the $2^{64}$ Wall via Neuro-Bayesian Self-Distillation, Recursive Self-Improvement & `WideSkillBank`

**Status:** Pre-registered before any training or evaluation worlds are generated (`2027-01-01`, `BALAH / Janus Nova`, starting from `HEAD = 03f05db6`).  
**Prior research default:** `DIA-74` `experiments/nova/hbma_v2.py` (`ADOPT_HIERARCHICAL_V2_RESEARCH_DEFAULT`, exact $D \le 16$ ceiling).  
**Unmodified prior modules:** `bma.py`, `hbma.py`, `hbma_v2.py`, `meta_hbma.py`, `continual_hbma.py`, `continual_hbma_v2.py`, and `model.py`.

## Scientific Question

Exact Bayesian Model Averaging (`hbma_v2` / `meta_hbma`) operates strictly on `D = 16` binary inputs because enumerating subsets scales combinatorially (`comb(64, 4) = 635,376` groups, `2^{64} = 1.84 × 10^{19}` states).

**Can a variable-width permutation-equivariant Neural Scout (`NovaScoutV2`), trained purely via System-2 causal bit-sensitivity self-distillation on `D = 16` (zero oracle wire labels!) and recursively self-improved on its own System-2-verified `D = 32` discoveries (`Gen-1`), generalize zero-shot to `D = 64` ($1.84 \times 10^{19}$ states) — solving noisy 15% higher-order & zero-marginal rules and enabling non-forgetting `A→B→A` continual memory via `WideSkillBank`?**

## Benchmark Families (`WIDE_FAMILIES`)

Each family embeds a Boolean rule on a random subset of `k` disjoint wire indices inside `D ∈ {16, 32, 64}` binary inputs with `15%` symmetric Bernoulli label flips:
1. `novel`: arbitrary order-3..4 nonlinear Boolean function.
2. `parity3`: `x_a ^ x_b ^ x_c` (zero 1st- and 2nd-order marginals!).
3. `xor_pair_and`: `(x_a ^ x_b) & (x_c ^ x_d)` (zero 1st-order marginals!).
4. `cascade`: 5–6 wire depth-2 circuit (`(x_a & x_b) ^ (x_c & (x_d | x_e))` or variant).
5. `major_pairs`: `maj3(x_a ^ x_b, x_c ^ x_d, x_e ^ x_f)` (6 wires, zero 1st-order marginals!).
6. `unseen_gated6`: 6–7 wire conditional gated circuit (`if x_g: f1 else: f2`).

## Fresh Disjoint Seed Blocks & Hardware Policy

- **Hardware:** RTX 4050 Laptop GPU (`cuda`, PyTorch `2.11.0+cu128`) strictly for Walsh feature computation and bounded neural training (`< 3 min` GPU compute, peak VRAM `< 2.5 GB`, abort if temp `> 82°C`). Single-threaded CPU (`OMP_NUM_THREADS=1`) for System-2 BMA.
- **Raw artifacts (OUTSIDE Git):** `C:\Users\ankit\Downloads\An-Ra-the-new-AGI-1\Nova78-20261231`.

| Stage / Part | Seed Block | Design |
|---|---|---|
| `D=16` Self-Distillation Corpus | `920100000 + i` | `480` structured (6 families × 80) + `120` fair `Bernoulli(0.5)` noise = **600 worlds** (targets from System-2 causal bit-sensitivity; zero oracle wire labels!) |
| `D=32` Recursive Self-Discovery (`Gen-1`) | `920500000 + i` | `240` unlabeled structured + `60` fair `Bernoulli(0.5)` noise = **300 worlds** (kept iff `w_null < 0.25` structured or `> 0.75` noise) |
| **DIA-78A (`D=32`)** | `921000000 + fi * 10000 + rep` | 6 families × 12 reps = **72 noisy 15% worlds + 72 fair `Bernoulli(0.5)` controls** (`48 + 48 = 96` echo-safe labels) |
| **DIA-78B (`D=64` ZERO-SHOT)** | `922000000 + fi * 10000 + rep` | 6 families × 12 reps = **72 noisy 15% worlds + 72 fair `Bernoulli(0.5)` controls** (`48 + 48 = 96` echo-safe labels) |
| **DIA-78C (`D=64` `WideSkillBank`)** | `923000000 + fi * 10000 + rep` | 4 higher-order families (`parity3`, `xor_pair_and`, `major_pairs`, `unseen_gated6`) × 6 pairs = **24 paired `A→B→A` vs `A→B→C` streams (48 runs)**; **matched `16+16` chunk schedules** in both fresh and bank arms! |

## Pre-Registered Adoption Criteria (`4/4` Required)

Verdict is **`ADOPT_NEURO_BAYESIAN_SCALE_DEFAULT`** if and only if all 4 criteria pass on fresh `921M..923M` worlds; otherwise **`HOLD`**.

1. **`c1_d32_breakthrough` (DIA-78A, `D=32`):**
   - `neuro_g0_active - mi16_active` lower 95% paired CI `> +10.0 pp`.
   - `neuro_g0_active - random16_bma` lower 95% paired CI `> +20.0 pp`.
   - `neuro_g0_active` top-16 true-wire recall `>= 85.0%`.
2. **`c2_d64_zeroshot_scale` (DIA-78B, `D=64` ZERO-SHOT):**
   - `neuro_g1_active - mi16_active` lower 95% paired CI `> +15.0 pp`.
   - `neuro_g1_active - neuro_g1_passive` lower 95% paired CI `> +2.0 pp`.
   - `neuro_g1_active` mean accuracy `>= 80.0%`.
   - No recursive self-distillation regression: `neuro_g1_active - neuro_g0_matched_active` lower 95% paired CI `>= -1.5 pp`.
3. **`c3_d64_continual_skillbank` (DIA-78C, `D=64`):**
   - Returning `A→B→A` `wide_skillbank_active64 - fresh_neuro_active64` lower 95% paired CI `> +8.0 pp`.
   - Returning `A→B→A` `wide_skillbank_passive32 - fresh_neuro_passive32` lower 95% paired CI `> +10.0 pp`.
   - Novel `A→B→C` final false-recall rate `<= 5.0%` AND `wide_skillbank_active64 - fresh_neuro_active64` lower 95% paired CI `>= -1.5 pp`.
4. **`c4_integrity_and_gauntlet`:**
   - Both `bernoulli32_neuro` and `bernoulli64_neuro` accuracy in `[45.0%, 55.0%]`, Brier `<= 0.270`, and `abstain_at_50 >= 80.0%`.
   - 9-world cold replay (3 per part, reloading saved `.pt` weights) `max_score_diff < 1e-4`.
   - GAUNTLET Stage 2 on DIA-78B `0 ADAPTER_ERROR`.
   - Byte-identical SHA-256 on `Experiment Result/BALAH/DIA78.json` across two independent audit runs.

## Scope Limits

All experiments evaluate synthetic sparse Boolean circuits embedded in `D ∈ {16, 32, 64}` binary inputs with 15% symmetric label noise. Passing establishes a genuine neuro-symbolic scaling leap from $2^{16}$ to $2^{64}$ states via zero-oracle System-2 self-distillation and bounded continual memory; it does **not** prove general-purpose AGI, continuous multimodal perception, or large-scale language reasoning.
