# DIA-87 Pre-Registered Plan: Genuine Recursive Learning Improvement

**Status:** Pre-registered before any DIA-87 worlds are generated (`2027-01-01`, `BALAH / Janus Nova`).  
**Unmodified prior modules:** `bma.py`, `hbma.py`, `hbma_v2.py`, `meta_hbma.py`, `continual_hbma.py`, `continual_hbma_v2.py`, `neuro_bma.py`, `calibrated_wide.py`, `neural_audit.py`, `active_falsifier.py`, `rep_discovery.py`, `compositional_lib.py`, `causal_scm.py`, `lifelong_memory.py`, `temporal_world_model.py`.

## Scientific Question

DIA-78 failed recursive self-distillation (`G1 − G0-matched = −0.72 pp`, lower 95% CI `−2.91 pp < −1.5 pp`) and lost `80%` of null controls to uncalibrated self-confirming pseudo-labels.

**Can a multi-generation verified recursive learner (`G0 → G1 → G2 → G3`) — combining DIA-79 ambient-width calibration gating, DIA-83 verified `RANSAC-GF(2)` / split-half checks, error-driven hard-example retention, and balanced anchor replay — beat its ancestor, compute-matched continued training, and unverified self-distillation on permanently isolated confirmation worlds without losing calibration or old capabilities?**

## Experimental Design (Fresh Disjoint Seeds `987000000+`)

- **`6` independent evolutionary lineages** (`seed_k = 987000000 + k * 100000`).
- **Bootstrap (`G0`):** `24` labeled episodes (`D = 24`, `N = 44`, `10%` flip noise) across `parity2`, `parity3`, `xor_pair_and`, `cascade`, `linear_thresh`.
- **Generations `G1..G3`:** Each generation encounters `24` fresh unlabeled/self-investigated candidate episodes (plus `6` pure-noise `Bernoulli(0.5)` distractors injected into the pool!). Each candidate offers a pool of `44` observations (teacher proposes labels on held-out queries / discovers candidate rules).
- **Permanently isolated confirmation suite (never seen during `G0..G3`):**
  - `32` **unseen hard structured worlds** (`parity3`, `parity4`, `xor_pair_and`, `cascade`, `noisy_parity3`, `D = 24`, `N_tr = 44`, `Q = 48`).
  - `12` **fair `Bernoulli(0.5)` null worlds** (measures abstention & false-belief accumulation!).
  - `12` **early anchor retention worlds** (measures forgetting of `G0` skills).
- **Fixed budget & backbone parity:** Every arm shares the exact same inference backbone (`RecursiveProposalNet` selects top-`k = 16` wires out of ambient `D = 24`, fed into `width_adjusted_meta_bma(ambient_d=24)` and `ransac_gf2_discover`), runs exact same optimizer update count (`160` steps/gen × `3` gens = `480` extra updates), and differs ONLY in how `G1..G3` trains the neural proposal network (plus `AbstractionLibrary` in `verified_recursive_learner`, ablated in `verified_no_abs_ablation`, and uncalibrated `sig_prob` abstention in `unverified_self_distill`).

## 7 Matched Arms

1. `g0_ancestor`: Frozen `G0` neural proposal net + baseline BMA scoring (no `G1..G3`).
2. `g0_compute_matched`: `G0` net given exact compute- & data-matched continued supervised training on `3 × 24` standard episodes (NO verification, NO curriculum, NO library).
3. `random_curriculum`: 3 generations trained on uniformly sampled pseudo-labeled episodes from the pool (incl. noise distractors).
4. `unverified_self_distill`: 3 generations of naive self-distillation (`T=1`, NO `width_prior` gate, NO `RANSAC-GF(2)` check, NO replay — tests DIA-78 failure mode!).
5. `hard_only_curriculum`: 3 generations selecting only highest-error episodes (tests forgetting & drift without balanced anchor replay).
6. **`verified_recursive_learner` (Primary nominated candidate):**
   - Verifies self-discovered hypotheses on an internal split-half check (`w_null <= 0.15` OR `RANSAC-GF(2) log_bf >= 4.0`, agreement `>= 0.80`) before accepting into distillation buffer or `AbstractionLibrary`.
   - Rejects noise distractors cleanly (`0` accepted unverified noise into buffer).
   - Error-driven hard-example weighting + `40%` balanced `G0` anchor replay.
   - Consolidates verified `GF(2)` / subexpression abstractions across generations.
7. `verified_no_abs_ablation`: Identical verified recursive loop **without** cross-generation `AbstractionLibrary` reuse (isolates pure neural proposal/distillation gain vs symbolic abstraction accumulation!).

## Pre-Registered Adoption Criteria (`4/4` Required)

Verdict is **`ADOPT_VERIFIED_RECURSIVE_LEARNER`** iff all 4 pass; otherwise **`HOLD`**.

1. **`c1_confirmation_improvement`:** On the `32` unseen hard worlds (paired across `6 × 32 = 192` world-lineage pairs), `verified_recursive_learner` beats `g0_ancestor` (`lower 95% CI > +5.0 pp`), beats `g0_compute_matched` (`lower 95% CI > +2.0 pp`), AND beats `unverified_self_distill` (`lower 95% CI > +5.0 pp`).
2. **`c2_noise_and_calibration_integrity`:** On the `12` fair-null confirmation worlds, `verified_recursive_learner` achieves abstention `>= 85.0%` (AND beats `unverified_self_distill` by `>= +30.0 pp`), and structured ECE `<= 0.12`.
3. **`c3_no_forgetting_and_monotonic_gain`:** On early anchor worlds, `verified_recursive_learner − g0_ancestor` lower 95% CI `>= −1.5 pp`, AND `G3` hard-world accuracy `>= G0` on every lineage (`6/6`), AND neural-only ablation `verified_no_abs_ablation` reported transparently against `g0_compute_matched`.
4. **`c4_integrity_and_gauntlet`:** Cold replay `< 1e-4`, GAUNTLET Stage 2 `0 ADAPTER_ERROR`, byte-identical `DIA87.json` SHA-256.
