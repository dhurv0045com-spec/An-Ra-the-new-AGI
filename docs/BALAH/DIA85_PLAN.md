# DIA-85 Pre-Registered Plan: Lifelong Memory & Continual Learning Across 120-Task Streams

**Status:** Pre-registered before any DIA-85 evaluation streams are generated (`2027-01-01`, `BALAH / Janus Nova`).  
**Unmodified prior modules:** `bma.py`, `hbma.py`, `hbma_v2.py`, `meta_hbma.py`, `continual_hbma.py`, `continual_hbma_v2.py`, `neuro_bma.py`, `calibrated_wide.py`, `neural_audit.py`, `active_falsifier.py`, `rep_discovery.py`, `compositional_lib.py`, `causal_scm.py`.

## Scientific Question

Simple `A→B→A` benchmarks do not test real lifelong learning.

**Across 120-episode interleaved streams containing recurring core skills, abrupt obsolete-belief drift at episode 60, one-off novel tasks, and pure-noise distractors under a strict `K_max = 12` memory cap, can calibrated admission + dual episodic/procedural consolidation + conflict-aware eviction preserve & sharpen core skills while rejecting noise and correcting obsolete rules?**

## Stream Design (Fresh Disjoint Seeds `985000000+`)

- **`6` independent `120`-episode streams (`720` episodes total)**, `D = 16`, `N_tr = 36` noisy (`12%` flips) + `Q = 64` clean test queries/episode:
  - `8` recurring core skills (`parity3`, `parity4`, `xor_pair_and`, `novel`, `cascade`), each recurring `6×` (`48` episodes/stream).
  - `2` drifted/obsolete skills whose rule **abruptly switches at episode `60`**, recurring `6×` (`12` episodes/stream).
  - `48` one-off novel skills appearing once (`48` episodes/stream).
  - `12` pure fair `Bernoulli(0.5)` noise episodes (`12` episodes/stream).
- **Strict hard memory cap:** `K_max = 12` slots at every single episode `1..120`.

## 5 Matched Continual Architectures

1. `fresh_no_memory`: Scratch `compositional_predict` (`RANSAC-GF(2)` + `calibrated_meta_bma`) per episode.
2. `naive_fifo_bank`: FIFO eviction (`K=12`), no noise admission gate, loose pooling (`tau=1.5`, no `w_null` guard).
3. `lru_skillbank_v2`: LRU eviction (`K=12`), structured-pooling guard (`tau=3.5, w_null < 0.20`), no noise gate, no consolidation, no obsolete replacement.
4. **`consolidated_lifelong_memory` (Primary nominated candidate):**
   - Calibrated admission gate (`w_null < 0.30` or verified `GF(2)` `log_bf >= 4.0`).
   - Dual episodic (capped `96`-row reservoir) + procedural (`GF(2)` mask) consolidation on recall (`bf > 3.0, w_null_pool < 0.25`) without duplicating slots.
   - Obsolete-belief conflict detection (blocks stale slot on high error / negative BF, records fresh rule cleanly, demotes conflicting slot).
   - LFU + recency utility eviction (`utility = 2.0 * log1p(use_count) + 0.03 * last_used`).
5. `ewc_mlp_continual`: Shared PyTorch MLP (`width=64`) trained continually across all `120` episodes with diagonal Fisher EWC (`lambda_ewc = 25.0`).

## Pre-Registered Adoption Criteria (`4/4` Required)

Verdict is **`ADOPT_CONSOLIDATED_LIFELONG_MEMORY`** iff all 4 pass; otherwise **`HOLD`**.

1. **`c1_recurring_and_late_retention`:** On recurring episodes (`ep >= 30`), `consolidated_lifelong_memory` beats `fresh_no_memory` (`lower 95% CI > +8.0 pp`), `naive_fifo_bank` (`lower 95% CI > +3.0 pp`), AND `ewc_mlp_continual` (`lower 95% CI > +15.0 pp`).
2. **`c2_zero_novel_interference_and_noise_gate`:** On one-off novel episodes, `consolidated_lifelong_memory - fresh_no_memory` lower 95% CI `>= -1.0 pp`, novel false-recall rate `<= 3.0%`, AND pure-noise admission rate `<= 10.0%`.
3. **`c3_obsolete_correction_and_efficiency`:** On post-drift episodes (`ep > 60`), beats `naive_fifo_bank` (`lower 95% CI > +5.0 pp`), late recurring (`ep >= 80`) beats early recurring (`ep < 40`) by `>= +3.0 pp`, AND max slot count `<= 12`.
4. **`c4_integrity_and_gauntlet`:** 9-episode cold replay `< 1e-4`, GAUNTLET Stage 2 `0 ADAPTER_ERROR`, byte-identical `DIA85.json` SHA-256.
