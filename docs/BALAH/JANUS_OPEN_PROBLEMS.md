# BALAH / JANUS NOVA — Open Problems & `DIA-106+` Roadmap

**Updated:** 2027-01-02 | **Branch:** `BALAH`

## 1. Fundamental Unresolved Bottlenecks

1. **Raw-Byte Entity Discovery & Boundary Binding (`DIA-100`, `DIA-103`, `DIA-104`):**
   - Supplied-boundary `LevelB2SharpBindingV2` hits `76.8–83.9%` (`81.2–90.6%` zero-shot JSON) on 4/5 seeds, yet every raw-byte model (`Nova 2`, `Nova 3 v2/v3`, `EBER`, `C2`, `C3`) remains `<= 11.1%` paired CF on strictly disjoint `DIA-102` `LOCKED_TEST` at pilot budget.
   - `DIA-103` proved `query_swap_flip_rate = 0.0%` and `linear_probe_val_acc <= 23.5%` under `C_weighted_prompt_ans`.
2. **Bimodal Seed Instability in Sharp Binding (`DIA-100`, `DIA-104`):**
   - Even with temperature warmup (`3->20`) + contrastive margin loss, seed `19` collapsed to `37.0%` while seeds `7/31/43/59` hit `76.8–83.9%`.
3. **Autonomous Demonstration Selection (`DIA-104`):**
   - Surface bigram similarity (`auto_mix: 25.0–46.9%`) still lags privileged op-matched selection (`59.4–84.4%`) by `~35–40pp`.
4. **`ChunkedDeltaMemory` Associative Addressing (`DIA-103`):**
   - Stayed at `24.2–25.8%` on 14-write overwrite even with oracle key cues over 140 steps — needs orthogonal/normalized key projections or larger `res_gamma`/learning-rate schedule dedicated to fast weights.
5. **Zero-Shot Compositional World Planning (`DIA-105`):**
   - Once the reward loop and direct rule leak were removed, random-shooting MPC over `CausalBeliefWorldModel` dropped to `4.2%` goals / `0.0%` `DECLARE_IMPOSSIBLE` on unseen `unseen_combo_v2` (despite `37.5–45.8%` in-family!). Unseen-goal/mechanism composition requires explicit *factorized precondition discovery* + *active `TEST_SWITCH` policy learning*.
6. **Pure Higher-Order Interaction Discovery (`DIA-104`):**
   - `ResidualRelationshipProposer` solves hierarchical main+interaction (`100%` hit, `5.45×` fewer ops) but drops to `20%` on pure XOR with zero main effect.
7. **Unverified Full-Scale `S20` Training:**
   - The hardened `nova3-resume-v2` notebook is verified offline at miniature pilot scale (`2` steps, CPU), **not** yet run for full `8,000`-step `2×T4` training on Kaggle.
8. **Difficulty-Dependent Early Exit (`DIA-105`):**
   - `EarlyExitAdaptiveWorkspace` achieved real `75%` ops savings (`16.3×` latency drop) but halted at step `1.0` for both easy and hard inputs.

## 2. Recommended `DIA-106+` Research Programme

1. **`DIA-106` — Curriculum Bridge for `E_pairwise_cf_ranking` + `Nova3V3`:** Pre-train on 1-entity/2-entity single-hop binding before scaling to 5-entity `DIA-102` ops, measuring exact step where `query_swap_flip_rate` breaks above `0%` -> `80%+`!
2. **`DIA-107` — Unsupervised Sub-Word / Structure Discovery via Predictive Compression:** Replace naive top-K peaks (`C3`) with learned pointer/BPE-like repeating-identifier merging (`id` recurrence across a sequence signals entity identity without delimiters!).
3. **`DIA-108` — Active-Exploration Policy + Factorized Precondition Discovery in `JanusWorldV2`:** Train `CausalBeliefWorldModel` with online active rollouts (not passive random transitions) and negative-feasibility worlds during training, measuring `unseen_combo_feasible` goals and `unseen_combo_impossible` `DECLARE_IMPOSSIBLE` accuracy.
4. **`DIA-109` — S20 Dual-T4 Pilot Gate:** Only after a pilot candidate cleanly beats `nova2_pairwise_cf` (`> 30%` CF on `DIA-102` `VALIDATION`!), run the hardened `BALAH_JANUS_NOVA3_KAGGLE_T4X2.ipynb` campaign with `E_pairwise_cf_ranking` included!
