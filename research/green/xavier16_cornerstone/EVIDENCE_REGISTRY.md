# Xavier 16 Cornerstone — Cross-Branch Evidence Registry

**Baseline Snapshots (preserved read-only):**
- `anra-hexcore`: `18c8e276bf1b447ce64ecc7d46168ce1fbf38a03`
- `origin/BALAH`: `7a9c41d6a3ca57a1d8af393c11f0e1db1561464d` (DIA-01 through DIA-34, Janus Unified/B, Meridian/United)
- `origin/Elendril`: `4bfa8346` (V10 Briareus V4 54/54 Kaggle 2×T4 fits)
- `origin/hitchhiker`: `55d8a9cd` (Y8B, Y10, Y11)
- `origin/palantiri`: `59f8221d` (`PLANTHIR_LEVEL = 10`, byte-identical across root/`anra_v5/`/`research/planthir/`)
- `origin/gauntlet`: `acfbc265` (IVIL v3.0.0 36 probes; note `gauntlet/v3/` on `anra-hexcore` is at `ca1ceb43` vs `fedaea5f`/`b5f8426a` — kept unmutated here, flagged explicitly as a sync note)

## 1. Confirmed Shortcuts & Evaluation Repairs (Freeze Old Scores as Legacy)

The independent audit proved (and we locally reproduced) that a prompt-ignoring `Dummy` scorer achieves **900/900** (`A/B/C: cf_edit=100, noncomm=100, icl_4shot=100`) on `research/green/xavier16/experiments_e01_e32.py:eval_stage_accuracy` because distractors form a cyclic arc `(int(g)+k) % mod`.

Exact affected sites cataloged in `evidence_registry.py:SHORTCUT_AUDIT_LOCATIONS`:
- `research/green/agi_frontier_suite.py`: L117, L127, L162, L168, L172, L189–190, L203, L209, L214, L363–367, L385–387, L406–407, L422–429, L445–447, L456/468/471, L490–495/513–514
- `research/green/xavier16/experiments_e01_e32.py`: L96–97, L101–102, L104–105, L181, L272–273
- `research/green/ivil_5model_20m.py`: L937, L949, L965–966, L981, L984, L1513, L1520
- `research/green/xavier_trilogy_20m_campaign.py`: L466–467 (inherits `make_agi_episode_v2` / `run_agi_frontier_battery`)

Cornerstone does **not** mutate those legacy files. Instead, `research/green/xavier16_cornerstone/benchmark.py` makes **unconstrained raw-byte exact-answer generation through EOS** the primary metric, adds full-domain likelihood, replaces 4-choice diagnostics with uniform sampling without replacement + hard negatives + 7 adversarial controls, adds structural deduplication, disjoint `D_unseen_comp` / `D_unseen_rules` / post-freeze `D_BLIND`, and clustered-history 95% bootstrap CIs.

## 2. Mechanisms Evaluated — Earned Inclusion vs Excluded / Experimental

| Mechanism | Source Branch | Prior Verified Evidence | Cornerstone Status | Why |
| :--- | :--- | :--- | :--- | :--- |
| Causal multi-scale Conv1d (`k=3,5`) | Elendril V10 / X14 / X15 | Local overwrite `-64.06pp` on disable (`V10 T1`) | **INCLUDED** | Strongly supported, strictly causal (`ARCH05=0.0`) |
| Windowed + Global RoPE SDPA + Q/K RMSNorm | Elendril V10 / X15 | VRAM `-406 MB` at `K=4`, stable scaling | **INCLUDED** | Fast, fused, stable on `sm_75` |
| Causal Relational Bilinear Gate | Elendril V10 `v10_r2_rel_post` | `-20.31pp` on disable; `100%` paired T1 overwrite | **INCLUDED (ablated in `C04`)** | Tests whether relational gating cures raw-byte binding/noncomm |
| GNP `float64` Subspace Projection | X12 / X14 / X15 | `0.00%` forgetting on Stage A, `<1e-13` drift | **INCLUDED** | Proven exact continual protection |
| Trust-Reset Multi-Head Delta-KV (`delta_read`) | X14 / X15 / BALAH DIA-15,24,30 | `105×` parallel speedup; switch reversal motivates learned reset | **INCLUDED (ablated in `C02`)** | Surprise-driven decay/reset without touching consolidated weights |
| Recurrent Neural Belief State + Trust Gate | BALAH DIA-13..18, Janus B | Addresses static read-only `mem_slots` limitation | **INCLUDED** | Directly updated from observations, actions, feedback |
| Top-2 Centroid-Routed SwiGLU MoE + DIA-11 Floor | X10 / X16 / BALAH DIA-11 | Rare-skill floor prevents singleton suppression (14× vs 49×) | **INCLUDED** | `moe_grad_eps=0.03` keeps 100% grad connectivity |
| Verifier-Driven Causal `prefix_mix` Halting | Hexcore NB2 / X14 / X15 | NB2 stopping controller `100%` vs `33.3%` adversarial conf | **INCLUDED (ablated in `C03`)** | Per-position causal depth `K ∈ {1,2,4,8}` |
| Cosine-Stabilized Uncoupled `lm_head` | Hitchhiker Y8B | Fixed native width-scaling collapse (`10 → 384/384`) | **INCLUDED** | Removes uncalibrated `conf_head` logit multiplication |
| `DIA-01 F4` Expected-Utility-Regret `voi_head` | BALAH DIA-01 | `288/288` paired counterfactual flips, regret `0.0000` | **INCLUDED** | Decoupled from `lm_head`, trains `{ANSWER, REUSE, QUERY, REVISE, RESET_BELIEF}` |
| Action-Conditioned Latent World Model (`obs_head`) | X16 / DIA-19D | Surprise + repair signal for online environment | **INCLUDED** | Predicts next observation, evaluated with repair latency |
| Fixed Isotropy Regularizer (`iso_w=0.02`) | X15 vs X15-NoIso | NoIso beat X15 on Stage B (`60.7→55.4%`) and C (`44.6→41.1%`) | **EXCLUDED (default off)** | Replaced by unregularized or collapse-hinge only |
| Static Read-Only `mem_slots` | X16 Orig | No feedback update; static across history | **REPLACED** | Replaced by causal recurrent belief state + Rust bounded store |
| `CausalSinkhornBridge` (token-local) | X16 Orig | Unproven incremental gain over relational gate | **KEPT ONLY IN `B01_Xavier16_Orig` BASELINE** | Must earn re-entry via paired comparison |
| Structured Task Parsers / Answer Routers | X13 Hybrid / X14.1 | `14/14` came from hand-written parsers, raw dropped to `38/160` | **EXCLUDED FROM NEURAL TRACK** | Strictly separated as historical reference only |
| DIA-34B Committee Refresh at P4 & P8 | BALAH DIA-34 proposal | **PROPOSED / UNVERIFIED** | **TESTED SYMBOLICALLY + NEURAL COUNTERPART** | Compared against planned, adaptive, random & matched-search control |
| DIA-28 Template Period Search | BALAH DIA-28 | Failed twice on `long` runs (`+0.006pp`, `-0.009pp`) | **EXCLUDED (negative result preserved)** | Superseded by DIA-29/30 inversion-aware renewing clock |
| DIA-18 Minimax/Mean Robust Buyers | BALAH DIA-18 | All 3 breached 2pp late-change guard vs DIA-17 | **EXCLUDED (negative result preserved)** | Documented in registry |
| NonDilutedCognitiveRouter / CDCE Graft | Hexcore Gen-C NB3/NB4 | `alpha -> 0` collapse, `-2.08pp` confirm | **EXCLUDED** | Negative result preserved |

## 3. Reproducible Challengers

- `C01_Cornerstone` (~22M active, raw-byte, full neural backbone trained)
- `B01_Xavier16_Orig` (`21,659,486` active, frozen design baseline from `18c8e276`)
- `B02_Xavier15_NoIso` (`20,074,182` active, `iso_w=0.0`)
- `B03_Xavier14` (`20,001,675` active, GNP + `delta_read` + `prefix_mix`)
- `B04_DenseControl` (`20,163,460` active, matched dense RoPE Transformer)
- `C02_NoTrustReset`, `C03_FixedDepth`, `C04_NoRelGate` (matched training ablations)
- Separate symbolic / hybrid references (NEVER ranked directly against raw-byte neural scores):
  - `BALAH_DIA33B_Hybrid` / `BALAH_DIA34_Adaptive` / `BALAH_DIA34B_Refresh`
  - `BALAH_Janus_Unified_B` (`1,731` params + exact bijection conditioner)
  - `BALAH_DIA19D_ConfirmRepair`, `BALAH_DIA29_Compact`, `BALAH_DIA30_Renew`
  - `Xavier14.1_Historical_Assisted` (read-only historical reference)
