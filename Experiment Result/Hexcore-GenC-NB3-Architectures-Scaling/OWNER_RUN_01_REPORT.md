# Generation C — NB3 Complete Architectures & Scaling (`S3` / `S9` / `S20`) Owner Run 01 Report

**Branch:** `neon/hexcore-grand-discovery`  
**Experiment:** `NB3_COMPLETE_ARCHITECTURES_S3_S9_S20` (`schema: neon-gen-c-nb3-v2`)  
**Archive:** `exp_nb3_architectures_results.zip` (`2,104,473,254` bytes, SHA-256 `10f2d1e275f7f3005aad429cca991d27aaa3f6187edcd6d8a54a1ca096919f8b`, kept outside Git)  
**Hardware & Runtime:** Kaggle `2× NVIDIA Tesla T4` GPUs (`cuda`, `n_gpus = 2`), **`3,108.1 s` (`51.80 min`)**, **31 / 31** checkpoints (`S3` 15 runs, `S9` 8 runs, `S20` 8 runs), preflight shields **PASS**  
**Rescoring Tool:** [tools/analyze_gen_c_campaign.py](file:///C:/Users/ankit/.gemini/antigravity/worktrees/An-Ra-the-new-AGI-2/anra_hexcore/tools/analyze_gen_c_campaign.py) · Curated metrics: [RESCORED_METRICS.json](file:///C:/Users/ankit/.gemini/antigravity/worktrees/An-Ra-the-new-AGI-2/anra_hexcore/Experiment Result/Hexcore-GenC-NB3-Architectures-Scaling/RESCORED_METRICS.json) · Provenance: [PROVENANCE.json](file:///C:/Users/ankit/.gemini/antigravity/worktrees/An-Ra-the-new-AGI-2/anra_hexcore/Experiment Result/Hexcore-GenC-NB3-Architectures-Scaling/PROVENANCE.json)

---

## 1. Executive Summary & Root Mechanistic Discovery

1. **All 31 Checkpoints Independently Parity-Verified:** Every `.pt` file loaded cleanly from `exp_nb3_architectures_results.zip` and reproduced all 5 stages of `nb3_full.json`'s `process_funnel` on `confirm` (`L=4, 8, 16`, `36` families / `144` views per run) to `max_diff = 0.00e+00` (`all_31_funnel_parity_verified: true`).
2. **No Architecture Reached Competent Multi-Hop OOD Execution:** Across `S3` (`1,600` steps), `S9` (`1,200` steps), and `S20` (`1,000` steps) trained with fresh streaming `L=1..3` final-answer CE:
   - At **`S3`** (`3` seeds, `n=432` views / `108` families): **`qios_v2`** led with **`25.46%` view accuracy** and **`2.78%` (`3/108`) 4-view joint accuracy**, significantly beating `baseline_rope` (`18.29%` view, `+7.18 pp`, Holm `p = 0.0061`), while `pointer_rope` hit `22.69%` (Holm `p = 0.0154` vs `baseline_rope`) and `neon_cdce` hit `22.22%` / **`1.85%` (`2/108`) joint**.
   - At **`S9`** (`2` seeds, `n=288` views / `72` families): `qios_v2` and `pointer_rope` tied at **`23.96%` view** / **`1.39%` (`1/72`) joint**, ahead of `neon_cdce` (`19.79%`, `1.39%` joint) and `hitchhiker_hexcore` (`18.06%`, `0.00%` joint, Holm `p = 0.0009` worse than `pointer_rope`).
   - At **`S20`** (`2` seeds, `n=288` views / `72` families): `pointer_rope` (`22.92%`) and `qios_v2` (`21.53%`, McNemar `p = 0.6177`, Holm `p = 0.6177`) tied statistically, `neon_cdce` hit `18.75%`, `hitchhiker_hexcore` stayed at `18.06%`, and all `S20` 4-view joints were `0.00%` (`0/72`).
3. **Smoking-Gun Mechanistic Diagnosis — `NonDilutedCognitiveRouter` Collapsed $\alpha \to 0$ Across All 14 `qios_v2` & `neon_cdce` Runs:**
   - Hooking `model.router` across every saved `qios_v2` and `neon_cdce` checkpoint revealed **`frac(alpha < 0.05) = 1.000`** (`100%` of inputs routed `< 5%` to `state_head`!):
     - `S3 qios_v2`: `alpha_mean = 0.0026` (`max = 0.0103`), **`lang_only = 25.46%` vs `state_only = 15.51%`** (exact match to full model `25.46%`!).
     - `S3 neon_cdce`: `alpha_mean = 0.0040` (`max = 0.0163`), **`lang_only = 22.22%` vs `state_only = 15.97%`**.
     - `S9 / S20`: `alpha_mean = 0.0076–0.0127` (`max = 0.0190–0.0496`), `lang_only = 18.75%–23.61%` vs `state_only = 7.64%–17.36%`.
   - **Why This Happened:** `NonDilutedCognitiveRouter` adds symmetric `0.05 * alpha * (1 - alpha)` polarization loss. Early in training, the GQA language trunk learns marginal token/local statistics faster than the recurrent `DualFiber`/`CDCE` scan, so gradient descent pushes $\alpha \to 0$ to avoid noisy early state predictions and then locks it at `~0.002–0.015`. Consequently:
     - `disable_state_transport` gave **`0.000` flips / `0.000` KL** across all 14 checkpoints (because $\alpha \approx 0$ suppressed `state_head`!), while `invert_router` ($\alpha \mapsto 1-\alpha$) flipped **`45.8%–97.9%`** of predictions (`KL 3.37–3.58`) by forcing use of the under-trained `state_head`.
     - Even more revealingly, NB2's Arch×Opt matrix explains why `qios_v2` and `neon_cdce` (`muon_v2`) beat `baseline_rope` (`adamw`) by `+3.9 to +7.2 pp` at `S3` despite $\alpha \to 0$: Muon V2 + polarization anti-collapse kept `top_pred_concentration` at **`0.43–0.60`** (vs `baseline_rope` `0.77`, `pointer_rope` `0.89–0.92`, `hitchhiker_hexcore` `1.00`) and lifted `world_responsive_rate` to **`54.2%–72.2%`**.

---

## 2. Forensic Audit of Pre-Fix Causal Interventions

Because NB3 ran under the pre-fix `_set_switch` helper (`[model, *model.modules()]`), only **`QIOSv2Model`** (which defines `disable_state_transport` directly on `model` itself) leaked `disable_state_transport = True` into subsequent `disable_attention` / `invert_router` checks:
- **Unaffected:** All `process_funnel` evaluations (computed before `run_frozen_causal_suite`), `baseline_rope`, `pointer_rope`, `hitchhiker_hexcore`, and `neon_cdce` (`max |raw - repaired| = 0.0000` on every switch).
- **Affected Runs (`qios_v2` `invert_router` flip rate):**
  - `S3 qios_v2 s41`: raw `0.9028` vs repaired **`0.7014`** (`-20.14 pp`; zeroing `h_state` made `state_head(0)` predict a static token different from `lang_head` more often than real `state_head(h_state)`).
  - `S20 qios_v2 s19`: raw `0.6319` vs repaired **`0.5069`** (`-12.50 pp`).

---

## 3. Complete Rescored Results by Scale, Architecture, Router State, Family & Depth

### 3.1 Scale × Architecture Pooled Summary (`confirm`, `L=4,8,16`)

| Scale | Architecture (`opt`) | Params | `n` | View Acc | World Resp | Rend Inv | 4-View Joint | Top Conc | `alpha_mean` | `lang_only / state_only` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`S3`** | **`qios_v2`** (`muon_v2`) | `3,340,797` | `3` | **`25.46%`** | **`72.22%`** | `29.63%` | **`2.78%`** | `0.4699` | `0.0026` | `25.46% / 15.51%` |
| `S3` | `pointer_rope` (`adamw`) | `3,348,741` | `3` | `22.69%` | `24.07%` | `80.56%` | `0.00%` | `0.9190` | `cg=0.983` | N/A |
| `S3` | `neon_cdce` (`muon_v2`) | `3,520,262` | `3` | `22.22%` | `66.67%` | `31.48%` | `1.85%` | `0.5185` | `0.0040` | `22.22% / 15.97%` |
| `S3` | `baseline_rope` (`adamw`) | `3,282,948` | `3` | `18.29%` | `21.30%` | `63.89%` | `0.00%` | `0.7731` | N/A | N/A |
| `S3` | `hitchhiker_hexcore` (`adamw`) | `846,158` | `3` | `18.06%` | `0.00%` | `100.00%` | `0.00%` | `1.0000` | N/A | N/A |
| **`S9`** | **`pointer_rope`** (`adamw`) | `10,973,061` | `2` | **`23.96%`** | `33.33%` | `69.44%` | `1.39%` | `0.8889` | `cg=0.967` | N/A |
| **`S9`** | **`qios_v2`** (`muon_v2`) | `10,911,245` | `2` | **`23.96%`** | **`55.56%`** | `38.89%` | `1.39%` | `0.6042` | `0.0083` | `23.61% / 15.97%` |
| `S9` | `neon_cdce` (`muon_v2`) | `11,300,958` | `2` | `19.79%` | `59.72%` | `44.44%` | `1.39%` | `0.5903` | `0.0076` | `19.79% / 7.64%` |
| `S9` | `hitchhiker_hexcore` (`adamw`) | `1,567,310` | `2` | `18.06%` | `0.00%` | `100.00%` | `0.00%` | `1.0000` | N/A | N/A |
| **`S20`** | **`pointer_rope`** (`adamw`) | `19,414,789` | `2` | **`22.92%`** | `26.39%` | `75.00%` | `0.00%` | `0.9201` | `cg=0.994` | N/A |
| `S20` | `qios_v2` (`muon_v2`) | `19,287,213` | `2` | `21.53%` | **`69.44%`** | `6.94%` | `0.00%` | `0.4340` | `0.0127` | `21.53% / 17.36%` |
| `S20` | `neon_cdce` (`muon_v2`) | `20,131,310` | `2` | `18.75%` | `54.17%` | `16.67%` | `0.00%` | `0.5104` | `0.0123` | `18.75% / 15.28%` |
| `S20` | `hitchhiker_hexcore` (`adamw`) | `2,493,262` | `2` | `18.06%` | `0.00%` | `100.00%` | `0.00%` | `1.0000` | N/A | N/A |

### 3.2 Per-Family & Per-Depth View Accuracy Highlights

Across all 3 scales, accuracy is highest on shallow `L=4` (`30.2%–43.8%`) and collapses toward uniform-state chance (`12.5%`) at `L=8` (`4.2%–15.6%`) and `L=16` (`9.7%–24.3%`):
- **`S3` peak per-depth:** `qios_v2` reaches `L4: 39.58%` (`8.33%` joint), `L8: 12.50%`, **`L16: 24.31%`** (`pointer_rope`: `41.67% / 9.72% / 16.67%`; `neon_cdce`: `35.42% / 9.72% / 21.53%`).
- **`S3` peak per-family:** `qios_v2` leads all 4 families: `register_alu` **`36.11%`**, `dyck_stack` **`31.48%`** (`11.11%` 4-view joint!), `automata` **`25.00%`**, `pointer_graph` **`9.26%`**.
- **Training Trajectories & Scaling Budget Effect:** Notice `S3` trained for `1,600` steps (`batch=32`), `S9` for `1,200`, and `S20` for `1,000` (`batch=24`). Combined with `alpha` decay, fewer gradient updates on larger `S9`/`S20` models reduced confirm accuracy slightly (`25.46% -> 23.96% -> 21.53%` for `qios_v2`).

### 3.3 Paired McNemar & Holm-Bonferroni Tests (`RESCORED_METRICS.json`)

| Scale (`n` views) | Contrast | View $\Delta$ | discordant (`ctrl / treat`) | Exact McNemar `p` | Holm-Adj `p` | Joint 4-View $\Delta$ (Bootstrap `p`) |
|---|---|---:|---|---:|---:|---|
| `S3` (`432`) | **`qios_v2 vs baseline_rope`** | **`+7.18 pp`** | `26 / 57` | **`0.0009`** | **`0.0061`** | `+2.78 pp` (`p=0.078`) |
| `S3` (`432`) | **`pointer_rope vs baseline_rope`** | **`+4.40 pp`** | `9 / 28` | **`0.0026`** | **`0.0154`** | `0.00 pp` (`DEGEN`) |
| `S3` (`432`) | `neon_cdce vs baseline_rope` | `+3.94 pp` | `36 / 53` | `0.0893` | `0.3573` | `+1.85 pp` (`p=0.234`) |
| `S3` (`432`) | `qios_v2 vs pointer_rope` | `+2.78 pp` | `22 / 34` | `0.1409` | `0.4227` | `+2.78 pp` (`p=0.078`) |
| `S3` (`432`) | `qios_v2 vs neon_cdce` | `+3.24 pp` | `18 / 32` | `0.0649` | `0.3245` | `+0.93 pp` (`p=0.696`) |
| `S9` (`288`) | `qios_v2 vs neon_cdce` | `+4.17 pp` | `5 / 17` | `0.0169` | `0.0507` | `0.00 pp` (`DEGEN`) |
| `S9` (`288`) | `neon_cdce vs pointer_rope` | `-4.17 pp` | `17 / 5` | `0.0169` | `0.0507` | `0.00 pp` (`DEGEN`) |
| `S9` (`288`) | `hitchhiker_hexcore vs pointer_rope` | `-5.90 pp` | `19 / 2` | `0.0002` | **`0.0009`** | `-1.39 pp` (`p=0.704`) |
| `S20` (`288`) | `qios_v2 vs pointer_rope` | `-1.39 pp` | `20 / 16` | `0.6177` | `0.6177` | `0.00 pp` (`DEGEN`) |
| `S20` (`288`) | `hitchhiker_hexcore vs pointer_rope` | `-4.86 pp` | `15 / 1` | `0.0005` | **`0.0021`** | `0.00 pp` (`DEGEN`) |

---

## 4. Diagnosis of `HitchhikerHexcoreDecomposedModel` & `Y8` Cosine-vs-Dot Probe

1. **`hitchhiker_hexcore` Constant-Class Attractor:** Across all 7 runs (`S3, S9, S20`), `hitchhiker_hexcore` converged slowly (`last_ce_loss = 1.91–2.53` vs `baseline_rope` `1.67–2.01`) and locked onto token `'A'` for `100%` of confirm views (`top_pred_conc = 1.000`, `world_resp = 0.00%`, `rend_inv = 100.00%`, exact `18.06%` view accuracy = marginal fraction of `'A'` targets!). Note that `disable_discrete_fiber` and `disable_state_transport` produced `KL = 1.06–2.13` even with `0%` top-1 flips: the BiGRU+CDCE+linear readout (`state_readout`) output nonzero logit margins, yet single-step final-token CE with `AdamW` without intermediate-step supervision or residual bypass never escaped the `'A'` majority basin.
2. **`Y8` Cosine-vs-Dot Probe:** Evaluated strictly on `pointer_graph` + `automata` (`L=4, 8`), both `S3` (`846,158` params) and `S20` (`2,493,262` params) with `use_cosine=False` and `use_cosine=True` landed at **`18.75%` view accuracy (`0.00%` joint)** and **`[0.0, 0.0]` frozen cosine-swap deltas** — showing the Y8 bilinear cosine/dot width transition cannot express itself until the underlying model learns above-chance `pointer_graph` / `automata` binding first.
