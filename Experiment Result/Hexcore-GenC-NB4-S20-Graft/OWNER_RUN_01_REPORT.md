# Generation C — NB4 S20 Elendril Graft Multi-Seed Owner Run 01 Report

**Branch:** `neon/hexcore-grand-discovery`  
**Experiment:** `NB4_ELENDRIL_GRAFT_AND_SEALED_CONFIRMATION` (`schema: neon-gen-c-nb4-v2`)  
**Archive:** `exp_nb4_graft_and_confirm_results.zip` (`2,619,647,625` bytes, SHA-256 `bb2312632765a2e250f0b73ea0de724555c9522e8efbed8c90f7ca246cf02b20`, kept outside Git)  
**Hardware & Runtime:** Kaggle `2× NVIDIA Tesla T4` GPUs (`cuda`, `n_gpus = 2`), **`1,935.42 s` (`32.26 min`)**, **12 / 12** `S20` (`~19.4M–19.9M` params) checkpoints completed across seeds `7, 19, 41`, `1,500` streaming updates (`36,000` fresh `L ∈ {1,2,3}` worlds per arm)  
**Custody Lock:** `ConfirmLock` `VERIFIED_COMPLETE / UNLOCKED` (`12/12` required jobs verified, lock SHA-256 `527374a5b334ba33542fddf769a5b8d480ba065441f5b0694634a8c07bff9f99`)  
**Rescoring Tool:** [tools/rescore_nb4_graft_archive.py](file:///C:/Users/ankit/.gemini/antigravity/worktrees/An-Ra-the-new-AGI-2/anra_hexcore/tools/rescore_nb4_graft_archive.py) · Curated metrics: [RESCORED_METRICS.json](file:///C:/Users/ankit/.gemini/antigravity/worktrees/An-Ra-the-new-AGI-2/anra_hexcore/Experiment Result/Hexcore-GenC-NB4-S20-Graft/RESCORED_METRICS.json) · Provenance: [PROVENANCE.json](file:///C:/Users/ankit/.gemini/antigravity/worktrees/An-Ra-the-new-AGI-2/anra_hexcore/Experiment Result/Hexcore-GenC-NB4-S20-Graft/PROVENANCE.json)

---

## 1. Executive Summary & Scientific Verdict

1. **Honest Outcome on `HEX-V3` Zero-Shot OOD (`L=1..3 -> L=4..16`):** Across 3 matched random seeds (`7, 19, 41`) at `S20` scale (`19.41M–19.87M` params) trained for `1,500` streaming updates, **no arm cleared the strict 4-view crossed `(world_edit × renderer)` joint threshold**: all four arms (`parent`, `graft_cdce`, `dense_ctrl`, `sham_ctrl`) scored **`0.00%` (`0/96`) 4-view joint accuracy** on both `dev` (`L=4, 8`) and untouched `confirm` (`L=8, 16`) when cleanly rescored from the saved checkpoints.
2. **No Reliable Graft Advantage Under This Single-Step `PointerRoPE` Adapter Config:**
   - **Dev (`L=4, 8`, `n=384` views):** `parent` **`27.86%`**, `graft_cdce` **`27.60%`** (`-0.26 pp`, McNemar `p = 1.000`), `dense_ctrl` **`27.34%`** (`p = 0.6875`), `sham_ctrl` **`27.08%`** (`p = 0.4531`).
   - **Confirm (`L=8, 16`, `n=384` views):** `parent` **`21.09%`**, `dense_ctrl` **`19.79%`** (`p = 0.3323`), `sham_ctrl` **`19.79%`** (`p = 0.3323`), `graft_cdce` **`19.01%`** (`-2.08 pp`, McNemar `p = 0.0574`, Holm-Bonferroni adjusted `p = 0.2869`).
3. **Critical Forensic Discovery — Why Raw `nb4_full.json` Was Corrupted (and Cured Here):**
   - Independent checkpoint rescoring uncovered a subtle bug in [observatory.py](file:///C:/Users/ankit/.gemini/antigravity/worktrees/An-Ra-the-new-AGI-2/anra_hexcore/research/neon_hexcore_program/observatory.py) (`_set_switch` iterated `[model, *model.modules()]`, visiting `model` twice so the second visit recorded `disable_donor=True` and left **`model.disable_donor = True` permanently stuck** before `confirm_funnel` ran!).
   - In raw [ORIGINAL_NB4_FULL.json](file:///C:/Users/ankit/.gemini/antigravity/worktrees/An-Ra-the-new-AGI-2/anra_hexcore/Experiment Result/Hexcore-GenC-NB4-S20-Graft/ORIGINAL_NB4_FULL.json), that stuck switch caused three false artifacts on `confirm` and causal ablations:
     1. `dense_ctrl` falsely appeared to crash to **`2.08%`** confirm accuracy (`McNemar p = 3.94e-31`, `Holm p = 1.18e-30`), when its true donor-ON accuracy is **`19.79%` (`p = 0.3323`)** (turning off `dense_mlp` stripped off the `65..80` valid-state offset so `valid_state_rate` dropped from `1.000` to `0.026`).
     2. `graft_cdce` and `sham_ctrl` falsely appeared to hit **`30.99%` (`3.13%` joint)** and **`31.77%` (`2.08%` joint, `bootstrap p = 0.018`)** on `confirm`, whereas their **true donor-ON accuracies are `19.01%` and `19.79%` (`0.00%` joint)**.
     3. `disable_discrete_fiber` and `disable_polar_fiber` reported identical numbers to `disable_donor` because `disable_donor` remained stuck `True`. True rescored causal ablations show `CDCE` actually routed **`64.8%–71.9%`** of prediction flips through the discrete $\Delta_1$ fiber vs **`2.3%–3.1%`** through the continuous Polar fiber.
4. **Unexpected Scientific Phenomenon Uncovered by `confirm_raw_buggy_stuck_donor_off`:** Turning `disable_donor=True` **after co-training** on `graft_cdce` and `sham_ctrl` genuinely pushed `confirm` (`L=8, 16`) `parent` sub-network accuracy up to **`31.0%` (`graft_cdce` s7=`32.8%`, `6.25%` joint)** and **`31.8%` (`sham_ctrl` s7=`33.6%`)** with **`78%–84%` world-responsiveness** (vs `parent` baseline `21.1%` / `44.8%` world-resp). Co-training with an additive output donor offset forced the shared `PointerRoPE` trunk to cancel the donor's majority-class bias (`top_pred_conc = 0.91–0.95`), partially anti-collapsing the trunk's internal representation.
5. **Root Bottleneck Identified:** Across all 4 arms with `1,500` updates on `L=1..3`, single-pass output prediction on `HEX-V3` stayed dominated by majority-state concentration (`0.893–0.951` predicting one favorite token on `dev`/`confirm`) and failed completely on multi-hop compositional arithmetics (`register_alu`: `15.6%` dev, `8.3%–10.4%` confirm) and `automata` (`15.6%–16.7%` dev).

---

## 2. Provenance & Checkpoint Integrity

All 14 archive members loaded and hash-verified cleanly; 12/12 checkpoints reproduced raw `nb4_full.json` `dev_funnel` scores to `< 1e-6` (`dev_parity_verified: true`).

| Variant | Params | Seeds | Streaming Updates (`L=1..3`) | Checkpoint Size (B) | SHA-256 Prefixes (`s7 / s19 / s41`) |
|---|---:|---|---:|---:|---|
| `parent` (`PointerRoPE`) | `19,414,789` | `7, 19, 41` | `1,500` | `233,069,891–193` | `751adf21 / 48707691 / 66b29778` |
| `graft_cdce` (`+CDCEByteAdapter`) | `19,872,171` | `7, 19, 41` | `1,500` | `238,584,123–505` | `f329dcf3 / 1f2fa070 / 91cbbda1` |
| `dense_ctrl` (`+SiLU MLP`) | `19,810,566` | `7, 19, 41` | `1,500` | `237,825,275–593` | `aff596ed / 74b5c85a / 393dbdf2` |
| `sham_ctrl` (`+Zeroed CDCE`) | `19,872,171` | `7, 19, 41` | `1,500` | `238,583,741–123` | `f6d9e641 / c6326291 / 738f18cd` |

*(Raw diagnostics note: `x7_bridge` returned `available: false (No module named 'experiments.x6')` because `build_notebooks.py` packaged `experiments/x7/` without `experiments/x6/`; unused by HEX-V3 NB4, noted for completeness.)*

---

## 3. Forensic Side-by-Side: Raw Corrupt Confirm vs. True Rescored Confirm

| Variant | Raw `nb4_full.json` Confirm View Acc (Bug: `disable_donor=True`) | Raw Confirm 4-View Joint | **True Rescored Confirm View Acc (`disable_donor=False`)** | **True Confirm 4-View Joint** | Why Raw Output Diverged |
|---|---:|---:|---:|---:|---|
| `parent` | `21.09%` | `0.00%` | **`21.09%`** | `0.00%` | Had no donor; unaffected by stuck switch |
| `graft_cdce` | `30.99%` | `3.13%` | **`19.01%`** | `0.00%` | Stuck `disable_donor=True` stripped biased donor offset |
| `dense_ctrl` | `2.08%` (`valid=2.6%`) | `0.00%` | **`19.79%`** (`valid=100%`) | `0.00%` | Stuck `disable_donor=True` removed `dense_mlp`'s state-token range bias |
| `sham_ctrl` | `31.77%` | `2.08%` | **`19.79%`** | `0.00%` | Stuck `disable_donor=True` stripped constant sham offset |

---

## 4. Complete True Rescored Results (3-Seed Means & Per-Seed Details)

### 4.1 Overall 5-Stage Process Funnel (Pooled 3-Seed Means)

| Split | Variant | Valid State | View Acc | World Resp | Rend Invar | 4-View Joint | Entropy | Top-Token Conc. |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Dev** (`L=4,8`) | `parent` | `100.0%` | **`27.86%`** | `22.92%` | `76.04%` | `0.00%` | `1.8066` | `90.89%` |
| **Dev** (`L=4,8`) | `graft_cdce` | `100.0%` | `27.60%` | `22.92%` | `73.96%` | `0.00%` | `1.8421` | `91.41%` |
| **Dev** (`L=4,8`) | `dense_ctrl` | `100.0%` | `27.34%` | `15.63%` | **`83.33%`** | `0.00%` | `1.8002` | `95.05%` |
| **Dev** (`L=4,8`) | `sham_ctrl` | `100.0%` | `27.08%` | `22.92%` | `76.04%` | `0.00%` | `1.8063` | `92.97%` |
| **Confirm** (`L=8,16`) | `parent` | `100.0%` | **`21.09%`** | **`44.79%`** | `54.17%` | `0.00%` | `1.8316` | `82.55%` |
| **Confirm** (`L=8,16`) | `dense_ctrl` | `100.0%` | `19.79%` | `27.08%` | **`71.88%`** | `0.00%` | `1.7714` | `91.67%` |
| **Confirm** (`L=8,16`) | `sham_ctrl` | `100.0%` | `19.79%` | `36.46%` | `63.54%` | `0.00%` | `1.8075` | `89.32%` |
| **Confirm** (`L=8,16`) | `graft_cdce` | `100.0%` | `19.01%` | `31.25%` | `68.75%` | `0.00%` | `1.8205` | `89.32%` |

### 4.2 Per-Seed View Accuracy & Wall-Clock Breakdown

| Variant | Seed 7 Dev / Conf (`Time`) | Seed 19 Dev / Conf (`Time`) | Seed 41 Dev / Conf (`Time`) | Donor Grad Norm (`7 / 19 / 41`) | Donor Scale (`7 / 19 / 41`) |
|---|---|---|---|---|---|
| `parent` | `27.34% / 19.53%` (`231.3s`) | `28.91% / 21.09%` (`235.1s`) | `27.34% / 22.66%` (`231.4s`) | N/A | N/A |
| `graft_cdce` | `27.34% / 19.53%` (`370.2s`) | `28.91% / 18.75%` (`371.8s`) | `26.56% / 18.75%` (`371.3s`) | `0.545 / 0.925 / 0.588` | `0.361 / 0.399 / 0.355` |
| `dense_ctrl` | `27.34% / 18.75%` (`331.1s`) | `27.34% / 20.31%` (`327.6s`) | `27.34% / 20.31%` (`326.3s`) | N/A | N/A |
| `sham_ctrl` | `25.78% / 18.75%` (`272.9s`) | `28.12% / 20.31%` (`271.6s`) | `27.34% / 20.31%` (`268.7s`) | `0.488 / 0.726 / 0.504` | `0.320 / 0.311 / 0.314` |

### 4.3 Per-Family & Per-Depth View Accuracy (True 3-Seed Means)

| Split | Variant | `dyck_stack` | `pointer_graph` | `automata` | `register_alu` | Depth Low | Depth High |
|---|---|---:|---:|---:|---:|---:|---:|
| **Dev** | `parent` | `40.63%` | **`38.54%`** | **`16.67%`** | `15.63%` | `L4: 31.25%` | `L8: 24.48%` |
| **Dev** | `graft_cdce` | **`41.67%`** | `37.50%` | `15.63%` | `15.63%` | `L4: 31.25%` | `L8: 23.96%` |
| **Dev** | `dense_ctrl` | **`41.67%`** | `36.46%` | `15.63%` | `15.63%` | `L4: 30.73%` | `L8: 23.96%` |
| **Dev** | `sham_ctrl` | `40.63%` | `36.46%` | `15.63%` | `15.63%` | `L4: 30.73%` | `L8: 23.44%` |
| **Confirm** | `parent` | **`31.25%`** | `17.71%` | `25.00%` | **`10.42%`** | `L8: 26.04%` | **`L16: 16.15%`** |
| **Confirm** | `graft_cdce` | `28.13%` | `13.54%` | `25.00%` | `9.38%` | `L8: 25.52%` | `L16: 12.50%` |
| **Confirm** | `dense_ctrl` | `27.08%` | **`17.71%`** | `25.00%` | `9.38%` | `L8: 24.48%` | `L16: 15.10%` |
| **Confirm** | `sham_ctrl` | `29.17%` | `16.67%` | `25.00%` | `8.33%` | `L8: 25.52%` | `L16: 14.06%` |

*(Random 8-state uniform baseline is `12.50%` view accuracy, `0.00%` 4-view joint.)*

---

## 5. True Paired Statistical Tests (McNemar `n=384` Views & 4-View Bootstrap `n=96` Families)

| Split | Contrast | McNemar View $\Delta$ | discordant (`ctrl-only / treat-only`) | Exact McNemar `p` | Holm-Adj `p` | Significant (`<0.05`) |
|---|---|---:|---:|---:|---:|---|
| **Dev** | `graft_cdce vs parent` | `-0.26 pp` | `2 / 1` | `1.0000` | `1.0000` | No |
| **Dev** | `dense_ctrl vs parent` | `-0.52 pp` | `4 / 2` | `0.6875` | `1.0000` | No |
| **Dev** | `sham_ctrl vs parent` | `-0.78 pp` | `5 / 2` | `0.4531` | `1.0000` | No |
| **Dev** | `graft_cdce vs sham_ctrl` | `+0.52 pp` | `1 / 3` | `0.6250` | `1.0000` | No |
| **Dev** | `graft_cdce vs dense_ctrl` | `+0.26 pp` | `1 / 2` | `1.0000` | `1.0000` | No |
| **Confirm** | `graft_cdce vs parent` | `-2.08 pp` | `11 / 3` | `0.0574` | `0.2869` | No |
| **Confirm** | `dense_ctrl vs parent` | `-1.30 pp` | `11 / 6` | `0.3323` | `1.0000` | No |
| **Confirm** | `sham_ctrl vs parent` | `-1.30 pp` | `11 / 6` | `0.3323` | `1.0000` | No |
| **Confirm** | `graft_cdce vs sham_ctrl` | `-0.78 pp` | `6 / 3` | `0.5078` | `1.0000` | No |
| **Confirm** | `graft_cdce vs dense_ctrl` | `-0.78 pp` | `7 / 4` | `0.5488` | `1.0000` | No |

All 4-view family bootstraps across true rescored splits are `DEGENERATE_ZERO_VARIANCE` (`0/96` vs `0/96`).

---

## 6. True Repaired Frozen Causal Intervention Observatory (`dev`, per seed)

| Arm | `disable_pointer` Flip (`acc Δ / KL`) | `disable_donor` Flip (`acc Δ / KL`) | `disable_discrete_fiber` Flip (`acc Δ / KL`) | `disable_polar_fiber` Flip (`KL`) | `disable_attention` Flip (`KL`) |
|---|---|---|---|---|---|
| `parent` | `4.7–100%` (`-3.9 to -11.7 pp / 3.63–7.68`) | `0%` (`0.0 / 0.0`) | N/A | N/A | `4.7–15.6%` (`0.73–3.37`) |
| `graft_cdce` | `10.9–50.8%` (`-3.1 to -14.1 pp / 1.31–5.10`) | `54.7–60.9%` (`0.0 to -3.9 pp / 0.06–0.10`) | **`64.8–71.9%` (`-1.6 to -7.0 pp / 0.08–0.11`)** | `2.3–3.1%` (`0.002–0.008`) | `7.0–10.2%` (`0.19–5.43`) |
| `dense_ctrl` | `100%` (`-21.1 to -27.3 pp / 0.92–1.54`) | `96.1–100%` (`-23.4 to -27.3 pp / 0.84–1.03`) | N/A | N/A | `3.9–99.2%` (`0.81–3.54`) |
| `sham_ctrl` | `99.2–100%` (`-7.8 to -19.5 pp / 2.74–7.93`) | `69.5–79.7%` (`0.0 to -4.7 pp / 0.12–0.15`) | `57.0–60.2%` (`0.0 to -0.8 pp / 0.08–0.11`) | `0%` (`0.0`) | `5.5–43.8%` (`0.11–0.75`) |

Key mechanistic observations:
1. **`CDCE` IS causally wired (unlike Gen B native `0/6,144`),** driving `55–61%` top-1 flips (`65–72%` via discrete $\Delta_1$ fiber alone; Polar fiber stays clean at `0.002–0.008` KL), yet in `sham_ctrl` an additive constant-bias donor also absorbed `70–80%` flips (`KL 0.12–0.15`) by simply adjusting per-state base logit biases!
2. **Why accuracy plateaued at `~27.5%` dev (`top_pred_conc = 91–95%`):** Training purely with single-token final answer cross-entropy for `1,500` steps on random `L=1..3` tables yields partial marginal bias alignment (`dyck_stack` 41%, `pointer_graph` 37–39%) without multi-hop composition (`register_alu` 15.6%, `automata` 15.6%, OOD `L16` `12.5–16.2%` near chance).

---

## 7. Next Actionable Hypotheses (For `NB3` / Follow-Up Graft V3)

1. **Await `NB1`, `NB2`, `NB3` GPU archives:** `NB3` explicitly tests standalone **`NeonCDCEModel`** (with `LM + NonDilutedCognitiveRouter` and cosine rule extractor) and **`HitchhikerHexcoreDecomposedModel`** (`S3`, `S9`, `S20`) alongside `PointerRoPEModel`, isolating whether `CDCE` helps more as an **in-trunk architectural core** than as a post-hoc `log_p_unified` output adapter.
2. **Add Intermediate-State Supervision & Longer Horizon Curriculum in Graft V3:** `HEX-V3` already provides exact `intermediate_states[0..L]`. Grafting `CDCE` with explicit step-by-step state consistency supervision or testing `X7` (where the Elendril parent ALREADY achieves `82.9%` joint on `X01–X12`) will test Hexcore on a genuinely competent parent rather than an unconverged `PointerRoPE` parent.
