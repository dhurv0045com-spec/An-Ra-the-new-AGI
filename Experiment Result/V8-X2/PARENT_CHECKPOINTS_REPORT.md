# ELENDRIL V8-X2 Parent Checkpoints — Deep Cryptographic, Architectural & Behavioral Audit

**Archive Audited:** `C:\Users\ankit\Downloads\ELENDRIL_V8_X2_PARENT_CHECKPOINTS.zip`  
**Archive Size / SHA-256:** `4,934,743,726` bytes (`4.60 GiB`) · `b59075a284e5949c12b9c80c34d567bd73566a91c4ce64076d5e725505f2aa9d`  
**Total ZIP Entries:** `163` (`X2_DESIGN_REGISTRY.json` + `6` complete X1 S20 parent job trees)  
**Audit Receipt JSON:** [PARENT_CHECKPOINTS_AUDIT.json](file:///C:/Users/ankit/Downloads/An-Ra-X7-execution/Experiment%20Result/V8-X2/PARENT_CHECKPOINTS_AUDIT.json)  
**Cross-Checked Against:** [OWNER_RUN_03.md](file:///C:/Users/ankit/Downloads/An-Ra-X7-execution/Experiment%20Result/V8-X2/OWNER_RUN_03.md), [OWNER_RUN_03_METRICS.json](file:///C:/Users/ankit/Downloads/An-Ra-X7-execution/Experiment%20Result/V8-X2/OWNER_RUN_03_METRICS.json)

---

## 1. Executive Verdict & Exact Archive Scope

This `4.60 GiB` bundle is a **verified, full `exact_resume` + milestone parent checkpoint package** containing **6 of the 138 registered jobs** (`X2_DESIGN_REGISTRY.json`, `base_ceiling = 126`) from X1/X2 Owner Run 3 (`worker_source = 98b9e3318bfa3c02024685bd8668323065f62811`):

- **3 × `A1 F-cap` (capacity-matched non-copy baseline, `19,947,988` params):** seeds `7, 19, 41` at `u2368`.
- **3 × `A2 R-noedge` (relational-slot + copy/pointer model without graph edges, `20,444,212` params):** seeds `7, 19, 41` at `u2368`.

**What it IS:**  
1. Cryptographically intact (`84/84` manifest SHA-256 components pass) bit-for-bit reproductions of the Owner Run 3 `F-cap` and `R-noedge` checkpoints, complete with `u2368` (`LATEST`) and `u2304` (`PREVIOUS`) transactions, `AdamW` optimizer states, per-job RNG states, shared initial backbones (`u0000`), and inference milestones (`u0592`, `u1184`, `u1472`, `u2368`).
2. Ready for frozen `BII-FROZEN`, `H4736` extended continuation, `T13` transfer parent reuse, and historical cognitive screening (subject to the V5 `.bin` transaction ingestion caveat noted in §7).

**What it is NOT:**  
It does **not** contain checkpoints for `A0` (`P`, `R`), `B0`, `J`, `F`, `P-capR`, `IIIa` (`U-1`, `U-2`, `U-4`), `IIIb` (`DM`, `DM-add`, `P2`, `R2`, `U-P`, `PS`), `IV_HARD_TASKS`, or `T13`/`T14` children (`132/138` other registered jobs).

---

## 2. Cryptographic Custody, Lineage & Owner Run 3 Cross-Check

Every component inside both `LATEST` (`u2368`) and `PREVIOUS` (`u2304`) checkpoint transactions was streamed directly from the ZIP (`4 MiB` chunks) and verified against its `manifest.json` without modifying or unpacking binaries to the repository:

| Metric / Invariant | Result | Details |
|---|---|---|
| Manifest component SHA-256 & byte-size checks | **`84 / 84 PASS`** | `6` jobs × `2` tx (`u2304`, `u2368`) × `7` components (`cursor.json`, `ledger.json`, `model.bin`, `optimizer.bin`, `rng.bin`, `scheduler.json`, `training_state.json`) |
| `LATEST` -> `PREVIOUS` parent chain | **`6 / 6 PASS`** | Every `LATEST/training_state.json` `parent_checkpoint_sha256` equals `PREVIOUS` object ID |
| `LATEST/model.bin` == `milestones/u2368/model_inference.bin` | **`6 / 6 PASS`** | Identical byte-for-byte SHA-256 on all 6 checkpoints |
| Paired-seed `shared_backbones/init_backbone_s*.bin` parity | **`3 / 3 PASS`** | `s7`: `39001e72...`, `s19`: `8c2161d3...`, `s41`: `f5d96f0f...` shared identically by `F-cap` & `R-noedge` |
| `OWNER_RUN_03_METRICS.json` `latest_checkpoint_sha256` match | **`6 / 6 EXACT`** | 64-hex exact match on all 6 jobs |
| `strict=True` PyTorch `X1TypedModel` load (`build_x1_s20_model`) | **`6 / 6 PASS`** | `0` missing keys, `0` unexpected keys, `0` `NaN`/`Inf` tensors |

### Per-Job Custody & Run 3 Reference Table

| Job ID | Arch | Seed | Params | Updates | Tokens | Wall (s) | `LATEST` Checkpoint SHA-256 (exact == Run 3) | Run 3 Dev Acc (2,304 ep) |
|---|---|---:|---:|---:|---:|---:|---|---:|
| `X1-A1-S20-F-cap-standard-s7` | `F-cap` | 7 | 19,947,988 | 2,368 | 7,566,751 | 1,217.6 | `ce639bf796123d78657e3b5d84d517cf50b5710a5ee9573d59066771af1c9970` | 28.69% |
| `X1-A1-S20-F-cap-standard-s19` | `F-cap` | 19 | 19,947,988 | 2,368 | 7,568,146 | 1,221.3 | `3477c07b22af5100021d6f7f3f7bfe475d1131002bbb24190c8b5c72b44cace6` | 32.64% |
| `X1-A1-S20-F-cap-standard-s41` | `F-cap` | 41 | 19,947,988 | 2,368 | 7,569,151 | 1,221.9 | `34bc685a760c018f57526cb1de258afbf131d89ddf818fb6ac2fbdde8e23cf3a` | 22.96% |
| `X1-A2-S20-R-noedge-standard-s7` | `R-noedge` | 7 | 20,444,212 | 2,368 | 7,566,751 | 1,543.8 | `bd9b71061b2b26b341c2625ffee8d3e0ca343144e23ec129cb887b86d375480a` | 63.85% |
| `X1-A2-S20-R-noedge-standard-s19` | `R-noedge` | 19 | 20,444,212 | 2,368 | 7,568,146 | 1,546.9 | `eedd813f2f97f45eab63c8f15a017a5d6215633f9da06faa4f9eb63299cc79d1` | 59.85% |
| `X1-A2-S20-R-noedge-standard-s41` | `R-noedge` | 41 | 20,444,212 | 2,368 | 7,569,151 | 1,547.5 | `f2f2137bf8eb99149b79b0ac6129c43261850e552523d42e8e48617007f0cf97` | 62.02% |

- Note on identical paired token counts: within each seed (`s7: 7,566,751`, `s19: 7,568,146`, `s41: 7,569,151`), `F-cap` and `R-noedge` processed the exact same number of tokens on the identical `x1-d1h-v1` pack cursor (`sequence_ordinal = 2368`), confirming strictly matched data exposure.
- `X2_DESIGN_REGISTRY.json` (`sha256: df00cb63528389d1d14b71bd898e5f902aee5032c2686dc5c5866a2fd477fc35`, `schema: elendril-x2-design-registry-v2`) pins `source_commit = 9ffc60e3e16adf9cf68e8f1551b19a5d5d5dbf02`, `base_counts_by_block`: `I_X1_CORE=36`, `IIIa_ORIGINAL_U=12`, `IIIb_NEW_MECHANISMS=30`, `IV_HARD_TASKS=24`, `V_HORIZON_4736=6`, `CONF_SOURCE=6`, `CONF_T13=6`, `CONF_T14=6`.

---

## 3. Architectural Parameter Anatomy (`R-noedge` vs. `F-cap`)

Both architectures share the identical **19,881,876-parameter** S20 Transformer trunk (`embedding`, `12` dense transformer blocks, output heads, `init_l2 ~ 132.46`). Their entire structural difference lies in the specialist heads (**net `+496,224` parameters** on `R-noedge`):

- **`F-cap` Specialist Branch (`66,112` params, `4` tensors):**
  - `cap_in.{weight,bias}` (`[64, 512]` + `[64]`, L2 `3.5945`) and `cap_out.{weight,bias}` (`[512, 64]` + `[512]`, L2 `3.5433`) — a purely residual bottleneck with `copy_enabled = False`.
- **`R-noedge` Specialist Subsystem (`562,336` params, `35` tensors):**
  - **Token / Goal Projections (`132,096` params):** `tok_proj` (`[128, 512]`, L2 `5.0648`), `goal_q_proj` (`[128, 512]`, L2 `5.0624`), `tok_ln.{weight,bias}` (`[512]`).
  - **Relational Slot Memory (`149,504` params):** `slots_init` (`[8, 128]`, L2 `0.7082`), `slot_q/k/v` (`[128, 128]`), `slot_gru` (`3×128×128`), `read_ln`.
  - **Iterative No-Edge Message Aggregator (`206,495` params):** `noedge_gru`, `noedge_mlp_1/2` (`128 <-> 159`), `agg_mlp_1/2` (`128 <-> 256`), `noedge_ln`, `agg_ln`.
  - **Pointer / Copy Gate (`74,241` params):** `q_proj` (`[64, 512]`, L2 `3.5984`), `k_proj` (`[64, 512]`, L2 `3.6171`), `r_to_ptr` (`[64, 128]`, L2 `1.7618`), `gate.{weight,bias}` (`L2 = 1.1123`, `bias L2 = 1.9472`).

---

## 4. Developmental Backbone Drift & Convergence Trajectory (`u0000 -> u2368`)

Measuring `||W_backbone(u) - W_backbone(u0000)||_F` across all milestones reveals an asymmetric mechanistic signature between the two architectures:

| Job ID | Init L2 (`u0000`) | Final L2 (`u2368`) | `u0592` Drift | `u1184` Drift | `u1472` Drift | `u2368` Drift | Late Delta (`u2304 -> u2368`, 64 steps) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `F-cap s7` | 132.469 | 132.389 | 8.503 | 10.670 | 11.146 | **11.463** | **0.3070** |
| `F-cap s19` | 132.465 | 132.369 | 8.534 | 10.496 | 10.872 | **11.323** | **0.2934** |
| `F-cap s41` | 132.460 | 132.274 | 8.218 | 10.136 | 10.534 | **10.900** | **0.2923** |
| `R-noedge s7` | 132.469 | 136.422 | 8.495 | 10.308 | 10.699 | **11.072** | **0.2894** |
| `R-noedge s19` | 132.465 | 136.449 | 8.469 | 10.366 | 10.728 | **11.062** | **0.2414** |
| `R-noedge s41` | 132.460 | 136.368 | 8.164 | 10.031 | 10.367 | **10.724** | **0.2728** |

- **Key Mechanistic Finding:** On every seed (`7`, `19`, `41`), `F-cap` shows **greater backbone drift** (`+0.39`, `+0.26`, `+0.18` L2) AND **larger late-stage weight churn** (`u2304 -> u2368`: mean `0.2976` vs. `0.2679`) while achieving less than half `R-noedge`'s accuracy (`28.10%` vs `61.91%` in Run 3). Lacking a pointer/copy mechanism, `F-cap` forces gradients into the shared S20 Transformer trunk, whereas `R-noedge` stabilizes earlier and delegates relational copy lookup to its external slot/pointer parameters.
- Around **`~75–77%`** of total shared-backbone Frobenius adaptation occurs during the first quarter (`u0000 -> u0592`), tapering cleanly by `u2368` as cosine LR decays to `1.000e-5`.

---

## 5. Optimizer (`optimizer.bin`) `exact_resume` State Audit

All `6/6` `optimizer.bin` payloads at `u2368` were decoded and audited:

- **Groups:** `2` decoupled `AdamW` parameter groups (`70` weight tensors at `weight_decay = 0.1`, `48` norm/bias/gate/slot tensors at `weight_decay = 0.0`, covering all `118` tensors cleanly).
- **Hyperparameters & Schedule State:** `lr = 1.0000039602153582e-05` (`min_step = max_step = 2368`), `betas = [0.9, 0.95]`, `eps = 1e-08`.
- **Moment Health (`0` `NaN`/`Inf`):** All `118` `exp_avg` and `exp_avg_sq` tensors finite (`exp_avg` L2 `0.2009–0.2426`, `exp_avg_sq` L2 `~0.0058–0.0063`), establishing full **`exact_resume`** fidelity (not weights-only) for continuation to `H4736` or derivative fine-tuning.

---

## 6. Live CPU Frozen Behavioral Verification (`72` Balanced Dev Episodes / Model)

Each `u2368` checkpoint was loaded (`strict=True`) into `build_x1_s20_model` and evaluated frozen (`X1S20ObservablePolicy(mode="raw")` + `evaluate_x1_worlds_batched`) on a balanced `72`-episode dev panel (`dev_per_family = 1` × `12` families × `6` presentation views):

| Job ID | Strict Load | Live 72-Ep Acc | Answerable (`X01–09,11`) | Unans (`X10,12`) | Run 3 Full Dev Acc (2,304 ep) | Weights Mutated |
|---|---|---:|---:|---:|---:|---|
| `F-cap s7` | `PASS` | **18.06%** | 13.33% | 41.67% | 28.69% | `False` |
| `F-cap s19` | `PASS` | **33.33%** | 28.33% | 58.33% | 32.64% | `False` |
| `F-cap s41` | `PASS` | **18.06%** | 11.67% | 50.00% | 22.96% | `False` |
| **`F-cap Mean`** | **`3/3`** | **`23.15%`** | **`17.78%`** | **`50.00%`** | **`28.10%`** | **`0/3`** |
| `R-noedge s7` | `PASS` | **76.39%** | 73.33% | 91.67% | 63.85% | `False` |
| `R-noedge s19` | `PASS` | **59.72%** | 61.67% | 50.00% | 59.85% | `False` |
| `R-noedge s41` | `PASS` | **76.39%** | 81.67% | 50.00% | 62.02% | `False` |
| **`R-noedge Mean`** | **`3/3`** | **`70.83%`** | **`72.22%`** | **`63.89%`** | **`61.91%`** | **`0/3`** |

Live CPU inference directly confirms both the massive pointer/copy advantage (`+47.69 pp` on the 72-episode panel, driven by answerable accuracy jumping from `17.78%` to `72.22%`) and zero weight mutation during frozen evaluation. *(Run 3 full dev panel shows the same hierarchy at `n = 2,304` episodes: `61.91%` vs `28.10%`, `+33.81 pp`; the 72-episode panel uses `dev_per_family=1` and exhibits higher small-sample variance across seeds.)*

---

## 7. Actionable Integration Notes for X2 & X9A

1. **Immediate X2 Parent Reuse:** All 6 checkpoints are ready to drop into X2 Kaggle resume sessions (`H4736` extension from `2368 -> 4736` using `LATEST` `exact_resume`, `T13`/`T14` transfer parent initialization, or `BII-FROZEN` evaluation) without rerunning X1 training (`~2.30` worker hours of T4 compute preserved).
2. **Note for X9A Historical Ingestion (`experiments/x9/historical.py`):** This archive uses Palantiri's V5 transactional format (`model.bin`, `optimizer.bin`, `rng.bin` inside `checkpoints/<job_id>/objects/<sha256>/`, `anra-v5-checkpoint-transaction/v1` manifests), whereas X9A's current scanner in `experiments/x9/historical.py` checks `WEIGHT_EXTENSIONS = {".pt", ".pth", ".safetensors", ".ckpt"}` and X6–X9 builders. If you attach `ELENDRIL_V8_X2_PARENT_CHECKPOINTS.zip` to X9A and want X9A's automated historical screener to ingest it live (rather than classifying it as `NO_WEIGHTS_ARCHIVE`), `experiments/x9/historical.py` will need `.bin` transaction-manifest detection + `X1TypedModel` (`build_x1_s20_model`) adapter support added cleanly.
