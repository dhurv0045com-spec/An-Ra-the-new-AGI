# BALAH / JANUS NOVA — Central Research Knowledge Base

**Updated:** 2027-01-02 · **Branch:** `BALAH` · **Experiments Covered:** Through `DIA-95`

> A strictly evidence-based ledger of discoveries, failures, mathematical insights, and next decisions. Every number traces to committed curated JSON under `Experiment Result/Gauntlet/`.

---

## 1. Established Findings
1. **Scaling alone does not fix relational or memory bottlenecks (`NOVA12_AUDIT`):** Across `S20/S50/S100`, all 10 fits scored `120/120` on familiar planning yet dropped to `16/120` on reordered fields and `4/240` on complete distant counterfactual overwrite pairs (`4.60–5.02` byte KV half-life).
2. **`MSE` on L2-normalized vectors causes exact $O(1/D)$ world-model gradient collapse (`DIA-91`):** On real frozen `nova2_s100_s7` ($D=640$), switching `F.mse_loss(normalize(p), normalize(t))` to `(1 - cos(p, t)).mean()` amplified `latent_dyn` gradient by **`320.07×`** (exact theory $D/2 = 320.00\times$) and collapsed `ALG07` imbalance from **`19,286×` → `3.01×`** (with `0.05 * null_cal`).
3. **`A03` intervention contract repaired & verified (`DIA-91`):** Mapping `"mute"` → `"zero_ssm_kv"` (`"zero_attn"` on Nova 1) and `"sham"` → reversible `sham_mode=True` gives `8.7–14.7` score deltas with exact `weight_digest` restoration across real checkpoints.
4. **Original `T-1` halting discard bug confirmed and structurally solved (`DIA-91`, `DIA-94`, `DIA-95`):** Nova 1/2 `halt_heads` moved only position `T-1` (dropped by `score_choices`). Pointwise causal `PointwiseAdaptiveWorkspace` gives `halt_delta = 0.0788–0.1607` on scored positions `0..T-2` with `max_future_leak = 0.0`.
5. **Exact string equality `s == k` is replaceable (`DIA-92`):** `LevelB_LearnedBinding` (zero `s == k`) achieved **`98.4%`** renamed, **`85.9%`** far, and **`60.9%`** zero-shot JSON transfer (`Ctrl_FlatByte`: `12.5%`).
6. **Outcome-grounded demonstration conditioning defeats wording fragility (`DIA-92`):** Across 3 operations (`FIRST`, `LATEST`, `SECOND_LATEST`) on completely disjoint wording, `DemoConditionedOpInferer` hit **`100.0%`** vs `LiteralLookup` (`33.3%`) and `CharTrigram` (`27.8%`).

## 2. Strong Evidence
- **Targeted explicit deletion (`DIA-93`):** Under balanced 50/50 deletion (no always-delete shortcut), `DeltaObjectMemory` scored **`100.0%`** (tying full causal attention) vs **`50.8%`** for Nova 2 scalar-decay KV, GRU, and sham (`+49.2pp`).
- **Causal probing defeats confounder inversion (`DIA-93`):** Under `0.95 → 0.05` inversion, `obs_only` collapsed to **`4.5%`** (`u=-1.101`) while `probe_aware` achieved **`100.0%`** on probed cases (`u=-0.059`).
- **Learned latent MPC beats reactive baselines (`DIA-93`):** Zero-simulator-access `LatentMPCPlanner` reached **`+2.25`** (`H=1`) and **`+2.11`** (`H=4`) on `keys_doors` vs `reactive_greedy` (`+1.95`) and `random` (`+1.04`).
- **Consolidate after diversity, not prematurely (`DIA-94`):** `consolidate_after_ABC` hit **#1 retention (`85.5%`)** and **`84.4%`** on World D (vs `61.6%` / `47.5%` when prematurely freezing after World A alone).

## 3. Promising Hypotheses
- **Chunkwise parallel DeltaNet scan + zero-init gated workspace residual (`JanusNovaThree v1`):** Likely removes both the `15.5×` speed penalty and early-training interference observed in `DIA-95`.
- **Self-supervised surprise-peak boundary segmentation:** Proposed fix for `LevelC_RawSlotReader`'s failure to discover record boundaries from raw bytes.
- **Multi-hop temperature annealing in `LevelB_LearnedBinding`:** Sharpens soft cosine matching to lift `3-hop` accuracy (`23.4% → >90%`).

## 4. Rejected Hypotheses
- **Naive end-to-end competitive Slot Attention from 4-way final-answer CE alone (`DIA-92`, `REJECT`):** `LevelC_RawSlotReader` collapsed to **`3.1%`** (worse than `Ctrl_FlatByte`'s `24.1%`).
- **Premature single-world core freezing (`DIA-94`, `REJECT`):** Freezing after World A blinded the representation to World B/C/D latent factors (`D=47.5%`).
- **Current `JanusNovaThree v0` as a replacement for `Nova 2` (`DIA-95`, `HOLD / REVISE`):** Scored `68.8%` (`105s`) vs `Nova 2` (`84.4%`, `13.8s`) and `nova3_sham` (`78.1%`).

## 5. Unresolved Contradictions
- `DeltaObjectMemory` achieved `100.0%` on balanced explicit deletion yet only `24.6–26.0%` on 4-value overwrite (`attn`: `49.2%` / `42.2%`) in 220 steps. Orthogonal key initialization or larger `d_key` should resolve this.
- `LatentMPCPlanner` beat heuristics on `keys_doors` (`+2.25`) yet failed on `unseen_combo` (`-0.16` to `-0.34` vs oracle `+1.13`).
- `JanusNovaThree` fresh-init `ALG07` ratio (`1,151.72`) remains above `100` due to `null_head` vs `lm_head` scale at step 0.

## 6. Important Mathematical Insights
- $\|p/\|p\| - t/\|t\|\|_2^2 / D = \frac{2}{D}(1 - \cos(p, t))$ — any dimension-averaged MSE over normalized vectors silently shrinks world-model gradients by $D/2$ (`DIA-91`).
- Record-boundary segmentation, not string equality, dominates the gap between parsed (`97.8%`) and raw-byte (`3.1%`) relational reasoning (`DIA-92`).

## 7. Useful Mechanisms (Promoted)
- Scale-invariant cosine dynamics loss `(1 - cos(p, t)).mean()` (`DIA-91`).
- `A03` real `mute`/`sham` reversible intervention contract (`DIA-91`).
- `LevelB_LearnedBinding` cosine span binder & `DemoConditionedOpInferer` (`DIA-92`).
- `DeltaObjectMemory` for key-targeted erasure (`DIA-93`, pending parallel scan for LM embedding).
- `PointwiseAdaptiveWorkspace` (with zero-init residual gate planned for v1) & `consolidate_after_ABC` (`DIA-94`).

## 8. Known Limitations
- All new `DIA-92`–`DIA-95` experiments ran on compact local RTX 4050 prototypes (`pilot` scale, synthetic/structured environments), not full-scale `S20/S50` language corpora or open-world agents.
- `BALAH_JANUS_NOVA12_RESUME.zip` lacks optimizer state; existing `S20/S50/S100` weights remain read-only references.
- Live Kaggle `2×T4` execution of `BALAH_JANUS_NOVA3_KAGGLE_T4X2.ipynb` is pending.

## 9. Research Opportunities
1. Add self-supervised byte-level surprise boundary loss to `LevelC_RawSlotReader`.
2. Replace sequential loop in `DeltaObjectMemory` with chunkwise parallel DeltaNet scan (`arXiv:2412.06464`).
3. Pair `DemoConditionedOpInferer` with `LevelB_LearnedBinding` so zero-wording generalization runs without exact `s == k`.
4. Test compositional dynamics generalization (`unseen_combo`) with modular factorized transition heads.

## 10. Next Decisions
- Keep **`Nova 2`** (`84.4%` pilot, `13.8s`) as the active general byte-LM reference.
- Build **`JanusNovaThree v1`** (parallel DeltaNet + zero-init gated pointwise workspace + balanced `null_head` weight) and require it to beat `Nova 2` on the matched pilot **before** running the full Kaggle `2×T4` `S20` campaign.

---

## Update — `DIA-96` through `DIA-98` (2027-01-02 Iteration)
- **`DIA-96` (`PROMOTE` `LevelB2_SharpBinding`, `PROMISING` `LevelC2_SurpriseSeg`):** Multi-scale span encoding + sharp cosine binding lifted zero-`s==k` mean **`60.7% → 72.1%` (`+11.4pp`)**, **`100.0%` renamed**, **`53.1%` 3-hop (`+29.7pp`)**, and **`71.9%` zero-shot JSON**. Self-supervised byte-surprise segmentation lifted parser-free accuracy **`4.6×` (`3.1% → 14.3%`)** over naive Slot Attention.
- **`DIA-97` (`PROMOTE` `ChunkedDeltaMemory` + `FactorizedCausalWorldModel`):** Exact 4-step Neumann chunked parallel Gated DeltaNet delivered **`7.16×` speedup** (`241.83 → 33.76 ms` at `T=192`) and **`100.0%`** balanced deletion (`4.22s` vs `14.48s`). Factorized causal world model jumped **`unseen_combo` return from `-0.34` → `+1.187`** (`+1.527`, beating scripted oracle `+1.13` return; `goal_rate=6.2%`).
- **`DIA-98` (`PROMISING` `JanusNovaThree v1`):** `4.8×` faster than v0 (`105.4s → 22.0s`), beat `Nova 2` (`72.9%`) & `sham` (`72.9%`) at `180` steps (`74.0%/76.0%`), tied `Nova 2` across both seeds at `400` steps (`80.2%/81.2%`), and `nova3_v1_no_slots` hit **#1 (`81.2%`, `do=95.8%`)** at `180` steps — isolating `CausalRelationalMix` as the next component to drop for `v2`. `ALG07` ratio cut `2.5×` (`1,151.7 → 453.3`, still `> 100`). *(Correction logged in `DIA-99`: `DIA-95`/`DIA-98` used non-existent pillar names `key_door_plan`/`direction_pred` that silently fell back to `fair_null_abstain`, inflating earlier `mean_acc` numbers.)*

---

## Update — `DIA-99` through `DIA-100` (2027-01-02 Iteration)
- **`DIA-99` (CRITICAL BUG FIX + `JanusNovaThree v2` `ALG07 PASS`):** Discovered and fixed silent `fair_null_abstain` fallback (`key_door_plan`/`direction_pred` → `temporal_pomdp_plan`/`chaotic_seq_physics` with `PILLARS_PHASE1` assertions) in `tools/run_dia99.py` and `tools/build_nova3_notebook.py`. Removed `CausalRelationalMix` + Xavier-initialized `null_head` → **`ALG07 = 5.07–14.77` (`PASS < 100.0`, 4,040× improvement vs Nova 2 S100!)**; `s20` aligned to **`20,948,523` params (`head_dim=64`)**. On corrected `REAL_PILLARS` (`400` steps, 2 seeds): `nova2_pilot` **`70.31%`** vs `nova3_v2_pilot` **`67.19%`** (seed `19` best single run **`72.9%`**, `do=100.0%`; inspector confirmed live causal `zero_delta_memory` shift `6.54`). On cold paired anti-shortcut counterfactual stress: BOTH collapsed (`nova2` `0.69%`, `nova3_v2` `0.0%`; reordered planning `50%` single / `0%` paired; distant & renamed overwrites `~25%` chance / `0%` paired).
- **`DIA-100` (`REJECT` `LevelC3_SurprisePeaks`, `LevelB2` bimodal seed insight):** Fixed-window (`14`-byte) NMS surprise-peak slicing collapsed to **`4.7%`** (`prose=20.3%`, beating `C2`'s `17.2%`, but compact panels `1.6–3.1%`). `LevelC2_SurpriseSeg` confirmed boundary overflow (`mean_boundaries = 41.2/22.7` vs `n_spans = 12`). `LevelB2_SharpBinding` showed sharp bimodal seed variance (**seed `7`: `93.3%`**, `100%` renamed/`prose`, `93.8%` JSON, `90.6%` 3-hop/`fork`, `81.2%` wording vs seed `19`: `50.9%`); demo modes tied at `31.2%` because `DIA-96`/`DIA-100` evaluated `last_model` (seed `19`).

---

## Update — `DIA-101` through `DIA-105` (Independent Audit Remediation & New Evidence, 2027-01-02)
- **`DIA-101` (`PROMOTE` foundation, `L2`):** Repaired offline notebook zero-repo imports, `nova3-resume-v2` state machine (fail-closed supervisor, `weights_only=True`-safe RNG, AMP-skip tracking, 1-ULP `1.19e-7` continuation, FP16/FP32 inspector reload), `curriculum.py` unknown-family `ValueError` + `UNLOCK` reachability, prefix consistency (`prefix_max_diff=0.0`), padding masking (`0.0`), granular ablations, and architecture-aware `A03` (`Nova 1` rejects `sham`; `Nova 2/3` distinct `mute != sham`). `Stage0 10/10 PASS`, `HOOKS_VALID` (`21` probes), `ALG07 = 5.118`.
- **`DIA-102` (`PROMOTE` benchmark, `L2`):** 4-split latent-first benchmark (`0` byte/entity/perm overlap, balanced `25%` planning, `A..I` single-edit CF families); all 9 shortcut controls `<= 13.9%` paired vs `PRIVILEGED_STRUCTURED_ORACLE = 100.0%`.
- **`DIA-103` (`PROMOTE` failure-map insight, `L4`):** Measured **`syntax_grad_share = 54.32%`**, `content = 42.99%`, **`answer = 2.69%`** under `A_lm_ce`. Candidate/CF ranking (`D`/`E`) roughly doubled paired CF (`nova2`: `5.8% -> 12.7%`; `nova3_v2`: `7.9% -> 12.5%`), while `B`/`C` collapsed to label priors (`0.0%` on stages `1..7`, `query_swap_flip_rate = 0.0%`). `ChunkedDeltaMemory` stayed at `24.2–25.8%` even with oracle write/read keys.
- **`DIA-104` (`PROMOTE` `E_pairwise_cf` & `Proposer`, `PROMISING` `CausalEntityStateBinder` & `EBER`):** `B2v2` 5-seed: `4/5` hit `76.8–83.9%` (`json 81.2–90.6%`), seed `19` collapsed (`37.0%`); autonomous demos (`25–47%`) exposed `~35–40pp` gap vs privileged selection (`59–84%`). `EBER_plus_change_and_inv` hit `9.7%` CF (`+51%` rel. over `6.4%`). `ResidualRelationshipProposer` matched exhaustive (`100%` hit, `91` vs `496` ops = `5.45×` fewer) on hierarchical interactions (`20%` pure XOR). On untouched `LOCKED_TEST` (3 seeds): **`nova2_pairwise_cf` (`11.1%` CF, `2.64×` `lm_ce`'s `4.2%`)** > `nova3_v3_cand_rank` (`8.5%` CF, `+2.2pp` vs `v2`, `+2.3pp` vs `-binder`, `+1.9pp` vs `sham`).
- **`DIA-105` (`MIXED`, `L3–L4`):** `JanusWorldV2` eliminated reward farming (`repeat_open = -0.24`, `0.0%` goals) and rule disclosure. In-family `wm_adaptive_h5` hit `37.5%` (`keys_doors_v2`) & **`45.8%` (`noisy_distractor_v2`, `EIG` beat non-`EIG`)** vs `4.2%` random, but zero-shot `unseen_combo_v2` collapsed to `4.2%` goals / `0.0%` `DECLARE_IMPOSSIBLE` (overturning `DIA-97`). Task-ID-free matched replay `37.3%` vs naive `30.2%` (`D=50.4%` vs `74.6%`). `EarlyExitAdaptiveWorkspace` cut `75%` ops (`16.3×` latency) at `1.0` step for both easy/hard.

## Capabilities Matrix (`A`–`P`, Strict Evidence Classification)

| Cap | Description | Status | Supporting Evidence |
| --- | --- | :---: | --- |
| **A** | Learn useful representations from raw observations | **PARTIALLY DEMONSTRATED** | `EBER` (`+51%` rel. CF), `nova2_pairwise_cf` (`22.1%` single / `11.1%` CF on `LOCKED_TEST`); far from mastery |
| **B** | Preserve entity identities across presentation changes | **PARTIALLY DEMONSTRATED** | `LevelB2v2` (`81.2–90.6%` zero-shot JSON on 4/5 seeds, supplied boundaries); raw bytes weak (`<=11.1%`) |
| **C** | Learn which observations refer to same underlying object | **PARTIALLY DEMONSTRATED** | Supplied-boundary cosine binding (`LevelB2v2`); raw-byte segmentation unsolved (`C2=14.3%`, `C3=4.7%`) |
| **D** | Distinguish stable identity from changing state | **PARTIALLY DEMONSTRATED** | `CausalEntityStateBinder` (`+2.2pp` `LOCKED_TEST` CF in `v3`); `EBER` factorized `(id, state, role)` |
| **E** | Retrieve relevant info after long intervening histories | **FAILED** (raw LM/DeltaNet) | `DIA-103` `ChunkedDeltaMemory` `24.2–25.8%` at 14 writes; `NOVA12` `4/240` distant pairs |
| **F** | Update and selectively delete remembered info | **PARTIALLY DEMONSTRATED** | Exact balanced deletion shortcut fixed in `DIA-102`; raw models fail `DIA-102` rich-op memory |
| **G** | Select useful relationships without exhaustive search | **DEMONSTRATED** (hierarchical) | `ResidualRelationshipProposer`: `100%` hit, `91` vs `496` ops (`5.45×`); pure XOR `20%` |
| **H** | Combine learned relationships on unfamiliar problems | **FAILED** | `DIA-105` zero-shot `unseen_combo_v2`: `4.2%` goals; `DIA-102` `G_early_causal_hop` weak on raw bytes |
| **I** | Predict different consequences for alternative actions | **DEMONSTRATED** (in-family) | `CausalBeliefWorldModel` `dyn_loss=0.0166`, `37.5–45.8%` goal rate in-family vs `4.2%` random |
| **J** | Infer hidden mechanisms through observation & intervention | **FAILED** (zero-shot no-leak) | `JanusWorldV2` `TEST_SWITCH` (no rule leak): `wm` `0.0%` `DECLARE_IMPOSSIBLE` vs script `91.7%` |
| **K** | Select informative actions when uncertain | **PARTIALLY DEMONSTRATED** | `wm_eig_h4` (`25.0%`, `+0.11`) beat `wm_mpc_h4` (`16.7%`, `-0.03`) under `noisy_distractor_v2` |
| **L** | Plan toward a goal in an unfamiliar environment | **PARTIALLY DEMONSTRATED** | `keys_doors_v2` `37.5%` / `noisy_distractor_v2` `45.8%`; unseen combo `4.2%` |
| **M** | Detect situations where current knowledge is insufficient | **PARTIALLY DEMONSTRATED** | `null_head` calibrated (`ALG07=5.12`); `unseen_combo_impossible` `0.0%` zero-shot |
| **N** | Transfer prior knowledge to a related unfamiliar world | **PARTIALLY DEMONSTRATED** | Task-ID-free `matched_episodic_replay`: `37.3%` vs naive `30.2%` (`+7.1pp`), `joint=51.7%` |
| **O** | Adapt without destroying useful previous knowledge | **PARTIALLY DEMONSTRATED** | `ewc_regularized`: `D=84.9%` (`ABC=31.6%`); `replay`: `ABC=37.3%` (`D=50.4%`) |
| **P** | Demonstrate all capabilities inside one integrated model | **UNTESTED** / **FAILED** | Raw-byte LMs (`Nova 2/3 v3`) and `CausalBeliefWM` remain separate modules pending `DIA-106+` |
