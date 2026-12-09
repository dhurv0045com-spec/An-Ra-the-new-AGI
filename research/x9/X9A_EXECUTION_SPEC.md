# AN-RA V8-X9A — Discovery and Experimental Innovation (Execution Specification)

## 0. Execution Directive & Platform Foundation
- **Target Git Branch:** `Elendril` (synced to `5844acfb16e7c56b6516a20f0e08701584e89979`).
- **Platform Baseline:** **Palantiri Level 8** (`PLANTHIR_LEVEL = 8`, `anra-planthir-level8-v1`) + **GAUNTLET v2.0.0** (`61` permanent testers, `9` rating profiles) + **HEXCORE Gen C-V5/V6/V7** (`D01`–`D19`, `HX01`–`HX13`).
- **Scope of This Deliverable:** Build, verify, and ship **X9A (`ELENDRIL_V8_X9A_KAGGLE_T4X2.ipynb`)** along with the shared X9 registry, custody contract, `ScientificObligationLedger`, and `X9A_TO_X9B_HANDOFF.json` protocol ready for **X9B** (validation, mandatory `20M`/`50M` scaling, and integration).
- **Honest Provenance Law:** CPU execution covers `T1` mathematical verification, `HX01`–`HX13` + `REG_X8_01`–`REG_X8_14` regression tests, `u0000` FP16 autocast / `0xB5` smoke checks across all X9A models, Palantiri Level-8 CLI custody/replay, and tiny single-job canary custody. Full `S9` and `S20` training, historical T2 GPU screening, and candidate selection execute on Kaggle Dual T4 (`cuda:0`, `cuda:1`).

---

## 1. X9A Scientific Philosophy: S9 Discovery Laboratory + Invented Error-Localized Modular Operator Library (`X9-ELMOL`)

X8 proved three structural facts:
1. Adding HEXCORE modules onto an unconconditioned transformer without `curator_identifiable` data or residual-delta routing degrades performance (`H1` `-7.29 pp` vs Sham), whereas Curator (`H3` `+9.38 pp`) + `N08` (`H6` `+25.00 pp`) + `GAUNTLET G-N07-RESCUE` (`G-FEEDBACK` `+16.67 pp`, `5x` over `H7`) deliver real capability gains.
2. Per-step `HexCoreMuonV2` spectral clipping caused an `11x-29x` GPU bottleneck; Gen C-V5 `HexCoreMuonV3` + `WeylAmortizedSpectralGuard` cures this via $W + \Delta W$ Weyl amortized bounds.
3. Output-head-only DSR (`R2-DSR-N09`) suffered `75 pp` forgetting from shared-backbone drift; Gen C-V7 `LayerwiseCSBGSNPAdapter` (`N09-v6` Thm 50) + Gen C-V7 `PDTAM` (`D18` Thm 48) + `bezout_transpose_factorize` (`Thm 49b`) target these exact bottlenecks.

In **X9A**, primary exploration runs on **S9** (`~9.1M` params: `width=384, layers=5, query_heads=6, kv_heads=3, head_dimension=64, ffn_width=1152, context_length=640`) across **18 research arms (`A01`–`A18`)**:
- **Invented Mechanism `A18` (`X9-ELMOL` — Error-Localized Modular Operator Library):** Unifies four discoveries into one native computational subsystem:
  1. A **cosine-key addressable bank** of modular operators (reusable across families & renderings).
  2. **Adaptive halted computation depth** (up to 4 refinement steps controlled by `ExecutedMetacognitiveController`).
  3. **N07-v5 Soft-RMS Residual-Delta routing** (`alpha * (z_state - rms_match * z_lang)`) preventing language-head shortcut suppression.
  4. **Error-localized residual-credit loss** targeting the modular operator selector whenever candidate syntax is valid (`struct_res == 0`) yet operand/operator composition disagrees.
  Paired strictly against **`X9-ELMOL-Sham`** (`<= 2%` param parity, rolled token-local sham with identical depth/parameter count).

---

## 2. X9A Experimental Ledger (`54` Registered Jobs: `44` S9 + `6` S20 Bridges + `4` GAUNTLET Corrective Slots)

| Arm ID | Hypothesis / Focus | Architecture | Scale | Objective | Optimizer | Data Recipe | Seeds | Jobs |
|---|---|---|---|---|---|---|---|---:|
| `A01` | Ordinary S9 reference | `X9-S9-Ref` | `S9` | `pure-ce` | `adamw` | `broad_fresh` | `7, 19` | `2` |
| `A02` | `D07` Curator v2 vs `A01` | `X9-S9-Ref` | `S9` | `pure-ce` | `adamw` | `curator_v2` | `7, 19` | `2` |
| `A03` | `D15` N08-v5 latent internalization | `X9-N08v5` | `S9` | `n08v5-latent-internalize` | `adamw` | `n08_latent_curriculum` | `7, 19` | `2` |
| `A04` | `D19` Coprime-depth operator discovery (Thm 49b) | `X9-N08v5` | `S9` | `coprime-bezout-terminal` | `adamw` | `coprime_depth` | `7, 19` | `2` |
| `A04-NonInv` | `CE-52` non-invertible semigroup control | `X9-S9-Ref` | `S9` | `coprime-bezout-terminal` | `adamw` | `coprime_depth` | `7, 19` | `2` |
| `A05` | `D13` N07-v5 residual competence routing | `X9-N07v5` | `S9` | `n07v5-residual-ce` | `adamw` | `curator_v2` | `7, 19` | `2` |
| `A05-Sham` | Matched N07-v5 sham control (`<=2%` params) | `X9-N07v5-Sham` | `S9` | `n07v5-residual-ce` | `adamw` | `curator_v2` | `7, 19` | `2` |
| `A06` | `D09/D12` Contextual dual-cone execution | `X9-N07v5` | `S9` | `pure-ce` | `adamw` | `curator_v2` | `7, 19` | `2` |
| `A07` | `D05` Contractive cone geometry | `X9-N07v5` | `S9` | `n07v5-residual-ce` | `adamw` | `n08_latent_curriculum` | `7, 19` | `2` |
| `A08` | `D17` Four-cell counterfactual learning | `X9-N08v5` | `S9` | `four-cell-invariance` | `adamw` | `four_cell_cf` | `7, 19` | `2` |
| `A09` | `D17` Representation-independent alignment | `X9-N08v5` | `S9` | `four-cell-invariance` | `adamw` | `four_cell_cf` | `7, 19` | `2` |
| `A10` | `D18` PDTAM dynamic memory (Thm 48) | `X9-PDTAM` | `S9` | `pure-ce` | `adamw` | `dynamic_memory` | `7, 19` | `2` |
| `A11` | Equal-capacity Recency-Sink memory control | `X9-RecencySink` | `S9` | `pure-ce` | `adamw` | `dynamic_memory` | `7, 19` | `2` |
| `A12` | `D19` Layerwise CSB-GSNP continual (`N09-v6`) | `X9-CSB-GSNP` | `S9` | `csb-gsnp-continual` | `adamw` | `continual_multi_skill` | `7, 19` | `2` |
| `A12-FT` | Naive continual fine-tune control | `X9-S9-Ref` | `S9` | `pure-ce` | `adamw` | `continual_multi_skill` | `7, 19` | `2` |
| `A13` | `D04` Executed metacognitive controller | `X9-Metacog` | `S9` | `metacog-executed-rl-ce` | `adamw` | `metacog_voi_active` | `7, 19` | `2` |
| `A14` | `D16` MuP + SFPE function-preserving growth | `X9-SFPE` | `S9` | `n07v5-residual-ce` | `adamw` | `curator_v2` | `7, 19` | `2` |
| `A15-AdamW` | Integrated Triplet with AdamW (matched optimizer bakeoff) | `X9-Triplet` | `S9` | `n07v5-residual-ce` | `adamw` | `curator_v2` | `7, 19` | `2` |
| `A15-MuonV3` | Integrated Triplet with `HexCoreMuonV3` (Weyl amortized) | `X9-Triplet` | `S9` | `n07v5-residual-ce` | `muon_v3` | `curator_v2` | `7, 19` | `2` |
| `A16` | `D17` Meta-learning equivariant adaptation | `X9-N08v5` | `S9` | `meta-equivariant` | `adamw` | `meta_task_distribution` | `7, 19` | `2` |
| `A17` | Adaptive computational depth | `X9-AdaptiveDepth` | `S9` | `metacog-executed-rl-ce` | `adamw` | `curator_v2` | `7, 19` | `2` |
| `A18` | **Invented:** Error-Localized Modular Operator Library (`ELMOL`) | `X9-ELMOL` | `S9` | `elmol-error-localized` | `adamw` | `curator_v2` | `7, 19` | `2` |
| `A18-Sham` | Matched `ELMOL` sham control (`<=2%` params) | `X9-ELMOL-Sham` | `S9` | `elmol-error-localized` | `adamw` | `curator_v2` | `7, 19` | `2` |
| `B-S20` | Selected `S20` Capacity Bridges (`X9-S9-Ref`, `X9-Triplet`, `X9-ELMOL`) | 3 archs | `S20` | `n07v5-residual-ce` / `elmol` | `adamw` | `curator_v2` | `7, 19` | `6` |
| `G-CORR` | Preregistered GAUNTLET corrective slots (`PreregisteredCorrectiveRule`) | `dynamic` | `S9` | `dynamic` | `adamw` | `dynamic` | `7, 19` | `2` |
| `G-EXT` | Additional capacity/confirm bridge slot | `dynamic` | `S9` | `dynamic` | `adamw` | `dynamic` | `7, 19` | `2` |
| **Total X9A** | | | | | | | | **`54`** |

*(Wait: `23` S9 arms × `2` seeds = `46` S9 fits + `6` S20 bridges + `2` primary `G-CORR` corrective slots = `54` jobs — `2` slots of `G-CORR` fit cleanly within a ~8–10h dual-T4 session!)*

---

## 3. Historical Recovery, Defect Prevention (`REG_X8_01..14`), & X9B Handoff
- **Historical Checkpoints (`X8A/X8B`, `X6`, `X7`, `X2`, `V715`, `V7`, `V6`):** Scanned automatically via `CheckpointCatalog`, deduplicated by file SHA-256, strictly tagged `exact_resume` vs `inference_only` vs `NO_WEIGHTS_ARCHIVE` (fixing X8's weights-missing `X8_ALL_69_RESULTS.zip` blind spot), screened frozen at `T2`, and reconciled in `ScientificObligationLedger`. Missing artifacts never block X9A.
- **Exact Checkpoints Export (`X9A_FULL.zip`):** Contains actual verified binary weights, optimizer/scaler/RNG states, mechanism states, donor manifests, GAUNTLET scorecards, and **`X9A_TO_X9B_HANDOFF.json`** selecting up to 3 archs, 3 algorithms, 2 data strategies, 1 memory + 1 metacog candidate, and integrated triplets based strictly on development evidence (NEVER sealed confirmation).
