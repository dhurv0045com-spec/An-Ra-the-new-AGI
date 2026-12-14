# Universal Model Adapter, Checkpoint Custody & Historical Support Contract

## 1. Canonical Custody & Deduplication (`gauntlet/v3/custody.py`)
Every checkpoint file inspected from a `.zip` FULL archive or local directory produces an immutable `CheckpointAncestryRecord` recording separately:
1. **`checkpoint_id` & `member_path`** — physical archive location.
2. **`artifact_sha256`** — raw `.pt` byte digest.
3. **`parameter_sha256` & `parameter_count`** — canonical hash sorted over `(tensor_key, shape, dtype, contiguous raw bytes)`, ignoring training timestamps, filenames, or optimizer slots.
4. **`checkpoint_format`** — explicitly distinguishes `exact_resume` (`model_state_dict` + `optimizer_state_dict` + `rng_state`), `inference_only` (V9/V9.1 `spec + model`), `state_dict_only`, `unparsed_binary`, and `missing`.
5. **`duplicate_of_checkpoint_id`** — links identical parameter hashes while preserving distinct experimental treatments/filenames (`I09` / D23 compliance).

> Never claim an `inference_only` checkpoint can restore exact training state, and never evaluate a weight file whose `load_state_dict(..., strict=True)` fails.

## 2. Source-Pinned Multi-Generation Adapters (`gauntlet/v3/adapters.py`)

| Generation | Underlying Model Class | Adapter Class | Supported Interfaces | Unsupported Interfaces |
|---|---|---|---|---|
| **V9.1** | `experiments.v91.model.Utility(base, mode)` | `V91UtilityCheckpointAdapter` | `decision_logits_4cand`, `price_slopes`, `v3_decision_fresh_v1`, `numeric_mute_intervention` (`:numeric`/`:value`/`:sham`) | `open_ended_byte_generation` |
| **V9** | `experiments.v9.readout.PriceReadout` / `X9-Metacog` | `V9PriceReadoutCheckpointAdapter` / `X9ByteLMCheckpointAdapter` | `decision_logits_4cand` (`v3_decision_fresh_v1`); full byte LM + `v3_comp_reuse_ladder_v1` for `A-legacy` | `open_ended_byte_generation` (non-legacy `PriceReadout`) |
| **X9A** | `experiments.x9.models.build_x9_model` | `X9ByteLMCheckpointAdapter` | `byte_generation`, `candidate_logprob_4cand`, `v3_decision_fresh_v1`, `v3_comp_reuse_ladder_v1`, `ablate_mechanism` | — |
| **X8 / V5–V7.15 / Hitchhiker** | Archive-dependent | `HistoricalEvidenceAdapter` | `historical_receipt_audit` | `direct_v3_hydration` (unless compatible local module supplied) |

## 3. Cross-Branch Safety Guarantee
`gauntlet.v3.adapters` imports `experiments.*` modules lazily inside each adapter `__init__`. On branches where `experiments/v91/`, `experiments/v9/`, or `experiments/x9/` are absent (e.g., `palantiri`, `neon/hexcore-grand-discovery`, `hitchhiker`), importing `gauntlet.v3` succeeds cleanly and `qualify_and_hydrate_checkpoint` marks unhydratable Elendril checkpoints `BLOCKED` with the explicit `ImportError` reason rather than crashing.
