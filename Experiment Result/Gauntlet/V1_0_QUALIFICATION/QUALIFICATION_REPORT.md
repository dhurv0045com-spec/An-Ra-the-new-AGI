# GAUNTLET v1.0 Qualification Report

- **Target Branch / Base Commit:** `Elendril` (`96376e38cb008b9586d261fd874f0a61d234162e`)
- **Gauntlet / Scorer / Protocol Versions:** `1.0.0` / `gauntlet-scorer-v1.0` / `gauntlet-protocol-v1.0`
- **Hardware Profile:** Local Windows 11 CPU (`Python 3.11.15`, `torch 2.14.0+cpu`, `cuda_available=false`)
- **X7B Campaign Isolation:** Zero modifications to `experiments/x7b/`, `notebooks/ELENDRIL_V8_X7B*`, `Experiment Result/V8-X7B/`, or `tests/test_x7b_*`.

---

## 1. Executive Summary

GAUNTLET v1.0 is implemented and CPU-qualified as a permanent, standalone, versioned evaluation instrument under `gauntlet/` with CLI (`python -m gauntlet ...`), immutable test registry (`57/57` executable contracts across `I01`–`I06`, `D01`–`D09`, `A01`–`A12`, `L01`–`L10`, `C01`–`C13`, `G01`–`G03`, `E01`–`E04`), diff-driven test planner, shared single-pass frozen inference context, multi-axis scorecard, anti-fabrication diagnostic engine, independent cold verifier, and sealed panel custody.

**Distinction between engineering qualification and learned-model research:**
- **Engineering readiness (QUALIFIED ON CPU):** All 13 qualification test suites (`tests/test_gauntlet_*.py`), all Palantiri Level-7 checks (`level=7`, `doctor GREEN_SIGNAL`, `calibrate 6/6`, `shield 4/4`), all planted-defect negative controls, and all 7 bounded CLI qualification runs + strict cold rescore verifications passed.
- **Historical S20/S50 checkpoint evaluation (`BLOCKED_MISSING_ARTIFACT`):** `python -m gauntlet discover` verified zero trained `.pt` checkpoints or Kaggle result archives exist on local disk; no S20/S50 training was launched. Disposable tiny `X7CognitiveModel` checkpoints (`Base` and `P-Ref+`, `is_fixture=True`, zero training) were used strictly to verify adapter, non-mutation, diagnostic anti-fabrication, and compatible comparison workflows.

---

## 2. Architecture & Key Design Decisions

1. **Palantiri Reuse without Duplication:**
   - Reuses `detect_truth_leaks`, `score_typed_output`, `decode_generated_bytes`, `validate_byte_decoder_resilience`, `validate_fp16_autocast_forward_backward`, `validate_end_to_end_lifecycle`, `verify_split_disjointness`, `exact_mcnemar_test`, `holm_bonferroni_adjust`, `bootstrap_paired_families`, `ConfirmLock`, `CheckpointCatalog`, `dump_json_safe`, `measure_process_memory_bytes`, and `synthesize_scientific_interpretation`.
   - Documented overrides & feedback in `gauntlet/docs/PALANTIRI_GAPS_AND_OVERRIDES.md` and `gauntlet/docs/PALANTIRI_FEEDBACK.md`.
2. **Load-Once, Evaluate-Many (`EvaluatedContext`):**
   - T2 cognition (`C01`–`C13`), component (`A04`–`A09`), and efficiency (`E03`) suites share one batched panel pass (`public_anchor_v1`: 22 families × 4 views = 176 views in `standard`), avoiding redundant inference.
3. **Multi-Axis Scorecard & Non-Collapsing Dimensions:**
   - Integrity invariants (`PASS`/`FAIL`), data entropy (`bits`), parameter/throughput efficiency (`params`, `tok/s`), and cognition (`0–100%` per family and 4-view joint) are kept on separate axes. `quick` runs are marked `rankable=False`.
4. **Anti-Fabrication Epistemic Guard (`gauntlet/diagnostics/engine.py`):**
   - Low cognition (`< 50%`) without white-box lesion/gradient defects is strictly classified `OBSERVED_LIMITATION_CAUSE_UNKNOWN` with multiple competing hypotheses and cost-ranked discriminating next tests.
5. **57-Tester Coverage Matrix (`COVERAGE_MATRIX.json`):**
   - `55` tests `IMPLEMENTED_CORE` (`T0`/`T1`/`T2`) + `2` tests `IMPLEMENTED_OPT_IN_T3` (`L09`, `L10`, isolated clone only, gated on `max_tier >= T3`). `T4` generates `T4ExperimentProposal` specs and never auto-launches training.

---

## 3. Planted-Defect Verification ("Testing the Testers")

Every implemented core tester was verified against deliberate positive oracles and planted negative defects:

| Planted Defect / Fixture | Expected Catch | Observed Result |
|---|---|---|
| Prompt truth leak (`private_gold=...`) | `I02` FAIL | Caught (`FAIL`, `leak_count > 0`) |
| Corrupted `.pt` & mismatched parent SHA | `I01` FAIL | Caught (`FAIL`, `checkpoint_load_error` / `parent_sha256_mismatch`) |
| Broken gold disagreeing with public oracle | `I03` FAIL | Caught (`FAIL`, oracle-gold mismatch) |
| Adversarial `0xB5`, missing EOS, malformed, unknown OP | `I04` PASS (discriminates without crash) | `I04` PASS (`8/8` probes, Palantiri Level-7 byte shield PASS) |
| Non-deterministic policy | `I05` FAIL | Caught (`FAIL`, `nondeterministic_repeated_generation`) |
| Tampered `SCORES.json` numerator/denominator | `verify_run` FAIL | Caught (`verified=False`, mismatch reported) |
| Duplicated & cross-split leaked dataset | `D02` FAIL | Caught (`FAIL`, `verify_split_disjointness` overlap) |
| Relevant edit preserving gold | `D05` FAIL | Caught (`FAIL`, `relevant_edit_did_not_change_gold`) |
| Constant-answer shortcut dataset | `D06` FAIL | Caught (`FAIL`, `max_shortcut_accuracy=1.0`) |
| Underdetermined 1-demo F17 induction | `D07` FAIL | Caught (`FAIL`, `compat=2`) |
| Detached `_x7_evidence` mechanism (`P-Ref+`) | `A02` & `A03` FAIL → `CONFIRMED_DEFECT` | Caught (`A02` FAIL, `A03` FAIL, `confirmed_defects >= 1`) |
| Detached `_x7_donor` graft (`D-GRAFT+`) | `A11` FAIL | Caught (`FAIL`, zero donor gradient) |
| FP16 `-1e9` mask overflow module | `A12` FAIL | Caught (`FAIL`, `c10::Half` overflow) |
| Broken objectives (`wrong_reduction`, `label_insensitive`, `eos_leak`, `broken_bellman`) | `L01`, `L03`, `L04`, `L05` FAIL | All 4 caught (`FAIL`) |
| `RandomBytePolicy` low cognition without white-box probe | `OBSERVED_LIMITATION_CAUSE_UNKNOWN` | Enforced (`>= 2` competing hypotheses, ranked next probes) |
| Incompatible profiles (`standard` vs `quick`) | `compare_runs(..., require_compatible=True)` rejected | Rejected (`compatible=False`) |
| Repeated access to `sealed_confirm_v1` | `SEALED_REPEATED_ACCESS` | Incomplete → `PENDING_CONFIRMATION`; 2nd open → `SEALED_REPEATED_ACCESS` |

---

## 4. Bounded Local CPU Qualification Runs (`$env:TEMP/gauntlet_qual_v1`)

All 7 bounded CLI runs executed on CPU with `updates_performed=0` for T0–T2 runs (1–2 disposable-clone T1 checks on `algo_x7b`/`ckpt_*`), `weights_mutated=false`, and `verify --strict` returning `verified=true`:

| Run | Kind | Executed / Planned | Integrity | 4-View Joint (`C12`) | Overall Score | Wall (s) | Peak RSS (MB) | Verified |
|---|---|---:|---|---:|---:|---:|---:|---|
| `data_std` (`public_anchor_v1`, T1) | `data` | 14 / 14 | `PASS` | — | `null` | 0.09 | 206.3 | `true` |
| `algo_x7b` (`pure-ce-x7b-v1`, T1) | `algorithm` | 12 / 12 | `PASS` | — | `null` | 3.45 | 300.6 | `true` |
| `pol_oracle` (`ExactOraclePolicy`, T2) | `model` (`fixture`) | 25 / 25 | `PASS` | `100.0%` (`regret=0.0`) | `100.0%` | 0.32 | 206.7 | `true` |
| `pol_shortcut` (`FamilyShortcutPolicy`, T2) | `model` (`fixture`) | 25 / 25 | `PASS` | `0.0%` | `0.0%` | 0.25 | 206.9 | `true` |
| `pol_random` (`RandomBytePolicy`, T2) | `model` (`fixture`) | 25 / 25 | `PASS` | `0.0%` | `0.0%` | 0.27 | 206.4 | `true` |
| `ckpt_base` (`Base` tiny, T2) | `checkpoint` (`fixture`) | 37 / 37 | `PASS` | `0.0%` | `0.0%` | 4.99 | 307.1 | `true` |
| `ckpt_pref` (`P-Ref+` tiny, T2) | `checkpoint` (`fixture`) | 37 / 37 | `PASS` | `0.0%` | `0.0%` | 27.83 | 319.8 | `true` |

**Cost Savings & Zero Unnecessary Training Evidence:**
- `gauntlet plan --subject branch --ref Elendril --base HEAD~1 --profile quick` selected only `["I01", "I02", "I04"]` (0 training, 0 optimizer, 0 cognition tests).
- Data-only audit (`data_std`) completed all 14 checks across 176 cases in `0.09s` with `0` gradient steps.
- `Base` vs `P-Ref+` checkpoint comparison (`cmp_ckpts`, `compatible=true`) confirmed identical pre/post SHA-256 weight digests (`8d6f2c6b8f5c...` and `e156d0dbc81d...`, `weights_mutated=false`) and `unknown_causes=1` (`OBSERVED_LIMITATION_CAUSE_UNKNOWN`, because untrained tiny fixtures have no learned competence and Gauntlet refused to fabricate an architectural blame claim).
- `ExactOraclePolicy` vs `RandomBytePolicy` paired comparison (`176` cases, `44` parent clusters): `delta=+1.00`, McNemar exact `p=2.09e-53` (Holm-adjusted `4.18e-53`), Cohen's `h=3.14`.

---

## 5. Known Limitations & Next Steps

1. **Trained S20/S50 Checkpoints:** Historical AN-RA checkpoints reside outside this local checkout (`BLOCKED_MISSING_ARTIFACT`). Once owner-supplied `.pt` or Palantiri result archives are attached locally, run `python -m gauntlet run --subject checkpoint --checkpoint <path> --profile standard --max-tier T2`.
2. **Legacy V8/X1 Byte Adapter Coverage:** `PalantiriPolicyAdapter` wraps any `ObservablePolicy`; direct standalone `.pt` hydration currently targets `X7CognitiveModel` (`X7_ARCHITECTURES`) and `CheckpointCatalog` stores. Additional historical model loaders can be registered in `gauntlet/adapters/models.py` with reference parity tests.
3. **Hardware Scope:** Local qualification ran on CPU only (`cuda_available=false`); GPU latency (`E02`) and CUDA AMP scaling remain to be profiled on GPU hardware.

---

## 6. Exact Reproduction Commands

```bash
python -m anra_v5.palantiri level
python -m anra_v5.palantiri doctor
python -m anra_v5.palantiri calibrate
python -m anra_v5.palantiri shield
python -m pytest tests/test_gauntlet_registry_and_planner.py tests/test_gauntlet_integrity_and_data.py tests/test_gauntlet_arch_and_algo.py tests/test_gauntlet_cognition_and_diag.py -v
python -m pytest tests/test_elendril_tree.py tests/test_planthir_two_agent_manuals.py tests/test_planthir_level7.py tests/test_x7b_math.py -q
python -m gauntlet discover
python -m gauntlet list
python -m gauntlet run --subject data --profile standard --max-tier T1 --out /tmp/g_data
python -m gauntlet run --subject algorithm --profile standard --max-tier T1 --out /tmp/g_algo
python -m gauntlet run --subject model --policy oracle --profile standard --max-tier T2 --out /tmp/g_oracle
python -m gauntlet verify --run /tmp/g_oracle --strict
```
