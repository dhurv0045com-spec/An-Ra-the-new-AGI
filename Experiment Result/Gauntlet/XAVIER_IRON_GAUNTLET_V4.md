# GAUNTLET v4.0 Evaluation — Pure Rust Xavier Iron Sensor (`xavier_iron.dll`)

- **Run date (UTC):** `2026-12-25T20:00:04Z` | **SIMD:** `AVX2+FMA` | **Params:** `6,420` (`ConceptSkillNet`, `16 → 96 → 48 → 2` + linear skip)
- **Selfcheck:** `PASS` (`2/2` panels) | **Calibrate-v4:** `PASS` (`28/28` testers calibrated)
- **Palantiri Level-8 shields:** `10/10` passed | **Total `ADAPTER_ERROR`:** **`0`** across all 9 runs
- **Cold-rescore bundle parity:** `numeric_readout = EXACT (true)`, `choice_scorer = EXACT (true)`
- **Curated JSON:** [`xavier_iron_gauntlet_v4.json`](xavier_iron_gauntlet_v4.json) *(raw `EVIDENCE.jsonl`, `.exe`, `.dll`, `.xirn`, `.pt`, and `.zip` kept outside Git per `AGENTS.md`)*

## Suite A — `numeric_readout` (Native Sensor Contract)

- **Stage 0:** **`PASS=7, FAIL=0, NOT_APPLICABLE=3, ADAPTER_ERROR=0`**
- **Stage 1 (before & after native Rust training) & Cold Rescore:** **`PASS=4, FAIL=0, NOT_APPLICABLE=10, ADAPTER_ERROR=0`**
  - `I01` weight_immutable: **`1.0000` (PASS)**
  - `I02` serial_batch_parity: **`1.0000` (PASS)**
  - `E01` parameter_count: **`6,420` (PASS)**
  - `E02` cases_per_sec: **`11,780.30 cases/s` live / `10,612.89 cases/s` cold (PASS)**

## Suite B — `choice_scorer` (Full Text-Rendered Reasoning Battery)

- **Stage 0:** **`PASS=7, FAIL=0, NOT_APPLICABLE=3, ADAPTER_ERROR=0`**
- **Stage 1 Live & Cold Rescore:** **`PASS=5, FAIL=8, NOT_APPLICABLE=1, ADAPTER_ERROR=0`**

| ID | Category | Status | Metric | Value | Note |
|---|---|---|---|---:|---|
| `I01` | integrity | **PASS** | `weight_immutable` | `1.0000` | Exact immutability verified |
| `I02` | integrity | **PASS** | `serial_batch_parity` | `1.0000` | Exact `bs=1` vs batch parity |
| `I03` | integrity | **PASS** | `non_truncation_rate` | `1.0000` | Strict parser hygiene |
| `A03` | architecture | **FAIL** | `causal_net_drop` | `0.1250` | Below passing threshold |
| `A04` | architecture | **N/A** | `stopping_coupling` | `-` | Fixed-depth skill MLP has no halting controller |
| `C01` | cognition | **FAIL** | `accuracy` | `0.1250` | Depth-6 sensor baseline |
| `C02` | cognition | **FAIL** | `accuracy` | `0.1875` | Sensor baseline |
| `C03` | cognition | **FAIL** | `accuracy` | `0.5000` | Sensor baseline |
| `C04` | cognition | **FAIL** | `accuracy` | `0.2500` | Sensor baseline |
| `C05` | cognition | **FAIL** | `parent_joint_accuracy` | `0.0000` | Sensor baseline |
| `C06` | cognition | **FAIL** | `clean_4shot_accuracy` | `0.5000` | No in-context gain |
| `C07` | cognition | **FAIL** | `unseen_renderer_accuracy` | `0.0625` | Sensor baseline |
| `E01` | efficiency | **PASS** | `parameter_count` | `6,420` | — |
| `E02` | efficiency | **PASS** | `cases_per_sec` | `981.62` | `1,276.92` cold rescore |

## Honest Interpretation

Matches C++20 `xavier12_cpp.dll` ([`XAVIER12_CPP_GAUNTLET_V4.md`](XAVIER12_CPP_GAUNTLET_V4.md)): all engineering, integrity, determinism, parser, and efficiency gates pass with `0` `ADAPTER_ERROR` and exact cold-rescore parity. `C01–C07` fail as expected for a 6,420-parameter 16-channel sensor MLP without sequence attention or language pretraining — see [`XAVIER_IRON_SEQ_GAUNTLET_V4.md`](XAVIER_IRON_SEQ_GAUNTLET_V4.md) for the full pure Rust sequence reasoning transformer (`XavierIronSeq`).
