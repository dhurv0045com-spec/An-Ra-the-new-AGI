# GAUNTLET v4.0 Evaluation — Pure C++20 Xavier 12 (`xavier12_cpp.dll`)

- **Run date (UTC):** `2026-12-25T18:56:15Z` | **SIMD:** `AVX2+FMA` | **Params:** `6,420` (`ConceptSkillNet`, `16 → 96 → 48 → 2` + linear skip)
- **Selfcheck:** `PASS` (`2/2` panels) | **Calibrate-v4:** `PASS` (`28/28` testers calibrated)
- **Palantiri Level-8 shields:** `10/10` passed | **Total `ADAPTER_ERROR`:** **`0`** across all 9 runs
- **Cold-rescore bundle parity:** `numeric_readout = EXACT (true)`, `choice_scorer = EXACT (true)`
- **Curated JSON:** [`xavier12_cpp_gauntlet_v4.json`](xavier12_cpp_gauntlet_v4.json) *(raw `EVIDENCE.jsonl`, `.pt`, and `.zip` kept outside Git per `AGENTS.md`)*

## Suite A — `numeric_readout` (Native Sensor Contract, `1.84 ms`)

- **Stage 0:** **`PASS=7, FAIL=0, NOT_APPLICABLE=3, ADAPTER_ERROR=0`** (`H01, D01–D04, L01, A02` PASS)
- **Stage 1 (before & after native C++20 training) & Cold Rescore:** **`PASS=4, FAIL=0, NOT_APPLICABLE=10, ADAPTER_ERROR=0`**
  - `I01` weight_immutable: **`1.0000` (PASS)**
  - `I02` serial_batch_parity: **`1.0000` (PASS)**
  - `E01` parameter_count: **`6,420` (PASS)**
  - `E02` cases_per_sec: **`41,753.65 cases/s` (PASS)**

## Suite B — `choice_scorer` (Full Text-Rendered Reasoning Battery, `99.26 ms`)

- **Stage 0:** **`PASS=7, FAIL=0, NOT_APPLICABLE=3, ADAPTER_ERROR=0`**
- **Stage 1 Live & Cold Rescore:** **`PASS=5, FAIL=8, NOT_APPLICABLE=1, ADAPTER_ERROR=0`**

| ID | Category | Status | Metric | Value | Note |
|---|---|---|---|---:|---|
| `I01` | integrity | **PASS** | `weight_immutable` | `1.0000` | Exact immutability verified |
| `I02` | integrity | **PASS** | `serial_batch_parity` | `1.0000` | Exact `bs=1` vs batch parity |
| `I03` | integrity | **PASS** | `non_truncation_rate` | `1.0000` | Strict parser hygiene |
| `A03` | architecture | **FAIL** | `causal_net_drop` | `0.0000` | `mute=0.000`, `sham=0.000` on text-rendered VOI tasks |
| `A04` | architecture | **N/A** | `stopping_coupling` | `-` | Fixed-depth skill MLP has no halting controller |
| `C01` | cognition | **FAIL** | `accuracy` | `0.1667` | Depth-6 collapsed (`0.25 < 0.50`) |
| `C02` | cognition | **FAIL** | `accuracy` | `0.1250` | `2/16` (< `0.70`) |
| `C03` | cognition | **FAIL** | `accuracy` | `0.5000` | `8/16` (< `0.70`) |
| `C04` | cognition | **FAIL** | `accuracy` | `0.2500` | Constant `ANSWER:B` policy |
| `C05` | cognition | **FAIL** | `parent_joint_accuracy` | `0.0000` | `rel_edit=0.125` |
| `C06` | cognition | **FAIL** | `clean_4shot_accuracy` | `0.5000` | No in-context gain (`0.50/0.50/0.50`) |
| `C07` | cognition | **FAIL** | `unseen_renderer_accuracy` | `0.1875` | Native `0.19`, unseen `0.19` |
| `E01` | efficiency | **PASS** | `parameter_count` | `6,420` | — |
| `E02` | efficiency | **PASS** | `cases_per_sec` | `2,314.55` | Native C++20 DLL inference |

## Honest Interpretation

- **Every engineering, integrity, determinism, parser, and efficiency gate passed with `0` `ADAPTER_ERROR` and exact cold-rescore parity** on both `numeric_readout` and `choice_scorer`.
- **`C01–C07` and `A03` failed as expected** because `ConceptSkillNet` is a **6,420-parameter, 16-channel continuous sensor MLP** trained on synthetic sensor rule `u + 0.65 v w > 0` — it has **no text tokenizer, no sequence attention, no working-memory stack, and no language pretraining** for text-rendered multi-hop/counterfactual/VOI reasoning benchmarks.
- To pass `C01–C07`, a native C++20 engine would need to port a full sequence/memory architecture (such as `Xavier 8`'s RoPE+DeltaKV+AdaptiveThoughtCore) and pretrain it on multi-domain reasoning corpora.
