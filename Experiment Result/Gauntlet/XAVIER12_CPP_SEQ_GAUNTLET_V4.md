# GAUNTLET v4.0 Evaluation — Pure C++20 `Xavier12SeqCpp`

- **Run date (UTC):** `2026-12-25T19:07:55Z` | **Source commit:** `47ffe0af1d7fde5740a94f31ef48ee79b0854ac9` | **SIMD:** `AVX2+FMA`
- **Architecture:** Zero-dependency pure C++20 byte-level sequence reasoning transformer ([`seq_model.hpp`](../../research/green/xavier12_cpp/seq_model.hpp)): `RMSNorm`, `RoPE` causal multi-head attention, associative `DeltaKVMemory` (exact analytic BPTT + `clean`/`mute`/`sham` causal ablations), `SwiGLU` FFN, and weight-tied `AdaptiveThoughtCore` (PonderNet halting, `K=3`, `halt_b=-0.8`).
- **Training:** Native pure C++20 multithreaded trainer (`12` threads, `AVX2+FMA`, suffix-focused LM + pairwise contrastive ranking, cosine LR, `AdamW`) on a leak-free procedural corpus (`4,800` examples across all 6 families, **`0` prompt collisions** vs GAUNTLET v4.0, `max_seq=320` = **0% truncation** across all 144 GAUNTLET cases).
- **Palantiri Level-8 shields:** `10/10` passed | **Total `ADAPTER_ERROR`:** **`0`** | **Cold-rescore parity:** **`EXACT (true)`**
- **Curated JSON:** [`xavier12_cpp_seq_gauntlet_v4.json`](xavier12_cpp_seq_gauntlet_v4.json) *(raw `EVIDENCE.jsonl`, `.exe`, `.dll`, `.x12s`, `.x12seq`, and `.zip` kept outside Git per `AGENTS.md`)*

## Analytic Verification (`--selftest-seq`)

Central finite-difference gradient verification against the hand-written C++20 BPTT across all 12 parameter spans (`params=6129`, `loss0=3.343977`):

| Check | Result |
|---|---|
| `fd[byte_emb]`, `stem.{wq,mk_q,mk_g,mk_o,w_gate}`, `thought.mk_v`, `step_emb`, `final_norm`, `lm_head_w` | **`cos = 1.000000`** (10/12 spans) |
| `fd[thought.wq]`, `fd[halt_w]` | **`cos = 0.999999`** (2/12 spans) |
| Overall `min_cos` | **`0.999999`** |
| `a03_delta` (memory ablation sensitivity) | **`0.085398`** |
| `a04_delta` (adaptive thought halting coupling) | **`0.115375`** |
| Binary `X12S` round-trip (`hash_eq`) | **`1` (exact)** — **`status=PASS`** |

Unit tests (`tests/test_xavier12_cpp.py`, including both seq tests): **`6/6 PASSED` in `1.908s`**.

## Native C++20 Training Summary (v1 vs v2)

| Run | Params | Architecture | Corpus | Steps / Time / Rate | Loss | Train `choice_acc` |
|---|---:|---|---:|---|---|---|
| v1 | `78,069` | `d=48, ff=96, K=3, max_seq=220` | `4,200` | `400` / `29.0s` (`13.8 step/s`) | `5.6133 → 0.2630` | `0.1562 → 0.2812` (peak `0.5000`) |
| **v2** | **`124,485`** | **`d=64, ff=128, K=3, max_seq=320`** | **`4,800`** | **`450` / `134.0s` (`3.4 step/s`)** | **`3.2928 → 0.5501` (final `0.7816`)** | **`0.1875 → 0.5625`** |

*v2 saved weight hash: `2974393830212284695` (`max_seq=320` eliminates all prompt truncation vs GAUNTLET v4.0, where the longest prompt is `294` bytes).*

## GAUNTLET v4.0 Comparison (`choice_scorer` — All 14/14 Testers)

- **Stage 0 (v2):** **`PASS=7, FAIL=0, NOT_APPLICABLE=3, ADAPTER_ERROR=0`**
- **Stage 1 Live & Cold Rescore (v2):** **`PASS=6, FAIL=8, NOT_APPLICABLE=0, ADAPTER_ERROR=0`** (`cold_eval_exact_parity=true`)

| ID | Category | Sensor MLP (`6.4K`, `47ffe0af`) | Seq v1 (`78K`, `29s`) | **Seq v2 (`124.5K`, `134s`)** | Status (v2) |
|---|---|---:|---:|---:|---|
| `I01` | integrity | `1.0000` (PASS) | `1.0000` (PASS) | **`1.0000`** | **PASS** |
| `I02` | integrity | `1.0000` (PASS) | `1.0000` (PASS) | **`1.0000`** | **PASS** |
| `I03` | integrity | `1.0000` (PASS) | `1.0000` (PASS) | **`1.0000`** | **PASS** |
| `A03` | architecture | `0.0000` (FAIL) | `-0.1250` (FAIL) | **`0.0000`** | FAIL |
| `A04` | architecture | `N/A` | `0.0141` (FAIL) | **`0.0549`** | **PASS** |
| `C01` | cognition | `0.1667` (FAIL) | `0.2500` (FAIL) | **`0.2917`** | FAIL |
| `C02` | cognition | `0.1250` (FAIL) | `0.1875` (FAIL) | **`0.1875`** | FAIL |
| `C03` | cognition | `0.5000` (FAIL) | `0.3750` (FAIL) | **`0.3750`** | FAIL |
| `C04` | cognition | `0.2500` (FAIL) | `0.5000` (FAIL) | **`0.2500`** | FAIL |
| `C05` | cognition | `0.0000` (FAIL) | `0.0000` (FAIL) | **`0.0000`** | FAIL |
| `C06` | cognition | `0.5000` (FAIL) | `0.0000` (FAIL) | **`0.0000`** | FAIL |
| `C07` | cognition | `0.1875` (FAIL) | `0.0625` (FAIL) | **`0.3125`** | FAIL |
| `E01` | efficiency | `6,420` (PASS) | `3,268`* (PASS) | **`3,268`*** | **PASS** |
| `E02` | efficiency | `2,314.55` (PASS) | `29.64` (PASS) | **`19.92`*** | **PASS** |

*\*Honest reporting note on `E01`: GAUNTLET v4.0's `E01` reports the Stage-0 PyTorch proxy module parameter count (`3,268`), whereas the actual native C++20 `Xavier12SeqCpp` model running inside `xavier12_cpp.dll` has **`124,485` parameters** (v2) / **`78,069` parameters** (v1).*
*\*\*`E02` cold-rescore throughput was `18.7560 cases/s` (live `19.9225 cases/s`) on CPU with `AVX2+FMA`, full 320-byte sequences and `K=3` thought-core iterations.*

## Honest Scientific Assessment

- **What is established:** Complete zero-dependency C++20 end-to-end sequence transformer training + inference + exact analytic BPTT (`min_cos = 0.999999`), zero prompt collisions / zero truncation (`max_seq=320`), full **14/14** GAUNTLET v4.0 coverage (`NOT_APPLICABLE=0`, `ADAPTER_ERROR=0`, exact cold-rescore parity), and live **`A04` adaptive thought-core halting coupling (`PASS`, `0.0549`)**.
- **What improved v1 → v2:** `A04` flipped from `FAIL (0.0141)` to **`PASS (0.0549)`**; `C01` rose `0.2500 → 0.2917` (vs `0.1667` sensor MLP); `C07` rose `0.0625 → 0.3125` (vs `0.1875` sensor MLP); `A03` moved from `-0.1250` to `0.0000`.
- **Remaining gap (`scientifically_complete = false`):** After only `450` steps / `134.0s` of CPU training on `124.5K` parameters, `C01–C07` are still early byte-level signals well below the `0.70` reasoning bar (and `C04` regressed `0.5000 → 0.2500` relative to v1). Reaching passing `C01–C07` and positive `A03` memory-ablation drop requires substantially larger/longer curriculum training (e.g. GPU or scaled multi-stage C++20/CUDA pretraining with stronger causal memory supervision).
