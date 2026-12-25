# BALAH · Roadmap to `DIA-03` & Open-World Developmental Learning

The verified `BALAH` results (**`Briareus V5`** + **`Optimus-1`** / `DIA-01/DIA-02`) prove **core developmental mechanisms** at `1–2M` / `<31 MB–116 MB` VRAM. They do **not** yet prove open-vocabulary language, real-world software engineering, or open-ended program synthesis. This document defines the exact falsifiable steps to bridge that gap.

---

## 1. Honest Remaining Walls

| Wall | Current State on `BALAH` | What Is Needed Next |
|---|---|---|
| **Discrete `O(M²)` table ontology** | `M = 13..23`, `S = 4..8` finite registers | Low-rank / bilinear **continuous latent slot operators** scaling cleanly to `M = 64..256+` and open vocabularies |
| **Closed-world active library** | `ActiveBayesLearner` queries over 64 EM-discovered rules | **Compositional hypothesis synthesis** inventing new candidate operators by chaining consolidated primitives |
| **Flat MLP growth ceiling (`F3`)** | `16×` widening moved 2-step `GF(23)` accuracy only `+0.26pp` (`58.9% → 59.2%`) | **Expandable compositional operator core** (adding new operator slots/depth instead of flat FFN width) |
| **Long-horizon cursor drift** | V11 `T2 L16 = 39–44%`, `L32 = 11–23%`; `T5 L12 = 34–37%` | Hard/indexed memory addressing + step-level verification/self-correction |
| **Synthetic vs real world** | Modular arithmetic + synthetic mini-Python | Open-weight `0.5B–1.5B` code/language backbone + verifiable execution traces (`sys.settrace`, compilers, unit tests) |

---

## 2. Three-Stage Falsifiable Roadmap

### Stage `DIA-03` — Continuous Latent Operators + Unified Raw-Byte Loop (Local RTX 4050)
1. **Replace `O(M²)` tables** in `CompositionalSkillCore` with low-rank factorized latent operators $U_k V_k^\top$ (`rank 4..8`) supporting `M = 64` and `M = 128` without quadratic blowup.
2. **Fuse Briareus V5's `RoPESpanParserV5` + Shared-Symbol Bridge** with `DIA`'s Sinkhorn `InterfaceBridge` so **one** model handles raw bytes/mini-Python **and** renamed-symbol zero-shot transfer (`T2 + T5 + renamed_acc >= 90%`).
3. **Fix `F3_growth` honestly:** replace the flat `ExpandableDIACore` benchmark with an expandable **compositional operator bank** (`H: 8 → 16 → 32`) tested on a genuinely skill-count-saturated hierarchy (`S1..S6`) where fixed small literally *cannot* store all skills while expanded unlocks `>95%` with `0.00e+00` preservation.
4. **Hardened `ActiveBayesLearner`:** test `EIG`/`LP` under **10–20% noisy teacher labels** and **unseen-rule-family OOD** queries.

### Stage `DIA-04` — Resumable Kaggle 2×T4 Multi-Seed Confirmation (`5–6h`)
Only after `DIA-03` passes local RTX 4050 gates:
- Build a Palantiri-verified, resumable **Kaggle 2×T4** campaign (`5` seeds, `2` task orders, independent `sealed_confirm` unseen skill families & unseen symbol alphabets).
- Scale `50+` hierarchical skills across `S1 → S2 → S3 → S4 → S5` with full `GAUNTLET-DIA` 10-metric (`A–J`) + `GAUNTLET V10` (`T1..T5`) cold rescore and lifetime FLOP/bit accounting.
- Keep `Briareus V5` `S20/S50` confirmation runnable independently on the same verified `v11` source.

### Stage `DIA-05` — Real-World Assistant Graft (`0.5B–1.5B` Open Code/Language Backbone)
To move beyond synthetic benchmarks into a model that **actually talks, writes real software, and learns continually from interaction**:
1. Start from a small open-weight pretrained code/language backbone (`0.5B–1.5B`, runs on T4 / RTX 4050 with LoRA).
2. Graft the three highest-leverage verified `BALAH` mechanisms:
   - **`CSB-GSNP v3` continual adapter** (learn new APIs/repos/user corrections without catastrophic forgetting).
   - **Utility-regret metacognitive controller** (decide when to answer, think longer, run a tool/test, ask a clarifying question, or abstain — eliminating hallucinated confidence).
   - **Verifiable execution-trace supervision** via Python `sys.settrace`, pytest, and compilers (replacing synthetic parse labels with real ground truth!).
3. Evaluate strictly on **held-out real coding tasks, post-correction retention, and calibrated abstention**, never synthetic toy scores alone.

---

## 3. Repository Map on Branch `BALAH`

- Vision & first principles: [VISION_AND_FIRST_PRINCIPLES.md](./VISION_AND_FIRST_PRINCIPLES.md)
- Model architectures & verified proofs: [ARCHITECTURE_AND_MODELS.md](./ARCHITECTURE_AND_MODELS.md)
- Cross-branch audit & mechanism registry: [MECHANISM_REGISTRY_AND_CROSS_BRANCH_AUDIT.md](./MECHANISM_REGISTRY_AND_CROSS_BRANCH_AUDIT.md)
- `DIA-01/DIA-02` report & raw proof: [BALAH_DIA_REPORT.md](../../Experiment%20Result/BALAH/BALAH_DIA_REPORT.md), [DIA01_STAGE05_AND_DIA02_PROOF.json](../../Experiment%20Result/BALAH/DIA01_STAGE05_AND_DIA02_PROOF.json)
- `Briareus V5` raw proof: [RTX4050_V11_PROOF.json](../../Experiment%20Result/V11/RTX4050_V11_PROOF.json)
- Code & tests: `experiments/dia/`, `experiments/v11/`, `tests/test_dia_01.py`, `tests/test_dia_02_unified.py`, `tests/test_v11_briareus_v5.py`
