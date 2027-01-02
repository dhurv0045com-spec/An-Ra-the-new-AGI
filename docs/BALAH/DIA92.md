# DIA-92 | Structure-Removal Ladder (Levels A→E) & Outcome-Grounded Question Semantics

**2 January 2027 · Mixed real discovery (`PROMOTE` Level B + Demo Semantics · `REJECT` Naive Raw-Byte Slot Attention) · Evidence:** [`Experiment Result/Gauntlet/DIA92/summary.json`](../../Experiment%20Result/Gauntlet/DIA92/summary.json)

## 1. Scientific Question
Which programmer-supplied piece of the `NOVA_RELATION_S20` (`386`-param) reader actually carries the generalization gain — exact string equality (`s == k`), record boundaries, iterative hops, or wording cues? And can an outcome-grounded demonstration inferer solve completely unseen wording across 3 operations (`FIRST`, `LATEST`, `SECOND_LATEST`)?

## 2. Cold Paired Results (Both Sides of Single Edit Correct, 2 Seeds, Disjoint Entity Names)

| Level / Model | Params | Mean | Renamed | Far | 3-Hop | Fork | Unseen Prose | Zero-Shot JSON (`Level E`) | Unseen Wording |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`LevelA_ParserReader`** (parser + `s == k`) | `8,226` | **`97.8%`** | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `84.4%` |
| **`LevelB_LearnedBinding`** (boundaries only, **ZERO `s == k`**) | `21,735` | **`60.7%`** | **`98.4%`** | **`85.9%`** | `23.4%` | `51.6%` | **`62.5%`** | **`60.9%`** | `42.2%` |
| **`LevelC_RawSlotReader`** (ZERO parser, ZERO boundaries) | `123,996` | **`3.1%`** | `4.7%` | `0.0%` | `6.2%` | `1.6%` | `7.8%` | `0.0%` | `1.6%` |
| `Ctrl_FlatByte` (no slots, no walk) | `73,156` | `24.1%` | `32.8%` | `34.4%` | `23.4%` | `12.5%` | `23.4%` | `12.5%` | `29.7%` |
| `Ctrl_NoSlotComp` (non-competitive) | `123,996` | `15.8%` | `39.1%` | `14.1%` | `12.5%` | `10.9%` | `14.1%` | `3.1%` | `17.2%` |
| `Ctrl_SingleHop` (`H=1`) | `123,996` | `2.5%` | `9.4%` | `4.7%` | `0.0%` | `0.0%` | `1.6%` | `0.0%` | `1.6%` |

## 3. Research 05 — Disjoint Question Wording (3 Operations, 36 Paired Graphs)
| Method | Both-Correct Pair Acc |
|---|---:|
| `LiteralLookup` (exact train strings only) | `33.3%` |
| `CharTrigram` (lexical similarity) | `27.8%` |
| **`DemoConditionedOpInferer`** (2 outcome-only demos, zero op labels) | **`100.0%`** |

## 4. Honest Scientific Decisions
- **`PROMOTE` (`LevelB_LearnedBinding`):** Replacing exact `s == k` string equality with learned character-span cosine matching preserves **`98.4%` renamed-entity generalization**, **`85.9%` distant recall**, and **`60.9%` zero-shot JSON transfer** (far above `Ctrl_FlatByte`'s `12.5%`). Weakness: multi-hop sharpness drops at 3-hop (`23.4%`) because soft sigmoid matching blurs across hops.
- **`PROMOTE` (`DemoConditionedOpInferer`):** Grounding operation meaning in **2 observed input-output consequences** completely eliminates wording fragility (`27.8–33.3%` → **`100.0%`**). Limitation: still operates on parsed edges; pairing it with learned boundaries is the next step.
- **`REJECT` (Naive `LevelC_RawSlotReader`):** Competitive Slot Attention trained purely from 4-way final-answer cross-entropy over raw 240-byte prompts collapsed to **`3.1%`** (worse than `Ctrl_FlatByte`'s `24.1%`). **Key finding:** *Record boundary discovery* — not string equality — is the single hardest missing inductive bias. Naive end-to-end slot competition needs an auxiliary **self-supervised boundary / predictive-segmentation signal** (e.g., byte-level next-token surprise peaks) before relational reasoning can succeed from raw bytes.
