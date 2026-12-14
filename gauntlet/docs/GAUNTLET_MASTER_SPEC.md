# GAUNTLET v3.0 Master Architecture Specification

**Engine Version:** `GAUNTLET_ENGINE_VERSION = "3.0.0"` (`GAUNTLET_VERSION = "2.0.0"` & `SCORER_VERSION = "gauntlet-scorer-v2.1"` preserved for Palantiri Level-8 & GAUNTLET 2.1 parity)  
**Native Tester Suite:** `73` registered testers across 7 categories (`I01`–`I09`, `D01`–`D12`, `A01`–`A18`, `L01`–`L11`, `C01`–`C16`, `G01`–`G03`, `E01`–`E04`) + 18-axis Cognitive & Efficiency Profile Engine (`gauntlet/v3/`).

---

## 1. Eight System Responsibilities (`gauntlet/v3/`)

| Layer | Responsibility | Authoritative Module(s) |
|---|---|---|
| **A. Custody & Ancestry** | Cryptographic artifact & canonical parameter hashing, D23 weight-duplicate detection, exact-resume vs inference-only separation | `gauntlet/v3/custody.py` (`inspect_checkpoint_archive`, `compute_canonical_parameter_sha256`, `compute_d23_effective_n`) |
| **B. Universal Qualification** | Source-pinned architecture hydration (`strict=True`), declared supported vs unsupported interfaces, cross-branch `ImportError -> BLOCKED` isolation | `gauntlet/v3/adapters.py` (`V91UtilityCheckpointAdapter`, `V9PriceReadoutCheckpointAdapter`, `X9ByteLMCheckpointAdapter`, `qualify_and_hydrate_checkpoint`) |
| **C. Permanent Benchmarks & Ladders** | Disjoint unseen-stake anchor (`v3_decision_fresh_v1`), 4-view format invariance, exact rational Bellman & engineered baselines, `v3_comp_reuse_ladder_v1`, `v3_fewshot_ladder_v1` | `gauntlet/v3/benchmarks.py`, `gauntlet/protocols/panels.py` |
| **D. 18-Axis Capability Profiles & Pareto Frontiers** | Strict 9-state missingness (`MEASURED`, `MEASURED_ZERO`, `UNSUPPORTED`, `NOT_APPLICABLE`, `NOT_EVALUATED`, `INSUFFICIENT_EVIDENCE`, `INVALID`, `INCOMPATIBLE`, `BLOCKED`) + exact Pareto frontiers | `gauntlet/v3/profiles.py` |
| **E. Causal Interventions & Failure Signatures** | Numeric-pathway muting + norm-matched sham controls, 10-stage earliest failure localization, 18 historical failure signatures, append-only claim/revocation ledger | `gauntlet/v3/causal.py`, `gauntlet/v3/failures.py` |
| **F. Statistical Science & Knowledge Extraction** | Crossed seed-parent bootstrap, paired exact McNemar comparisons, Holm-Bonferroni adjustment, multi-metric trade-off findings & exploratory tagging | `gauntlet/v3/statistics.py`, `gauntlet/v3/knowledge.py` |
| **G. Incremental Research Atlas & Regression Detection** | Cross-generation matrices (`V5`–`V9.1`, `X8`, `X9A`, `Hitchhiker`), regression classifier (`NEWLY_ACQUIRED` vs `NEWLY_MEASURED_NO_PRIOR_BASELINE`), transferable capability registry | `gauntlet/v3/atlas.py` |
| **H. Campaign Orchestration & Decision Support** | Staged T0–T2 frozen extraction (`full`/`inventory`/`qualify`/`screen`/`benchmark`/`deep_diagnostics`/`historical_compare`/`report`/`resume`), SHA-256 caching, 13 JSON deliverables | `gauntlet/v3/campaign.py`, `gauntlet/__main__.py` |

## 2. Why Earlier GAUNTLET Campaigns Left Gaps
- **X9A (54 models):** Narrow self-reported screening left numerical capability matrices unpopulated and missed A13 old-12 training stream memorization + class-1 halt dominance until independent audit.
- **V9 (110 fits / 105 distinct hashes):** Duplicate weights across files inflated naive counts and quick archive checks did not emit ranked cross-generation cognitive profiles.
- **V9.1 (92 models):** 25 frozen confirmation checks measured a subset of treatments on stakes `{65, 145, 210, 320}` without unified 18-axis capability profiles or X9A comparison.

GAUNTLET v3.0 turns those exact historical defects and failure modes into permanent native testers (`I09`, `D12`, `A18`, `L11`, `C15`, `C16`) and frozen archive extraction pipelines.
