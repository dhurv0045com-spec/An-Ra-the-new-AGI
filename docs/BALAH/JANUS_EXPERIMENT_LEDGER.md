# BALAH / JANUS NOVA — Unambiguous Experiment Ledger (`DIA-91` through `DIA-105`)

> **Lineage disambiguation:** All entries below belong to the **`Janus Nova 3` research track** (`janus_nova_three/`, commits `427f516d` onward). Earlier `JANUS NOVA ONE` (`35,046` tabular/GF(2)/VI params, `docs/BALAH/JANUS_NOVA_ONE_REPORT.md`) also used IDs `DIA-91..DIA-98` on a separate track; always cite **Lineage + Experiment ID + Commit**.

| Lineage | Exp ID | Commit | Question / Model | Evidence Level | Verdict | Key Receipt / Note |
| --- | --- | --- | --- | :---: | :---: | --- |
| `Nova3` | `DIA-91` | `427f516d` | `ALG07` `O(1/D)` MSE fix, `A03` repair, `T-1` bug audit | L2–L3 | `PROMOTE` | Frozen `nova2_s100_s7` `19,286x -> 3.01x` (`320.07x` gain = `D/2`) |
| `Nova3` | `DIA-92` | `427f516d` | Relational ladder (`A..E`) + `DemoConditionedOpInferer` | L3–L5 | `MIXED` | `LevelB=60.7%`, `LevelC=3.1%` (`REJECT`). *Note: demo op selection was privileged* |
| `Nova3` | `DIA-93` | `427f516d` | `DeltaObjectMemory`, causal shift, `LatentMPCPlanner` | L2–L3 | `INVALID*` | *Audit 1.9–1.11:* deletion shortcut `512/512`, revealed rule `401/401`, reward loop |
| `Nova3` | `DIA-94` | `427f516d` | `PointwiseAdaptiveWorkspace` & `World A->D` transfer | L2–L3 | `REVISED` | *Audit 1.16–1.17:* `T-1` fix real; soft-depth `1.002 vs 1.004`, transfer had task IDs |
| `Nova3` | `DIA-95` | `427f516d` | `JanusNovaThree v0` pilot (`1.2M`) | L1–L2 | `INVALID` | *Retired:* invalid pillar names (`50%` silent `fair_null_abstain` fallback) |
| `Nova3` | `DIA-96` | `8d172da7` | `LevelB2_SharpBinding` + `LevelC2_SurpriseSeg` | L4–L5 | `PROMISING` | `B2` `72.1%` (`100%` ren, `71.9%` JSON); `C2` `14.3%` (`4.6x` vs `C`) |
| `Nova3` | `DIA-97` | `8d172da7` | `ChunkedDeltaMemory` (`7.16x` microbench) + `FactorizedWM` | L2–L3 | `MIXED` | *Chunked parity PASS*; `WM` return gain **invalidated** by Audit 1.9 reward loop |
| `Nova3` | `DIA-98` | `8d172da7` | `JanusNovaThree v1` pilot (`931K`) | L1–L2 | `INVALID` | *Retired:* same `50%` silent `fair_null_abstain` fallback as `DIA-95` |
| `Nova3` | `DIA-99` | `4817c1b4` | `JanusNovaThree v2` (`866K`, `ALG07=11.27`), real 4 pillars | L2–L3 | `HOLD` | Fixed fallback bug; `nova2` `70.31%` vs `v2` `67.19%`; stress `0–1%` (Audit 1.7–1.8) |
| `Nova3` | `DIA-100` | `4817c1b4` | `LevelC3_SurprisePeaks` + `LevelB2` seed-variance audit | L3–L4 | `REJECT` | `C3` `4.7%` (`REJECT`); `B2` bimodal (`93.3%` s7 vs `50.9%` s19) |
| `Nova3` | **`DIA-101`** | `aec48947` | Audit repairs: offline NB, `resume-v2`, prefix, pad-mask, `A03` | **L2** | **`PROMOTE`** | `prefix_diff=0.0`, `pad_diff=0.0`, `Stage0 10/10`, `HOOKS_VALID`, fail-closed PASS |
| `Nova3` | **`DIA-102`** | `aec48947` | Disjoint 4-split benchmark (`A..I`, balanced plan, 9 controls) | **L2** | **`PROMOTE`** | `0` byte/entity/perm overlap; all 9 shortcuts `<=13.9%` vs oracle `100.0%` |
| `Nova3` | **`DIA-103`** | `21fa6439` | Failure map: grad share, 6 objectives, cliff, probes, addr diag | **L4** | **`PROMOTE` (insight)** | `syntax=54.3%` vs `ans=2.69%`; `D/E` doubled CF (`5.8%->12.7%`); `swap=0.0%` |
| `Nova3` | **`DIA-104`** | `21fa6439` | `B2v2` 5-seed, auto demos, `EBER`, `ResidualProposer`, `Nova3 v3` | **L4–L6** | **`MIXED`** | `E_pairwise_cf` `PROMOTE` (`2.64x` `LOCKED_TEST`); `Proposer` `PROMOTE` (`5.45x`); `v3` `PROMISING` (`+2.2pp` vs `v2`, behind `nova2_pairwise_cf` `11.1%` vs `8.5%`) |
| `Nova3` | **`DIA-105`** | *current* | `JanusWorldV2` (zero loops), `CausalBeliefWM`, fair transfer, early-exit | **L3–L4** | **`MIXED`** | In-family `45.8%` vs `4.2%` rand; zero-shot combo `4.2%`; replay `37.3%` (no task ID); early-exit `75%` ops saved |
