# ELENDIL VX9.5 • Cross-Branch Evidence Ledger

**Baseline snapshot:** `Elendril` @ `a42fbf14c2e917b1594cd48d59be3699b6460832` (captured 2026-12-21)  
**Machine-readable source:** [`EVIDENCE_LEDGER.json`](EVIDENCE_LEDGER.json) · [`BASELINE_SNAPSHOT_a42fbf14.json`](BASELINE_SNAPSHOT_a42fbf14.json) · [`COVERAGE_AND_UNRESOLVED.md`](COVERAGE_AND_UNRESOLVED.md) · [`LINEAGE_MAP.md`](LINEAGE_MAP.md)

## Counts (Separated Strictly by Unit — Never Conflated)

| Category | Count / Status |
|---|---:|
| Accessible remote branches scanned | 18 |
| Unique mechanisms indexed in ledger | 22 |
| Unique core research questions | 11 |
| Original V9.5 registered fits (`research/v95/registry.json`) | 264 (69 discovery, 42 donors, 54 retention, 12 byte, 75 replication, 12 scale) |
| Elendril V9.4 closed fits / frozen evals | 170 / 42 |
| Elendril V9.3 closed fits | 87 |
| Elendril X9A closed fits | 54 |
| Hitchhiker Avendi Y10 closed fits | 152 |
| Hexcore GenC saved SHA-verified checkpoints (`NB3`+`NB4`) | 43 (4.65 GPU-hours across NB1–NB4) |
| Total project historical denominator | **UNKNOWN** (external archives & uncommitted logs outside Git) |

## Code-Verified Optimizer Identity Audit

Never infer optimizer identity from a router or experiment name (e.g., `X9-N07v5` is **not** a Muon V5 optimizer).

| Optimizer | Status in Python Source | Exact Location |
|---|---|---|
| `AdamW` | **CODE_VERIFIED (PyTorch)** | `Elendril` (`a42fbf14`): `experiments/x9/objectives.py:build_x9_optimizer` |
| `HexCoreMuonV2` | **CODE_VERIFIED (PyTorch)** | `Elendril` (`a42fbf14`): `experiments/x8/hexcore.py:HexCoreMuonV2` |
| `HexCoreMuonV3` | **CODE_VERIFIED (PyTorch)** | `Elendril` (`a42fbf14`): `experiments/x9/donors.py:HexCoreMuonV3` (Weyl refresh=24, hybrid fallback) |
| `HexCoreMuonV4` | **PURE-PYTHON REF ONLY** | `anra-hexcore` (`a509ab60`) & `main` (`dcbcfd65`): `research/gen_c_v10_nextgen/hexcore_muon_v4.py` — **not** a `torch.optim.Optimizer` subclass |
| `HexCoreMuonV5` | **NOT FOUND IN CODE** | Absent across all 18 scanned branches |

## Failure-to-Design Matrix (Verified Observations vs Competing Explanations)

| Evidence | Strongest Rival Explanations | VX9.5 Discriminator |
|---|---|---|
| X4–X6 coverage gains, renderer shortcuts, different Ref losses | Architecture benefit vs coverage vs repetition | `R0` common-CE comparison (`Base`, `P-Ref+`, `R-Ref`, `H-Ref+`) |
| X6 graft missed byte probs; `PairMargin` had 0 aux grad | Wiring bug vs weak objective | Mandatory active-path & nonzero-grad tests in `tests/test_vx95_briareus_models.py` |
| X7/X7B plain CE matched expensive objectives | Specialized stream confounded algorithm | Common stream, equal updates & equal time, plain CE control |
| X8 H3/H5/H6 & X9A `Triplet` (`disable_state_transport` +12.5%) | Routing vs layer-0 residual bypass vs scoring artifact | `R0`/`R3` with sham routing, shuffled labels, strict `gauntlet.v95` scoring |
| X9A `HexCoreMuonV3` 6× length transfer vs V9.4 BILLION 54.4% slower | Regularization vs smaller effective step (26.6× early delta ratio) | Equal-updates **and** equal-time optimizer receipts; keep AdamW as speed baseline |
| `v94/scaling.py` → `v91/model.py:Utility` drops `X9-Metacog` outside `base.core` | Core drove gains vs dropped wrapper blamed unfairly | `experiments/vx95/execution_audit.py`: `extracted_core` vs `complete_wrapper` vs `selected_subset` |
| X8 DSR collapsed behaviorally; X9 CSB-GSNP forgot; Hexcore NB2 hit 100% on low-rank orthogonal | Storage loss vs routing drift vs readout interference | `R4` crosses `{none, DSR-N09, CSB-GSNP}` × `{no_replay, prim_replay}` + target ablations (`op_bank`/`router`/`shared_proj`) |
| A13 83.3% (12/12 train overlap) → Confirm-96 19.8%/13.5% | Format defect vs bad decision policy vs overlap | Keep A13 out of R5; keep `reg_a13_overlap_01` fixture; fresh threshold-flip pairs |
| V9.4 shared prim-replay 288/288 cross vs terminal 34/288; regret +5.34¢ S20 / +30.92¢ S50 | Reusable transition vs supplied interface vs interference | `R1` matched info & exposure; strict 2¢ per-seed regret guard separate from 2pp accuracy guard |
| V9.4 BILLION 369/384 @12 vs 0/384 @8 & 1/384 @16 | Position vs delimiter vs step count vs compounding | Frozen weights only (`NO fresh legacy BILLION rerun`); independent layout/length ladder |
| Hitchhiker Y10 final-vector 62.76% vs dense 62.04% vs answer-only 28.08%; depth 32 23.66% | State structure vs privileged supervision | `R1` final-state supervision vs terminal head; test length 4–32 |

## Mechanism Disposition Summary

See [`EVIDENCE_LEDGER.json`](EVIDENCE_LEDGER.json) for all 22 records with exact commits, paths, parents, losses, sizes, seeds, evidence for/against, defects, and dispositions.
