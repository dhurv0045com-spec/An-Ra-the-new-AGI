# Coverage Report, Deduplication Rules, and Unresolved Sources

## Coverage Denominator

- **Total historical experiment count:** `UNKNOWN` (owner estimate: ~400–500 past experiments). Exact global denominator cannot be verified from Git alone because several sister branches (`BRAMASTRA`, `Gandiva`, `Arkenstone`, `citadel`, `triquetra`, `cymek-*`) have code tips without committed `Experiment Result/` directories, and earlier Kaggle session outputs exist outside Git.
- **Verified committed fits counted inside this ledger (deduplicated):**
  - `Elendril` V9.4: **170 fits**, **42 frozen evaluations** (603,566 updates across 5 volumes; 210 jobs closed in core/retention/geometry/scale + 2 BILLION jobs).
  - `Elendril` V9.3: **87 fits** (owner run closed).
  - `Elendril` X9A: **54 fits** (owner run closed) + 2 frozen A13 audits (Dev-96, Confirm-96; NOT counted as new training fits).
  - `hitchhiker` Avendi Y10: **152 fits** (owner run closed, 121,856 updates).
  - `anra-hexcore` GenC NB1–NB4: **43 saved GPU checkpoints** (NB3=31, NB4=12; 4.65 GPU-hours across 4 notebooks).
  - `Elendril` V9.5 baseline registry: **264 planned fits** (CPU smoke only at `a42fbf14`; **0** GPU fits completed).

## Deduplication Rules Applied

1. Repeated exports (`*_FULL.zip` vs `*_FULL (1).zip`), resumed shards, and migrated receipts are counted **once** by `(campaign, recipe_id, seed, canonical_world_digest)`.
2. Frozen checkpoint probes (e.g., A13 Dev-96/Confirm-96, V9.4 BILLION off-length checks, V9.4 local-readout swaps) are counted under **frozen probes**, never inflated into training fit counts.
3. Failed runtime attempts (e.g., X9A `wrapper_CUDA_addmm` exit-3 crash with 0/54 completed) are logged as **infrastructure failures**, never as failed scientific hypotheses.
4. Branch mirrors (`gauntlet` synced into `Elendril`/`palantiri`/`anra-hexcore`; `palantiri` synced into `Elendril`/`hitchhiker`/`anra-hexcore`) are attributed **once** to their canonical origin branch.

## Unresolved / Missing / Unrun Sources

| Item | Status | Action |
|---|---|---|
| `BRAMASTRA`, `Gandiva`, `Arkenstone`, `citadel`, `triquetra`, `cymek-*` results | No `Experiment Result/` directory on scanned GitHub tips | Kept eligible to enter VX9.5 via open selection if archives are later supplied |
| `hitchhiker` Avendi Y11 | Code exists (`experiments/avendi_y11/`), no owner-run `Experiment Result/Avendi-V8-Y11/` yet | Do **not** attribute Y11 results; monitor branch |
| `X10`, `X9B`, `Damasta` | Not found on `Elendril`, `hitchhiker`, or `anra-hexcore` | Marked `UNRUN_OR_ABSENT`; zero results attributed |
| `HexCoreMuonV4` (PyTorch GPU) & `HexCoreMuonV5` | V4 is pure-Python reference only on `anra-hexcore`; V5 absent in code | Use code-verified `AdamW` & `HexCoreMuonV3`; never relabel |
| Local `C:\Users\ankit\Downloads\ELENDRIL_V9*.zip` large binaries | Metadata logged in `BASELINE_SNAPSHOT_a42fbf14.json`; not committed to Git | Preserved outside Git per custody rules |
