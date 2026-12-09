# GAUNTLET Agent Manual (`gauntlet/AGENT.md`, `GAUNTLET_VERSION = 2.0.0`)

> Permanent self-contained operating procedure for any AI agent evaluating AN-RA subjects with GAUNTLET (`67` testers, `9` rating profiles, `smoke`/`canary` CI profile, `QualificationVerdict` gate).
> Companion constitution: [`GAUNTLET.md`](GAUNTLET.md). Platform manual: [`../agent.md`](../agent.md). Palantiri L8 notes: [`docs/PALANTIRI_FEEDBACK.md`](docs/PALANTIRI_FEEDBACK.md).

---

## 1. Mandatory 9-Step Evaluation Procedure

Whenever asked to evaluate, audit, compare, or diagnose any AN-RA component, branch, dataset, algorithm, architecture, checkpoint, or archive:

1. **Identify the research claim and changed subject:**
   Classify whether the subject is `data`, `algorithm`, `architecture`, `checkpoint`, `model`, `recipe`, `archive`, or a `branch` diff. Record any missing provenance honestly in `unknown_reasons` (never invent exposure or parent hashes).
2. **Select the appropriate suite & budget (`gauntlet plan`):**
   Use `gauntlet plan` before running anything. Let the planner select minimal sufficient tests (e.g. data-only changes run `I*` + `D*`, NOT `L*`/`C*` and NEVER training).
3. **Reuse existing artifacts — do NOT train unnecessarily:**
   Run `python -m gauntlet discover` to locate existing checkpoints, archives, and modules. Never construct or train S20/S50 models unless an explicit owner-authorized T4 campaign is requested.
4. **Validate the test instrument and adapter first:**
   Check integrity gates `I01`–`I05`. If `I01`–`I04` fail, stop attributing scores to the model (`INVALID_INSTRUMENT`) and report the instrument/adapter defect first.
5. **Execute selected tests within bounded resources (`gauntlet run`):**
   Enforce `--max-tier` (`T0`/`T1`/`T2`; opt-in `T3` only when testing learning/retention on an isolated clone) and `--budget-seconds`. Never ignore `NOT_RUN_BUDGET` or convert errors into `0.0`.
6. **Independently verify evidence records (`gauntlet verify`):**
   Always run `python -m gauntlet verify --run <run-dir> --strict` to confirm `RUN_MANIFEST.json`, `SCORES.json`, `EVIDENCE.jsonl` cold rescore parity, and `weights_mutated=false`.
7. **Compare only compatible runs (`gauntlet compare --require-compatible`):**
   Never compare `quick` (non-rankable) runs on a leaderboard or compare runs with mismatched `panel_digest`, `scorer_version`, or denominators without running a version bridge.
8. **Report scores, limitations, skipped tests, and diagnostic feedback:**
   State clearly: (a) what was measured, (b) which tests were skipped/blocked and why, (c) whether the subject is a fixture vs trained model, (d) confirmed defects vs `OBSERVED_LIMITATION_CAUSE_UNKNOWN`. Never confuse running Gauntlet with passing Gauntlet.
9. **Propose the minimum next discriminating step:**
   Follow `DIAGNOSTICS.json` priority ranking. Emit a `T4ExperimentProposal` only when the research claim strictly requires matched training evidence, and await owner authorization before heavy GPU training.

---

## 2. Worked CLI Recipes

### A. Discover local subjects and list registered tests
```bash
python -m gauntlet discover
python -m gauntlet list --category data
python -m gauntlet list --tier T2 --json
```

### B. Branch diff workflow (dry-run planning)
```bash
python -m gauntlet plan --subject branch --ref Elendril --base HEAD~1 --profile quick
```
*Verifies which files changed and ensures data-only edits do not trigger algorithm tests or training.*

### C. Data-only audit (`T1`, zero training)
```bash
python -m gauntlet run --subject data --profile standard --max-tier T1 --out /tmp/gauntlet_data
python -m gauntlet verify --run /tmp/gauntlet_data --strict
```
Or with a custom manifest JSON (`{"subject_kind": "data", "subject_id": "...", "splits": {...}}`):
```bash
python -m gauntlet run --subject data --manifest path/to/data_manifest.json --profile standard --max-tier T1 --out /tmp/gauntlet_data
```

### D. Learning algorithm / objective audit (`T1`, zero S20/S50 training)
```bash
python -m gauntlet run --subject algorithm --profile standard --max-tier T1 --out /tmp/gauntlet_algo
python -m gauntlet verify --run /tmp/gauntlet_algo --strict
```

### E. Architecture-only white-box audit (`T1`/`T2`)
```bash
python -m gauntlet run --subject architecture --arch P-Ref+ --scale tiny --profile standard --max-tier T2 --out /tmp/gauntlet_arch
```

### F. Checkpoint evaluation, diagnosis & verification (`T2`, weights immutable)
```bash
python -m gauntlet run --subject checkpoint --checkpoint path/to/model.pt --profile standard --max-tier T2 --out /tmp/run_a
python -m gauntlet diagnose --run /tmp/run_a
python -m gauntlet verify --run /tmp/run_a --strict
```

### G. Compatible multi-checkpoint comparison + CSV export
```bash
python -m gauntlet compare --runs /tmp/run_a /tmp/run_b --require-compatible --out /tmp/cmp --csv /tmp/cmp/table.csv
```

### H. Archive / existing run independent rescore (`I06`) & V8-X8 audit (`audit-x8`)
```bash
python -m gauntlet run --subject archive --archive /tmp/run_a --profile standard --max-tier T0 --out /tmp/rescore_check
python -m gauntlet verify --run /tmp/run_a --strict
python -m gauntlet audit-x8 --archive path/to/X8_ALL_69_RESULTS.zip --out "Experiment Result/Gauntlet/V2_0_X8_QUALIFICATION"
```
*Note: `verify` defaults to read-only (`--write-receipt` is opt-in), and `audit-x8` reports `BLOCKED_MISSING_ARTIFACT` rather than retraining when `.pt` weights are absent.*

---

## 3. Hard Non-Negotiable Rules for Agents
1. **Never fabricate causes:** If `DIAGNOSTICS.json` reports `OBSERVED_LIMITATION_CAUSE_UNKNOWN`, preserve that uncertainty and propose the next discriminating test (`A02`, `A03`, `A10`, `A13`, `L09`, or `T4`).
2. **Never claim training competence from T0/T1/fixture passes.**
3. **Respect X8 & L8 custody contracts:** Reject dict-stringification/substring scoring (`I04`), check actual training-stream overlap (`D10`), reject unpaired ablations/truncation (`I07`), check matched exposure (`I08`), and respect `SealedPanelCustody` (`--allow-repeated-access` only for intentional authorized re-runs).
4. **Never touch pinned running campaigns** (such as `experiments/x7b/` or active owner notebooks) unless explicitly instructed.
5. **Keep raw artifacts (`EVIDENCE.jsonl`, `.pt`, `.zip`, `.gauntlet_cache/`) outside Git;** commit only curated Markdown and summary JSON under `Experiment Result/Gauntlet/`.
