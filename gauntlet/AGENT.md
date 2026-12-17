# GAUNTLET Agent Manual (`gauntlet/AGENT.md`, `GAUNTLET_VERSION = 2.0.0`, `GAUNTLET_V4_VERSION = 4.0.0`)

## Start here: GAUNTLET v4.0 live-GPU evaluation (preferred for trained models)

GAUNTLET v4.0 lives in `gauntlet/v4/` and sits beside the v2 registry and v3 extraction engine. It gives a hot `nn.Module` (or a handoff bundle) one clean pass with a strict **4-state verdict** per tester: `PASS`, `FAIL` (with a machine-readable `root_cause.code`), `NOT_APPLICABLE` (explicit reason) and `ADAPTER_ERROR` (wiring, device, schema, NaN or OOM faults, never disguised as `0%` model ability). One crashing or out-of-memory tester never stops the others.

```bash
python -m gauntlet calibrate-v4                       # 28/28 testers proven against oracle, defective and broken-IO fixtures
python -m gauntlet eval-bundle path/to/bundle_or_zip --out out_dir --device auto --leaderboard GAUNTLET_LEADERBOARD.jsonl
python -m gauntlet selfcheck                          # v2 public-fixture controls (unchanged)
```

- **28 calibrated testers, 3 stages:** Stage 0 pre-train (`H01`, `D01`-`D04`, `L01`-`L03`, `A01`-`A02`), Stage 1 live checkpoint (`I01`-`I03`, `A03`-`A04`, `C01`-`C07`, `E01`-`E02`), Stage 2 campaign (`G01`-`G04`). Python entrypoints: `run_stage0_preflight`, `run_stage1_checkpoint`, `run_stage2_campaign` in `gauntlet.v4`.
- **Typed `IOContract`** (`byte_lm`, `choice_scorer`, `action_policy`, `numeric_readout`) is checked by the 3-probe `H01` handshake before any score. Task logic (`StructuredTaskCase`) is separate from prompt rendering, so `C07` separates native-format reasoning from unseen-renderer transfer.
- **Universal offline bundle:** `EVALUATION_HANDOFF_MANIFEST.json` (`schema = gauntlet-handoff-manifest-v1`) plus the checkpoint, with an optional `model_snapshot/` for cross-branch loading. `write_handoff_bundle` / `load_handoff_bundle` verify the checkpoint SHA-256. No per-experiment adapter is needed.
- **Output:** `GAUNTLET_GPU_SCORECARD.md` and `.json` (`gauntlet-gpu-scorecard-v4`) list every tester with its status, ranked failure root causes and `g_corr_hint` routing tokens, and optionally append to a persistent `GAUNTLET_LEADERBOARD.jsonl`.
- **Honesty rules:** CPU hosts report `GPU_RUNTIME_UNMEASURED_ON_CPU_HOST`. No GPU speed or memory claim is made without a CUDA measurement. `ADAPTER_ERROR` is an instrumentation fault and must be fixed before reading any capability number.
- **Palantiri integration, exact signatures and schemas:** [`docs/PALANTIRI_V4_GPU_HANDOFF_SPEC.md`](docs/PALANTIRI_V4_GPU_HANDOFF_SPEC.md). Platform manual: [`../agent.md`](../agent.md). TPU v5e-8 models are evaluated through the CPU mirror described in that spec.

The sections below describe the v2 registry workflow (`gauntlet plan` / `run` / `verify` / `compare`) and v3 knowledge extraction, which remain valid for archives, datasets, algorithms and branch diffs.

## Start here for scorer 2.1

From the repository root, run `python -m gauntlet selfcheck`. This takes no model, uses only public fixtures, and returns nonzero on a failed control. See the [measured controls](../Experiment%20Result/Gauntlet/V2_1_PUBLIC/REPORT.md).

For a transparent dry run, substitute a new output directory outside Git.

```bash
python -m gauntlet plan --subject model --policy oracle --panel transfer_v1 --tests I01,I02,I03,I04,I05,C12
python -m gauntlet run --subject model --policy oracle --panel transfer_v1 --tests I01,I02,I03,I04,I05,C12 --strict --out ../gauntlet-example
python -m gauntlet verify --run ../gauntlet-example --strict
```

1. Replace `--policy oracle` with the candidate's `--checkpoint` or `--manifest`. Check the adapter, declared exposure and weight digest. A fixture can solve the entire public panel and supplies no learned evidence.
2. Save the printed `bundle_sha256` separately with your job receipt. Supply it to `verify --digest HEX` after transport. A hash stored only beside the files cannot authenticate their origin.
3. Read `REVIEW.json` first. Check coverage and warnings, then inspect `family.*.changes`. Read `REPORT.md` for tests and `DIAGNOSTICS.json` for competing explanations. A zero denominator is unknown.
4. CLI test selection includes prerequisites. Python callers can pass `include_dependencies=True` to the planner or runner. Exact subsets remain available for registered Palantiri jobs. `QUALIFIED` covers the selected, eligible tests only. Use `run --strict` to fail if explicit requests went unmeasured. A successful verification can describe an incomplete run.
5. Run the historical anchor separately. Keep exposure, test selection, budgets and task digests matched. For paired training comparisons call `compare_cohorts` with one row per run ID containing integer `seed`, `attempted_updates`, `successful_updates` and `effective_batch_size`. Treat unverified training provenance as unresolved. For custom cases retain the source panel and pass `external_panel=panel` when verifying or comparing.

> Permanent self-contained operating procedure for any AI agent evaluating AN-RA subjects with GAUNTLET (`GAUNTLET_ENGINE_VERSION = 3.0.0`, `GAUNTLET_VERSION = 2.0.0`, `73` permanent native testers, `9` rating profiles, `18`-axis v3 cognitive profiles, `smoke`/`canary` CI profile, `QualificationVerdict` gate).
> Companion constitution: [`GAUNTLET.md`](GAUNTLET.md). Platform manual: [`../agent.md`](../agent.md). Specs: [`docs/GAUNTLET_MASTER_SPEC.md`](docs/GAUNTLET_MASTER_SPEC.md).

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

### I. Universal Knowledge Extraction, Checkpoint Inventory & Incremental Research Atlas (`gauntlet v3`)
```bash
python -m gauntlet inventory --archives path/to/ELENDRIL_V91_FULL.zip path/to/ELENDRIL_V9_FULL.zip --out /tmp/inventory.json
python -m gauntlet extract --archives path/to/V91_FULL.zip path/to/V9_FULL.zip path/to/X9A_FULL.zip --out "Experiment Result/Gauntlet/V3_0_KNOWLEDGE_EXTRACTION" --max-eval-models 16
python -m gauntlet atlas --atlas-path "Experiment Result/Gauntlet/V3_0_KNOWLEDGE_EXTRACTION/RESEARCH_ATLAS.json" --summary
```
*Supported `extract --mode` values: `full`, `inventory`, `qualify`, `screen`, `benchmark`, `deep_diagnostics`, `historical_compare`, `report`, `resume`. Never launches model training.*

---

## 3. Hard Non-Negotiable Rules for Agents
1. **Never fabricate causes:** If `DIAGNOSTICS.json` reports `OBSERVED_LIMITATION_CAUSE_UNKNOWN`, preserve that uncertainty and propose the next discriminating test (`A02`, `A03`, `A10`, `A13`, `L09`, or `T4`).
2. **Never claim training competence from T0/T1/fixture passes.**
3. **Respect X8 & L8 custody contracts:** Reject dict-stringification/substring scoring (`I04`), check actual training-stream overlap (`D10`), reject unpaired ablations/truncation (`I07`), check matched exposure (`I08`), and respect `SealedPanelCustody` (`--allow-repeated-access` only for intentional authorized re-runs).
4. **Never touch pinned running campaigns** (such as `experiments/x7b/` or active owner notebooks) unless explicitly instructed.
5. **Keep raw artifacts (`EVIDENCE.jsonl`, `.pt`, `.zip`, `.gauntlet_cache/`) outside Git;** commit only curated Markdown and summary JSON under `Experiment Result/Gauntlet/`.
