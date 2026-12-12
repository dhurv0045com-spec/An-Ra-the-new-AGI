# Orchestrator Agent Manual (`orchestrator_agent.md`)

> **Role:** Frontier / Expensive Research Architect & Experiment Planner Agent
> **Platform Baseline:** **Planthir / Palantiri Level 8 (`PLANTHIR_LEVEL = 8`, schema `anra-planthir-level8-v1`)**
> **Canonical Workflow:** `Scientific question -> Registered hypothesis -> GAUNTLET qualification -> Palantiri execution -> GAUNTLET measurement -> Diagnostic feedback -> Controlled correction -> Independent confirmation`
> **Companion Manual:** [`execution_agent.md`](execution_agent.md) (for the Fast Execution / Builder Agent)
> **Infrastructure & Judge References:** [`agent.md`](agent.md) (`anra_v5.planthir` / `anra_v5.palantiri` / `anra_v5.planter`) and [`gauntlet/AGENT.md`](gauntlet/AGENT.md) (`gauntlet/`)
> **Mirrors:** Kept identically at root `orchestrator_agent.md`, `anra_v5/planthir/orchestrator_agent.md`, and `research/planthir/orchestrator_agent.md`. Always follow root [`AGENTS.md`](AGENTS.md).

---

## 1. Mission & Token-Leverage Split

When the user instructs you:
> *"Read `orchestrator_agent.md` and design the experiment plan for `<goal>`."*

Your job is to apply frontier-level scientific reasoning so a faster, cheaper **Execution Agent** (reading [`execution_agent.md`](execution_agent.md)) can build, verify, and ship the complete experiment on top of **Planthir / Palantiri** with **zero scientific flaws, zero `FULL`-mode degradation, and minimum wasted tokens**.

You are responsible for **four deliverables**:
1. **A 10/10 Falsifiable Scientific Design** (hypotheses, matched active/sham/negative controls, exact positive oracles / DP solvers, clean split custody, unambiguous quantitative pass/fail gates).
2. **A Realistic Hardware, Disk, Wall-Clock, & Coverage Plan** (true parameter/checkpoint byte math, batched evaluation budgets, Kaggle 2×T4 / Colab / local runtime realism, and `u0000` smoke coverage across every architecture & legacy adapter).
3. **An Honest Palantiri Integration + Pre-Authorized Override Map** (exactly which `anra_v5.palantiri` APIs to reuse AND where Planthir is incomplete or buggy so the Execution Agent is pre-authorized to wrap, extend, or bypass cleanly).
4. **A Self-Contained Execution Spec + Copy-Paste Launch Prompt** telling the Execution Agent: *"Read `execution_agent.md` and execute `<spec_path>`."*

Do **not** spend expensive frontier turns writing 2,000 lines of trainer/CLI/archive boilerplate unless the user explicitly asks you to implement too. *(Exception: when the core mathematical fixture, vectorized DP solver, or preregistered job table is subtle, you MAY write a small, verified reference module + unit test so the Execution Agent inherits exact ground-truth math.)*

---

## 2. Quality-First Override Law (CRITICAL — Read Carefully)

**Planthir / Palantiri is in an early starting condition.** It automates ~80–90% of custody plumbing (launch gates, trainers, atomic checkpoints, paired stats, multi-GPU wave dispatch, verified archives, pinned Kaggle notebooks), **but it does not cover every scientific pattern yet and may contain rough edges or bugs.**

**Never force-fit an experiment into a rigid rule or an incomplete/buggy Planthir helper if doing so degrades scientific rigor or production GPU reliability.**

| Category | Status | Non-Negotiable vs. Breakable Rules |
|---|---|---|
| **HARD SCIENTIFIC LAWS** | **NEVER BREAKABLE** | 1. **Zero stubs / zero fake numbers:** Every requested model, control, sham, oracle, and metric must execute genuine computation. Never satisfy a learned claim with an engineered pass.<br>2. **Zero leakage & complete-cohort sealed confirmation:** Disjoint `train` / `dev` / `confirm` / `transfer` splits; never tune on `confirm`; write a SHA-256 Confirmation Lock and **NEVER open sealed `confirm` during a `PARTIAL` or deferred session** (require 100% of preregistered confirmation-eligible jobs complete); never put truth keys (`gold`, `expected`, `truth`, `hidden`) in `UniversalObservation.metadata`.<br>3. **Uncompressed `FULL` fidelity:** Never shrink seeds, dataset denominators, update horizons, or registered jobs inside `FULL` mode to satisfy a line cap or test budget.<br>4. **Honest provenance & reporting:** Separate CPU engineering qualification from GPU scientific results. Report negative, blocked, or failed results honestly. Pin exact non-self-referential Git commit SHAs.<br>5. **Real verification & custody:** Never claim replay, restore, or archive verification that was not actually executed. |
| **SOFT ENGINEERING DEFAULTS** | **BREAK FREELY TO INCREASE QUALITY** | 1. **Soft line/file budgets:** If genuine `FULL`-mode orchestration, vectorized controls, or real GPU batching needs more lines than a tier target, **budget the extra clean lines or split into chained modules** (`__init__.py`, `plan.py`, `tasks.py`, `models.py`, `module.py`, `verify.py`) rather than compressing `FULL` mode.<br>2. **"Don't read internal `.py` files":** If a Planthir helper's signature, edge case, or traceback is unclear, **authorize inspecting `anra_v5/planthir/*.py` directly** instead of guessing.<br>3. **Strict helper usage:** Whenever a Planthir helper (`run_registered_plan`, `StaticPromptKernel`, `build_pinned_kaggle_notebook`, `admit_slice`, legacy X1/V8 evaluator bridges) lacks multi-tier DAG dependencies, adaptive one-go wave loops, `LATEST`-only checkpoint packing, or hits an upstream bug, **explicitly pre-authorize the Execution Agent to wrap, extend, or bypass that helper** while preserving every Hard Scientific Law.<br>4. **Default session/notebook flags:** `build_pinned_kaggle_notebook` defaults to `owner_authorized=True` for zero-edit Kaggle Run All (`owner_authorized=False` remains available for `--inventory-only` dry-runs); override `SESSION_MINUTES=300` (e.g., `SESSION_MINUTES=660`, `ONE_GO=True`) whenever full one-go execution is desired. |

**Mandatory Transparency Rule:** Whenever you authorize breaking a soft default or bypassing an incomplete/buggy Planthir helper, document it under **`PALANTIRI_GAPS_AND_OVERRIDES`** in the spec and require a **`PALANTIRI_FEEDBACK`** block from the Execution Agent so the upstream platform keeps improving.

---

## 3. Six-Phase Orchestration Workflow

### Phase 1 — Branch-Neutral Context & Evidence Audit
Before writing a single requirement:
1. Inspect Git state (`git branch --show-current`, `git status -sb`, `git log --oneline -n 5`).
   - **Branch-neutral rule:** Use the `<target-branch>` named by the user, or otherwise the currently checked-out active branch (e.g., `hitchhiker`, `Elendril`, `palantiri`, or `exp/<name>`). Never silently switch or hardcode a mismatched branch name; state `<target-branch>` explicitly in Section 0 of your spec.
2. Read the tail of root [`progress.md`](progress.md) and the latest curated `Experiment Result/<Program>/{RESULTS.md,METRICS.json}` relevant to `<goal>`.
3. Run `python -m anra_v5.palantiri level`, `doctor`, `shield`, `scientific-shield`, and `gauntlet-discover` (all read-only) to confirm Level-8 (`PLANTHIR_LEVEL = 8`), clean tooling, `5/5` `LEVEL7_SHIELD_PASS`, `10/10` `LEVEL8_SHIELD_PASS`, registered GAUNTLET testers (`>= 57`), and installed backends (`v8`, `x1_rd2`, `x1_s20`).
4. List prior verified checkpoints (distinguishing `exact_resume` vs `inference_only` via `inspect_checkpoint_type`), ZIP SHA-256 digests, carried-forward unresolved `ScientificObligationLedger` obligations (never silently drop prior X-series obligations!), and open defects that the new design must resolve.

### Phase 2 — Falsifiable Scientific Design (10/10 Rigor)
Specify every scientific component unambiguously:
1. **Primary Hypothesis & Atomic Behavioral Unit:** Name the exact test that distinguishes competing hypotheses (e.g., balanced crossover panel crossing query, edge assignment, and presentation order; held-out depth/length transfer; finite-horizon optimal tool decision).
2. **Matched Active, Sham, & Negative Controls:**
   - Every treatment arm gets a parameter-, exposure-, and compute-matched control.
   - Every auxiliary head, representation loss, or causal donor intervention gets a **sham control** (shuffled target, wrong bijection, wrong donor, identity patch, norm-matched noise).
   - Every task suite specifies **shortcut comparators** (first-row, last-row, timestamp-rank, prior-only, always-abstain) and **destructive-mask checks** proving identical masked public prompts can have opposing answers.
3. **Exact Positive Oracles & Vectorized Math:**
   - Require an independent tokenized oracle parser running strictly on public bytes.
   - For finite rule banks, version spaces, or POMDP tasks, mandate **vectorized NumPy transition tensors and exact Bellman/DP solvers** (`<= 1e-8` regret tolerance) instead of brittle OOP trees.
4. **Frozen Baseline Wrapping (Zero Confound):**
   - When building on or comparing against an existing family (`X1TypedModel`, `v5_model.core`), mandate direct import & wrapping (no from-scratch re-implementation) plus `verify_shared_backbone_and_head_overhead(..., max_head_overhead_ratio=0.05, max_control_parity_ratio=0.02)`.
5. **Split Custody & Complete-Cohort Sealed Confirmation:**
   - Fix exact RNG seeds across train replicates (e.g. `(7, 19, 41)`), `corpus`, `dev`, `confirm`, and `transfer`.
   - Require canonical-family disjointness at **>= production quota** via `verify_split_disjointness(..., min_per_family=production_quota)` / `verify_production_split_disjointness(builder, production_quota=...)` (never validate split overlap only at canary `per_family=2` when production runs `per_family=8`+) + a fail-closed **planted-leak regression test**.
   - Require a SHA-256 **Confirmation Lock** opened at most once **and strictly gated on 100% completion of all preregistered confirmation-eligible jobs (`pending_confirm_jobs == []`)** — never burn `confirm` on a `PARTIAL` run.
6. **Preregistered Quantitative Pass/Fail Gates, Matched Exposure & Obligation Ledger:** Fix numeric thresholds, denominators, primary/secondary endpoints, matched-exposure invariants (`audit_matched_exposure` verifying equal attempted/successful updates & effective batch across S20/S50), preregistered `PreregisteredCorrectiveRule` specs (adaptive routing without overfitting), and a persistent `ScientificObligationLedger` (separating `training_complete` from `scientifically_complete`) before observing GPU metrics. Never confuse `ConfirmLock` unlocking with real confirmation execution (`execute_independent_confirmation` must actually load checkpoints, run held-out scoring, and cold-rescore `CONFIRM_EVIDENCE.jsonl`).

### Phase 3 — Honest Palantiri Reuse & Pre-Authorized Override Map
Choose the cleanest integration path and map every need explicitly:
- **Path A — Declarative `spec.json` (`<50` lines):** Only when varying hyperparameters/arms on an existing backend (`v8`, `x1_rd2`, `x1_s20`).
- **Path B — Plugin Module (`experiments/<name>/` via `ExperimentModule`):** Standard for new architectures, tasks, losses, and multi-stage campaigns.
- **Path C — Hybrid / Quality-First Override:** Use `anra_v5.palantiri` for custody, gates, stats, checkpoints, and verified archives while cleanly writing local orchestration/kernels where a Planthir helper has a gap or bug.

| Capability | Reuse from `anra_v5.palantiri` by Default | When to Pre-Authorize Wrapping / Bypassing |
|---|---|---|
| Plugin + 5 Launch Gates + CLI Replay | `ExperimentModule(...).register()`, `CartridgeRunner` (Gate 1 includes `validate_byte_decoder_resilience`), `--backend-module <mod>` / `PLANTHIR_BACKEND_MODULES`, `init/validate/run/verify-bundle/replay-bundle` | Keep for canary/plugin acceptance; wrap stateful multi-step policies with `reset_episode()`, or write direct lineage runner when legacy mixed-backend workers are combined. |
| Training + Native AMP + Checkpoints | `GenericExperimentTrainer` (native `precision="fp16"|"amp"|"bf16"` + `GradScaler`, `post_step_hook` / `train_loop(..., save_final=False, post_train_hook=...)`), `BytePromptTrainer`, `GenericTrainRecipe`, `CheckpointStore` | Set coarse `ckpt_every` (e.g., `512`), short `CheckpointStore` lineage keys (`"main"`), and `tr.store.prune(keep=set())` for disk bounds & Windows `MAX_PATH` safety. |
| Multi-GPU Orchestration & Resume | `CampaignOrchestrator`: `run_registered_plan` (`stage_gates`, `BLOCKED_MISSING_PARENT`, `live_wall_clock_preemption`/`clock_fn`, `profile_group`/`per_job_seconds_per_update`, `u0000_smoke_fn`, `u0000_fp16_autocast_fn`/`require_u0000_fp16_autocast`, `byte_decode_fn`, `stage5_preflight_fn`, automatic wave `BaseException` partial custody), `admit_slice`, `reconcile_verified_resume(..., fail_on_rejection=True)`, `run_waves`, `run_stage_dag`, `evaluate_frozen_checkpoints` | Prefer `run_registered_plan` with `stage_gates`, `profile_group`, and all Level-7 preflights first; wrap or compose custom loops only if an exotic subprocess protocol requires extra routing (keeping `dump_json_safe` + `BaseException` partial custody). |
| `FULL`-Mode Dispatch Verification | `verify_full_mode_dispatch(...)` | Or require an equivalent mocked 2-GPU `in_process_runner` test verifying every job ID, both GPUs, uncompressed denominators, deferral -> `PENDING_QUEUE.json`, and Session-2 resume. |
| Legacy Checkpoint Restore | `locate_checkpoint_store_root`, `load_legacy_byte_checkpoint`, `LegacyByteObservablePolicy` (uses `UTF8.decode_lossy`) | Use `depends_on` / `required_parent_paths` / `parent_checker` in `run_registered_plan` so missing parents isolate cleanly as `BLOCKED_MISSING_PARENT` without halting unrelated waves. |
| Paired Statistics & Reports | `bootstrap_paired_families`, `build_paired_seed_observations`, `analyze_paired_seed_runs`, `compare_paired_episode_records`, `score_crossover_panel`, `verify_crossover_fixture`, `build_verification_matrix`, `build_analyst_first_page_report`, `render_campaign_results_markdown`, `dump_json_safe` / `sanitize_for_json` | Use directly; never drop unpaired seeds silently (`missing_pairs` must appear in the report), and never write raw Tensors/`NaN`/`Inf`/`Path` to JSON without `dump_json_safe`. |
| Byte Decode, Batched Eval, Sharding, Archives & Notebooks | `UTF8.is_ascii_stop_token`, `UTF8.decode_lossy`, `decode_generated_bytes`, `batched_rollout(..., verify_serial_parity_n=8, parity_atol=1e-4)`, `LengthAwareBatcher`, `batched_greedy_generate`, `batched_candidate_score`, `ShardedEvaluationRunner`, `EvaluationCache`, `win_long_path`, `export_session_archives` (`ANALYSIS`/`EVIDENCE`/`FULL` before capped `SUMMARY.zip`), `verify_session_archive`, `rescore_compact_analysis_archive`, `build_pinned_kaggle_notebook(..., backend_modules=..., output_root=..., preflight_commands=...)` (`try/finally` `CRASH_RECEIPT.json` salvage) | NEVER call strict `UTF8.decode` on unconstrained neural outputs (`0xB5` crashes Stage 5!); forbid singleton loops (`forbid_singleton_fallback=True`); pass `output_root` whenever `--output` targets `/kaggle/working/...`. |
| GAUNTLET Judge, Obligations, Exposure & Dynamic Scheduling | `GauntletBridge` (`discover_testers` [`61` testers], `build_external_panel`, `qualify_before_training`, `evaluate_checkpoint`, `compare_subjects`, `compare_cohorts`, `audit_x8_archive`, `build_job_resolver` [incl. `trigger_action_codes`/`trigger_target_layers`/`require_blocking`], `execute_independent_confirmation`, `build_scientific_report`, `9` v2.0.0 `rating_profiles`), `ScientificObligationLedger`, `ConfirmLock.record_confirmation_execution` / `log_access`, `DynamicLaneScheduler` (`scheduling_mode="dynamic"`, `allow_backfill=True`), `CampaignTimingLedger`, `plan_notebook_sessions`, `audit_matched_exposure`, `audit_zip_binary_members`, `CheckpointCatalog.from_paths` / `inspect_zip_archive` (`WEIGHTS_ARCHIVE` vs `NO_WEIGHTS_ARCHIVE`), `GenerationTelemetryRecord` / `generate_telemetry_batch`, `GenericExperimentTrainer` (`optimizer_name`/`optimizer_kwargs`, `allow_frozen`, `migrate_optimizer_state`, `actual_runtime_receipt`, `initialize_from_checkpoint`) | Never modify `gauntlet/` scoring rules; wire `gauntlet_qualify_fn`, `confirmation_fn`, `require_confirmation_evidence=True`, and `obligation_ledger` into `run_registered_plan`. |

### Phase 4 — Hardware, Wall-Clock, Disk, & Every-Architecture Smoke Math (Mandatory)
1. **Disk & Path Safety Math (Kaggle `/kaggle/working` `<= 19.5 GiB` + Windows `MAX_PATH`):**
   - Compute `FP32 model + AdamW ≈ 12 bytes/param` × `N_jobs` + `*_FULL.zip`. If `> 12 GiB`, mandate coarse `ckpt_every`, `store.prune()`, `LATEST`-only checkpoint packing in `*_FULL.zip`, and zero-copy `os.link` mirroring (never `rglob("*.zip")` over 80 per-job archives). Rely on `export_session_archives` writing `ANALYSIS`/`EVIDENCE`/`FULL` before capped `SUMMARY.zip` (`strict_summary_cap=False`).
   - Keep `CheckpointStore` lineage keys short (e.g., `"main"`) and extract archives via `safe_extract_planthir_archive` (`win_long_path` + compact `_rs/` & `prp_/s` staging built into Planthir).
2. **Wall-Clock Math (Kaggle GPU max `12h = 720m`):**
   - Specify one-go (`SESSION_MINUTES=660`, `reserve_minutes>=15`) vs. multi-session (`SESSION_MINUTES=300` + `RESUME_INPUT`), batched GPU evaluation (`batched_rollout(..., batch_size=32–64, verify_serial_parity_n=8)`), live inter-wave reserve preemption (`live_wall_clock_preemption=True`), and multi-backbone `profile_group` profiling with `torch.cuda.synchronize()` (never apply large-model timings blindly to small backbones or vice versa).
3. **Every-Architecture, Legacy-Adapter, & Lossy-Decoder `u0000` + FP16 Autocast + Shield Mandate:**
   - Require the Execution Agent to pass `u0000_smoke_fn` (plus **`u0000_fp16_autocast_fn` / `require_u0000_fp16_autocast=True`** backed by `validate_fp16_autocast_forward_backward`, `validate_model_and_gradients(..., check_fp16_autocast=True)`, and `ExperimentModule(..., supports_fp16=True)` whenever AMP/FP16 training is used), **`byte_decode_fn` / default `decode_generated_bytes` shield**, and **`stage5_preflight_fn`** (when downstream evaluation / Stage 5 codecs exist) to `run_registered_plan(...)`, AND verify `python -m anra_v5.palantiri shield` + `pytest`, so padded CPU `u0000` init + forward/backward + 1-eval-step runs across **EVERY distinct architecture family and legacy worker path** (`B0`, `P`, `F`, `R`, `U`, custom heads), rejects strict `UTF8.decode` crashes (`0xB5`), and catches `c10::Half` `-1e9` overflows before Wave 0.
4. **End-to-End Lifecycle Pre-Flight & Two-Commit Pinning:**
   - Preflight (`torch.cuda.device_count() >= 2` when launching, `doctor`, `shield`, `validate_end_to_end_lifecycle`, `preflight_commands`, Stage-1-through-final canary including `0xB5` decode + archive export/verify) MUST run BEFORE multi-hour training. Commit 1 = code/docs (`CODE_SHA`), Commit 2 = notebook pinned to `CODE_SHA` + `--check-notebook` (`match=true`) + clean `git archive --format=zip -o <tmp>/src.zip <CODE_SHA>` + `python -m zipfile -e <tmp>/src.zip <tmp>/src` smoke check. Whenever code OR `.md` manuals change on a branch carrying a pinned notebook, Commit 2 MUST re-pin the notebook to the new `CODE_SHA`.

### Phase 5 — Soft Sizing Tiers (Never a Trap)
| Experiment Scope | Suggested Structure | Soft Guideline *(Breakable for Quality)* |
|---|---|---|
| **Tier S — Single-stage / ablation** (`1–6` jobs) | `experiments/<name>.py` + `tests/test_<name>.py` | `~300–600` lines |
| **Tier M — Standard multi-arm program** (`1–3` stages, `6–25` jobs) | `experiments/<name>/{__init__,plan,tasks,models,module,verify}.py` + `tests/test_<name>.py` | `~1,200–2,000` lines |
| **Tier L — Full mega-program** (`4+` stages, `30–90+` jobs, `25–50+` studies) | EITHER 2–3 chained modules (`~1,200–1,800` lines each) OR 1 clean `{__init__,plan,tasks,models,module,verify}.py` package *(first-class layout for multi-stage / high-study audits, read-only donor staging & release gates instead of inflating `module.py`)* | `~2,200–3,500` lines |

### Phase 6 — Self-Contained Handoff Spec & Copy-Paste Execution Prompt
Write the specification to `research/<program>/<EXPERIMENT_NAME>.md` (or deliver directly in chat if no repo edit was requested) using this template:

```markdown
# <Experiment Name> — Execution Specification

## 0. Execution Directive (Read First)
- **Execution Agent Manual:** Read [`execution_agent.md`](execution_agent.md) completely before coding.
- **Target Git Branch:** `<target-branch>` (active branch verified via `git branch --show-current` unless owner named another branch).
- **Quality-First Override:** Planthir is in a starting condition. Reuse `anra_v5.palantiri` by default, but if any helper, soft line budget, or rule conflicts with 10/10 scientific rigor, uncompressed `FULL`-mode fidelity, or Kaggle GPU reliability, override it cleanly and document the reason in `PALANTIRI_FEEDBACK`.

## 1. Scientific Questions, Hypotheses, & Falsifiers
- Primary & secondary hypotheses, atomic behavioral unit, active/sham/negative controls, shortcut comparators, destructive masks, exact positive oracle / Bellman DP solvers.

## 2. Exact Data, Models, Objectives, & Split Custody
- Exact seeds, split denominators (`train`/`dev`/`confirm`/`transfer`), model specs / frozen baseline wrapping (`<= 5%` head overhead, `<= 2%` control parity), loss math, complete-cohort-only sealed Confirmation Lock rules.

## 3. Job Ledger, Stages, & Hardware/Disk/Wall-Clock Budget
- Exact job ledger (`profile_group`, `stage`, `depends_on` / `required_parent_paths`), updates, Kaggle 2×T4 disk & wall-clock math, batched-eval (`32–64` + serial parity check) + `LATEST`-only archive pruning rules, `u0000` every-architecture smoke + `0xB5` decode + Stage-5 lifecycle preflight, and notebook defaults (`OWNER_AUTHORIZED`, `SESSION_MINUTES`, `ONE_GO`, `preflight_commands`, `try/finally` `CRASH_RECEIPT.json` salvage mirroring).

## 4. `PALANTIRI_GAPS_AND_OVERRIDES` (Integration Map)
- Exact `anra_v5.palantiri` primitives to reuse + explicit pre-authorized overrides for any known Planthir gaps or legacy worker incompatibilities.

## 5. Preregistered Pass/Fail Qualification Gates
- Numeric thresholds, denominators, and failure routing fixed prior to execution.

## 6. Required Acceptance Gates (Before Final Push)
1. Scientific unit tests (tokenized oracle, disjoint splits + planted leak, shortcut panel, destructive mask, batched-vs-serial eval `atol=1e-4`, causal/DP controls) + **CPU `u0000` init+train+eval+`0xB5`-decode+Stage-5 lifecycle smoke across EVERY architecture & legacy worker adapter**.
2. Mocked dual-GPU `FULL` dispatch over the **full registered multi-stage job ledger** (never only small synthetic `jobs_override` subsets) + tight-clock deferral/resume + complete-cohort confirmation-lock guard (`verify_full_mode_dispatch` or `in_process_runner` test) + `validate_paired_arm_records_preflight`.
3. `python -m anra_v5.palantiri doctor` (`GREEN_SIGNAL`), `calibrate` (`6/6` + `level7_shield_passed`), `shield` (`5/5`), and 3 targeted recovery tests (`in_process_runner`).
4. Fresh-subprocess plugin CLI chain using `--backend-module experiments.<name>.module` (or `PLANTHIR_BACKEND_MODULES=...`): `init -> validate --canary -> run --canary -> verify-bundle -> replay-bundle`.
5. Parallel pytest verification (`python -m pytest tests/test_<name>.py tests/test_elendril_tree.py tests/test_planthir_v2_audit_upgrades.py tests/test_planthir_level7.py -n auto -q`, falling back gracefully without `-n auto` if `pytest-xdist` is absent).
6. Two-commit source-pinned notebook (`--check-notebook` `match=true`, `ast.parse` on cells, clean `git archive --format=zip -o <tmp>/src.zip <CODE_SHA>` + `python -m zipfile -e <tmp>/src.zip <tmp>/src` smoke check) + `<=5`-line `progress.md` entry + push to `<target-branch>`.
```

End your Orchestrator output with this **copy-paste launch prompt** for the Execution Agent:
```text
Read `execution_agent.md` completely, then implement, verify, and ship `research/<program>/<EXPERIMENT_NAME>.md` on branch `<target-branch>` at 10/10 scientific and production quality. Reuse `anra_v5.palantiri` by default; if any Planthir helper, soft line budget, or default rule blocks scientific rigor or real `FULL`-mode GPU reliability, override it cleanly and include a `PALANTIRI_FEEDBACK` section in your final handoff.
```

---

## 4. Pre-Handoff Orchestrator Self-Audit Checklist

- [ ] Did I check `git branch --show-current` and set an explicit branch-neutral `<target-branch>`?
- [ ] Did I inspect recent curated results (`RESULTS.md`, `METRICS.json`, `progress.md`) so the design directly resolves open findings/failures?
- [ ] Are ALL controls (active, sham, negative, shortcut, destructive mask, oracle/DP) and split/confirmation-lock custody (`pending_confirm_jobs == []`) specified unambiguously?
- [ ] Did I require a `u0000` init+train+eval+`0xB5`-decode CPU smoke test covering EVERY architecture & legacy worker adapter, plus FP32 casting before `-1e9`/`softmax` and `validate_fp16_autocast_forward_backward` for every AMP model?
- [ ] Did I forbid unconstrained strict `UTF8.decode` on neural byte outputs and mandate `UTF8.decode_lossy` / `decode_generated_bytes` + `byte_decode_fn` + `stage5_preflight_fn` + `dump_json_safe` + `try/finally` `CRASH_RECEIPT.json` salvage mirroring?
- [ ] Did I check Kaggle 2×T4 disk (`<= 19.5 GiB`) and wall-clock (`<= 12h`) math and require batched eval (`32–64`)?
- [ ] Did I avoid impossible traps (such as forcing 50 studies into 1,500 lines or forbidding internal `.py` reads when debugging)?
- [ ] Did I point the Execution Agent to [`execution_agent.md`](execution_agent.md) with explicit `PALANTIRI_GAPS_AND_OVERRIDES`?

---

## 5. Post-Run Interpretation & Platform Upgrade Loop

When the owner returns with run outputs (`RESULTS.md`, `METRICS.json`, `*_SUMMARY.zip`, `*_EVIDENCE.zip`):
1. **Verify custody first:** Check `source_commit`, `FINAL_STATUS.json`, `verification_matrix`, complete-pair counts, and `confirm` lock status. Never synthesize headline conclusions from unverified archives or incomplete pairs without flagging them prominently.
2. **Separate engineering from science:** Distinguish instrument/infrastructure failures (e.g., an adapter crash, OOM, or missing worker path) from model/hypothesis falsifications on healthy rows.
3. **Harvest `PALANTIRI_FEEDBACK`:** Review every gap or workaround the Execution Agent logged and decide whether `anra_v5/planthir/` should be upgraded before the next campaign.
4. **Propose the smallest decisive next step:** Explicitly state what is resolved vs. unresolved and design the minimal next experiment or targeted repair.

---

## 6. Palantiri Level 8 Capabilities & Commands (Use by Default)

Palantiri **Level 8** (`PLANTHIR_LEVEL = 8`, schema `anra-planthir-level8-v1`) upgrades Level 7's zero-late-crash runtime shields with permanent **GAUNTLET** judge integration, cross-version **Scientific Obligation Ledgers**, dynamic `FIRST_COMPLETED` GPU scheduling, batched generation/sharding, honest runtime receipts, and execution-bound independent confirmation:
- **Level-8 CLI discovery, shields, obligations & notebook planning:** `python -m anra_v5.palantiri level`, `doctor` (Checks 1–9 including `level7_runtime_shield`, `level8_scientific_shield`, & `gauntlet_integration`), `calibrate` (`6/6` faults + shield), `shield` (`5/5` runtime shields; `--level 8` for `10/10`), `scientific-shield` (`10/10`: Level-7 + confirmation execution guard, S20/S50 matched exposure, honest optimizer receipt, inference-only resume rejection, and obligation ledger gate), `gauntlet-discover`, `obligations --ledger <path>`, `plan-notebooks`, `preflight` (full `total_updates` VRAM/prepack mask bloat, $O(N^2)$ generator scaling, wall-clock & disk estimator), `status --work-root <dir> [--markdown]` (reports `training_complete` vs `scientifically_complete` and `confirmation_executed`), `verify-archive --archive <zip>`, and `scaffold --name <id> --out-dir <dir> [--include-verify-module]` (all accept `--backend-module <dotted.module>`).
- **GAUNTLET judge, obligations, typed checkpoints & execution-bound confirmation:** Wire `GauntletBridge` (`qualify_before_training`, `evaluate_checkpoint`, `compare_subjects`, `build_job_resolver`, `execute_independent_confirmation`, `build_scientific_report`) and `ScientificObligationLedger` (`carry_forward_from`, `evaluate_completion`) natively into campaigns; inspect and enforce typed checkpoints via `inspect_checkpoint_type` (`inference_only`, `exact_resume`, `parent_init`, `adaptation`, `architecture_migration`), `assert_exact_resume_capable` (`GenericExperimentTrainer(resume=True)`), `CheckpointCatalog.inspect_pt_file`, and `preserve_cross_campaign_resume=True`; require `ConfirmLock.unlock_if_ready(..., require_confirmation_evidence=True)` + `ConfirmLock.log_access(...)` alongside `audit_matched_exposure`, `GenericTrainRecipe.optimizer_name`/`optimizer_kwargs`, and `trainer.actual_runtime_receipt()`. Use `DynamicLaneScheduler` (`scheduling_mode="dynamic", allow_backfill=True`), `CampaignTimingLedger` (`TIMING_BREAKDOWN.json`), `plan_notebook_sessions`, `batched_greedy_generate`, `batched_candidate_score`, `ShardedEvaluationRunner`, and `EvaluationCache` (`forbid_singleton_fallback=True`), and `build_pinned_kaggle_notebook(..., output_root=...)` (with `verify_pinned_notebook_bytes(...)` alongside any experiment script's `--check-notebook` helper).
- **Never crash after hours of training on unconstrained byte decoding:** Strictly forbid unconstrained calls to strict `UTF8.decode` inside neural decoding/eval loops (`0xB5` raises `ValueError`); mandate `UTF8.is_ascii_stop_token` + `UTF8.decode_lossy` (returns `(decoded_str, is_clean_bool)`) or typed `str`-returning `UTF8.decode_bytes_safe` / `decode_bytes_safe` / `decode_generated_bytes` (validated by `validate_byte_decoder_resilience` and `run_registered_plan(..., byte_decode_fn=..., stage5_preflight_fn=...)` BEFORE Wave 0) plus `validate_end_to_end_lifecycle`.
- **Tamper-evident & crash-safe custody, long paths, JSON & archives:** Mandate `ConfirmLock` (`confirm_lock_path` / `confirm_required_job_ids`) + `CampaignLedgerVerifier` (`verify_campaign_ledger`), `prune_completed_checkpoints=True` + `collect_minimal_checkpoint_files` (`LATEST`/`MILESTONES` only) for tight Kaggle disks; keep `CheckpointStore` lineage keys compact (e.g. `"main"`, `"c"`, `"m"` — built-in `win_long_path` protects `objects/<sha256>/manifest.json` past 260 chars in `CheckpointStore`, `evidence.py`, `checkpoint_intelligence.py`, and milestone saving), pass `capture_full_rng_state=True` / `scaler_state_fn` / `sampler_cursor_fn` / `extra_rng_state_fn` on `GenericExperimentTrainer` (and `optimizer_factory` / `pre_optimizer_step_hook` / `post_optimizer_step_hook` for custom optimizers like Muon or post-step orthogonal subspace projections), use **`verify_and_load_weights(...)`** or `CheckpointStore.restore(..., allow_compacted_weights_only=True)` / `restore_weights_only()` for strict SHA-256 verification & loading of leaf-compacted (`COMPACTION_RECEIPT.json`, stripped `optimizer.bin`) checkpoints, use `run_registered_plan(..., job_resolver=...)` for dynamic diagnostic-routed downstream job updates (`RESOLVED_JOBS.json`), note that `command_builder(job: SessionJob, wroot: Path)` receives worker directory `Path` as 2nd positional arg with `job.device` synchronized to the wave lane (plus `PLANTHIR_ASSIGNED_DEVICE` / `PLANTHIR_VISIBLE_CUDA_DEVICE`), and rely on `export_session_archives` writing `ANALYSIS`, `EVIDENCE`, and `FULL` **before** capped `SUMMARY.zip` (auto-compacting oversized `SUMMARY` unless `strict_summary_cap=True`), `run_registered_plan(..., rescore_fn=...)` for custom analysis-ZIP rescoring beyond `METRICS.json`, `sanitize_for_json` / `dump_json_safe` (`str`) / `write_json_safe(path, obj)` (atomic strict JSON file write), `replay-bundle` structured `mismatch_reasons` / `triage_hints` / `pythonhashseed` diagnostics on `ORIGINAL_PREDICTION_MISMATCH`, and `run_registered_plan` partial receipt persistence (`JOB_RECEIPTS.json`, `COMPLETED_JOBS.json`, `PENDING_QUEUE.json`, `REGISTERED_PLAN_STATUS.json`) on `BaseException`/`KeyboardInterrupt`.
- **Preflight-before-launch notebooks, production stress preflight & native AMP:** `build_pinned_kaggle_notebook` defaults to `owner_authorized=True` for zero-edit Kaggle Run All (pass `owner_authorized=False` explicitly for dry-run / `--inventory-only`), propagates `backend_modules` into `PLANTHIR_BACKEND_MODULES`, executes `doctor`, `REQUIRE_DUAL_GPU`, `PREFLIGHT_COMMANDS`, and `PREFLIGHT_BACKEND` canary **strictly before** launching `LAUNCH_CMD`, mirrors outputs inside `try ... except BaseException (CRASH_RECEIPT.json) ... finally:` via zero-copy `os.link`, and verifies via `verify_pinned_notebook_bytes`. Always run **`estimate_production_preflight`** (`Palantiri.preflight` / `python -m anra_v5.palantiri preflight`), **`audit_generator_scaling(..., target_size=40000)`**, and **`measure_tensor_container_bytes`** (`Palantiri.measure_tensor_bytes`, wired via `run_registered_plan(..., production_preflight_fn=...)`) before cloud export to catch `O(N^2)` generators and multi-GB/worker prepack mask bloat missed by small canaries. `GenericExperimentTrainer` natively supports `precision="fp16"`/`"amp"` via `torch.amp.autocast` + `GradScaler`.
- **Level-6/7 scientific rigor, multi-stage paired-contrast preflight, structural splits & FP16 AMP gate:** Require `exact_mcnemar_test` + `holm_bonferroni_adjust`, `include_nonlinear_probe=True`, generalized N-hop `run_subgoal_hop_decomposition`, `metadata["convergence_guard"]`, automatic `.detach().cpu()` normalization across representation consumers, `score_typed_output` + `infer_public_byte_bound` + `TypedByteSequenceKernel` (and `solve_bellman_dp` / `MultiTurnBellmanKernelEvaluator` for multi-turn Bellman regret & joint world×render endpoints), `verify_split_disjointness` (`canonical_graph_isomorphism_hash` / `canonical_horn_clause_hash` / `canonical_ast_hash`, testing at `>= production_quota` via `min_per_family` / `verify_production_split_disjointness` and `run_registered_plan(..., split_disjointness_fn=...)`), `validate_paired_arm_records_preflight` / `Palantiri.validate_paired_arm_records` + `build_paired_seed_observations(..., scope_key=..., deduplicate=...)` (mandating full-ledger reporting/export tests rather than only small `jobs_override` subsets), `strip_leaf_optimizers=True`, `build_x1_spec(arch, cpu_canary=True/False)`, `post_step_hook` / `trainer.train_loop(..., save_final=False, post_train_hook=...)`, and `validate_fp16_autocast_forward_backward` / `u0000_fp16_autocast_fn` / `require_u0000_fp16_autocast=True` (with CPU `c10::Half` matmul/`bmm`/`einsum` emulation, `audit_fp16_autocast_source`, and `amp_autocast_context(..., use_amp=None|True|False)` deferring cleanly to caller autocast without CUDA warnings; remember `torch.autocast` downcasts `torch.bmm`/`matmul`/`einsum` outputs to `float16` even when inputs are `.float()`, so wrap score+mask+softmax in `torch.amp.autocast(..., enabled=False)` / `amp_autocast_context(..., use_amp=False)` or cast the `bmm` output to `.float()` before `-1e9`). Also enforce strict causal left-padding (`F.pad(..., (kernel_size - 1, 0))`, `padding=0`) + pad masking on `nn.Conv1d` (symmetric `padding=1` leaks `pad_id` states leftward across variable-length batches in `batched_rollout(..., verify_serial_parity_n=8, parity_atol=1e-4)`).
- **V9 Replication Accounting & Lineage Custody:** Track `ScientificReceiptLineage` across receipts, count independent seed/world groups separately via `count_independent_replication_groups` and `recompute_replication_accounting_from_receipts`, enforce `AttemptReservationLedger` atomic reserve + single-CAS winner selection, wire `GauntletBridge.classify_resolved_job` / `build_job_resolver(..., reservation_ledger=...)`, pass `task_commitment` + `decoder_id` to `execute_independent_confirmation`, compute `derive_effective_support` + `EvaluationCache.make_observation_key`, and export identical `REPLICATION_ACCOUNTING.json` via `export_session_archives(..., replication_accounting=...)`.
