# Y8B recovery inventory across branches

Inventory scope: read-only review of local Git refs and curated repository evidence on 2026-12-12. This note records reusable material and limits; it does not qualify Y8B training or a new scientific result.

## Name resolution

The requested name **“Valente”** does not resolve to a local or remote branch, tag, commit subject, or tracked repository text in this checkout. Exact searches for `Valente`, `Valenti`, and `Valen` found no identity. It may be a misspelling or a reference outside the fetched refs; do not attribute any findings below to a “Valente” branch. Relevant refs found are `origin/Elendril` (separate branch head `d57012b4`), `origin/anra-hexcore` (`da7b8f70`), `origin/palantiri` (`386c26fe`), and `origin/neon/hexcore-grand-discovery` (`9f66c638`). The checked-out detached `origin/hitchhiker` line contains Y8B recovery documentation and code.

## Avendi/Y8B custody and measured replay

Primary documents and code in the current tree:

* `research/avendi/AVENDI_V8_Y8B.md` — owner mandate and historical task.
* `research/avendi/Y8B_EXECUTION_CONTRACT.md` — required claims, evidence criteria, known root-cause hypotheses, and resource limits.
* `research/avendi/Y8_DONORS.md` and `research/avendi/Y8_READINESS.md` — archive identities, replay measurements, run roster, measured code coverage, and owner-run gaps.
* `experiments/avendi_y8/` — donor restore/replay (`donors.py`), campaign registry/workers and rescorer; these files are present on the checked-out hitchhiker tree. Y8B is not present under `origin/Elendril` at its current tip, so do not assume the Elendril code includes or pins this campaign.

Y8B source identity is `8fcfd9c3788a4ea6398c7e666ff69bf0ff3579fd`; the reviewed report is `722881066bf1dac582985f8b9951bdb23edbc92d`. Its historical categorical reference used 512 updates × 16 presentations/update. The repair criterion is stricter than a frozen intervention: select a 20M method on development, then require at least 122/128 complete eight-sibling families per seed on newly generated panels, at least 99% local addressing accuracy, and finite stable learning for seeds 7/19/41. A capacity claim additionally needs a preregistered 20–80% small-model tier and ≥10 percentage-point gain per seed on locked fresh worlds with positive paired interval and measured compute cost.

The existing Y7 donor inventory reports three local archives and one missing archive: `AVENDI_Y7_Y4_Y5_FULL.zip` (1,326,751,912 bytes; SHA-256 `f82c4f127d5efc222701c34545ef98e23f87713c34805ec436ff9008aab14674`), `AVENDI_Y4_FULL.zip` (4,503,835,147 bytes; SHA `7d006b2e72c18ed5a763d873cb23c5bba053e6ce8426c79ad13cb1857c2bb4a1`), and `AVENDI_Y5_FULL.zip` (362,133,665 bytes; SHA `f144523c0e3f7822e53c6516913a3840a0ca2a5be9cc15105defd28526146797`) were reported available in Downloads on 2026-12-03. `AVENDI_Y6_FULL.zip` was not found; its pinned SHA is `1edf8403508888f7ad00d2a3e669f44262aa0be412f4dcd11bc21e0e902bf4e4`. These are inventory statements in the report, not a fresh re-hash of external Downloads during this review.

Measured donor replay on 2026-12-03: CPU restoration and exact development row/summary parity for all three seeds: 2,560 X1 rows, 2,560 X2 rows, and 20 X4 policy rows per seed. Named X4 weights are update 384; X1 crossed is update 768; X2 learned evidence is update 192. X2 engineered has no trained checkpoint; it uses restored X1 weights with the registered engineered stopping rule. The report says the focused donor tests passed (7 passed) and three-seed development qualification had `all_qualified = true`. This is reproduction of old development evidence, not fresh confirmation. No eligible confirmation lock was supplied, so Y7 confirmation was not run. Y7 itself was partial (75/84 development dispositions); nine were pending original Y4/Y5 inputs and the global confirmation lock never opened.

Y8 engineering evidence: six ~19M-parameter candidate families instantiated and backward-tested on CPU; tensor-size gradient coverage exceeded 99.9%, but this counts a tensor if any scalar has nonzero gradient and does not show scalar-level useful learning. No 20M model was trained to convergence in the local report. The split audit found all six development graph shapes recurred in transfer (12 seed-7 reader families/split; 4 train shapes, 6 dev, 6 transfer), so old transfer supports new instances of known shapes, not unseen-shape generalization. The Y8 roster is 327 conditional job IDs, not completed results. CPU-only local PyTorch leaves T4 throughput/memory, multi-session production transfer, and substantive Y8 results pending owner execution. Y6 historical weight replay is blocked by the missing Y6 archive.

## HEXCORE cross-branch context

`origin/anra-hexcore` tracks the Hexcore research line, including `research/HEXCORE_COMPLETE_SYNTHESIS_AND_CODEX_HANDOFF.md`, cycle reports/code, and the later `research/gen_c_v5_neural_bridge`, `gen_c_v6_foundations`, and `gen_c_v7_breakthroughs` trees. The synthesis describes controlled, task-specific mechanisms and failures, not a general-purpose AGI result. Its numeric claims are historical branch reports, not Y8B measurements: examples include C4 mandatory routing reaching 0.915 at L=10 (and cited curated-witness results at 1.0), a joint Cycle-7 LM/state run at 26.25% versus 26.50% baseline, and documented failures of earlier spectral guards and halting claims. Treat these as leads only; reproduce on the pinned Hexcore source and benchmark before transferring conclusions to Avendi.

The repo already has an integration bridge under `research/hexcore-grand-validation/elendril_bridge.py` on a separate validation branch family. It is a candidate for reviewing cross-program interfaces, not proof that Hexcore checkpoints or methods satisfy the Y8B criteria. Keep model/benchmark identity and source commit attached to any reuse.

## Palantiri and Gauntlet infrastructure

Current checkout locations: `anra_v5/palantiri/`, `anra_v5/planthir/`, and `gauntlet/`; canonical operational notes are `agent.md`, `anra_v5/planthir/agent.md`, `research/planthir/orchestrator_agent.md`, `research/planthir/execution_agent.md`, `gauntlet/AGENT.md`, and `gauntlet/GAUNTLET.md`. Repository instructions require Level 8 lifecycle discipline and prohibit equating training completion with scientific completion. Gauntlet is version 2.0.0 in the current tree, with 67 registered testers, 9 rating profiles and an independent verifier; it is a judge, not a training campaign. Do not change its benchmark/scoring rules to help an experiment pass.

`origin/palantiri` contains `research/planthir/LEVEL8_FAILURE_FORENSICS_AND_UPGRADE.md`. That report attributes earlier campaign failures to both orchestration and experimental design, and lists corresponding safeguards: dynamic lane scheduling, accurate timing/preflight, batched/sharded inference with no silent singleton fallback, cross-version obligations, execution-bound confirmation, exposure auditing, truthful optimizer receipts, and typed checkpoint semantics. Its X7 evidence says 9/205 fits completed in 285 minutes; X7B design registered 316 jobs and its report awaited owner GPU launch. These historical counts are neither Y8B execution evidence nor universal claims about current runtime behavior.

The existing `research/avendi/Y8B_EXECUTION_CONTRACT.md` explicitly preserves the original Y8 source identity for historical continuation and allows Y8B development separately. Its operational contract expects original Y8, Y7/Y4/Y5, and prior Y8B FULL shards for resumption; optional Y4/Y6 archives gate their own historical comparisons. It describes ~221 MiB for 19.31M FP32 parameters plus Adam moments before gradients, activations and serialization, and gives dense FP32 parameter-plus-Adam estimates of 0.56/1.12/5.59/11.18 GiB for 50M/100M/500M/1B. These are arithmetic estimates only; actual GPU throughput, memory and archive size require measurement. It explicitly excludes ≥100M training from Y8B.

## Recovery boundaries

1. Preserve archive SHA, internal manifest/checkpoint hashes, source commit, update count, and model spec when restoring donors. Never call a weights-only checkpoint an exact continuation.
2. Keep prior development replay, fresh confirmation, training completion, and scientific qualification as separate states. Confirmation must have its required independent cohort and valid unlocked lock; old dev parity cannot substitute.
3. Recover historical Y6 only if the exact external FULL archive becomes available and verifies against its pinned identity. Until then mark it pending/unavailable, not failed or inferred.
4. Use Hexcore and Palantiri/Gauntlet findings as infrastructure or hypothesis context. Only Y8B's registered, paired, held-out outcomes can establish its claims.

## Git evidence checked

Key refs inspected: `origin/hitchhiker` / current detached `HEAD` (`945424ed`), `origin/Elendril` (`d57012b4`), `origin/anra-hexcore` (`da7b8f70`), `origin/palantiri` (`386c26fe`), `origin/neon/hexcore-grand-discovery` (`9f66c638`), and `origin/exp/avendi-v8-y3`. `git log --all -- research/avendi` confirms the Y8 reconstruction lineage, including source `8fcfd9c3`, report `72288106`, and later recovery work. No exact `Valente` ref was present in `git show-ref`; the searched branch and tracked-text evidence also yielded no exact name.
