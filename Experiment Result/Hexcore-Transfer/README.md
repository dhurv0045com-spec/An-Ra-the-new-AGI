# Transferring verified corrections to related contexts

**Question.** Can a protected learner reuse verified observations on unseen inputs while retaining correct four-state answers? On eight new synthetic seeds, guarded transfer repaired 172 of 261 failures on related contexts with 173 clean state queries. All 1,275 previously correct answers survived. The same single-neighbor lookup without evidence lost one correct answer.

## Results on seeds 1901–1908

Each regime has 1,536 test views. A correct answer requires all four states. Baseline is the preceding exact-correction learner, using the same bank, encoder and verified records. The default method tries two agreeing neighbors first, then a single neighbor with a clean check if budget remains.

| Test | Baseline exact | Default exact | Fixed | Correct lost | Wrong to wrong | Target queries |
|---|---:|---:|---:|---:|---:|---:|
| Fresh observation |1,298|1,485|187|0|0|187|
| Related context |1,275|1,447|172|0|0|173|
| Conflicting context |631|731|100|0|15|171|

**Why the check matters.** The learner asks about one state where the proposed and existing rules disagree. A correct existing rule must match a truthful answer on that state, so the proposed switch cannot pass. This protects whole-rule correctness under clean evidence. It does not guarantee every state of a partially correct rule survives. A third rule can match the proposal on that state and disagree elsewhere. The conflict experiment exposed 15 such switches. With noisy or untrusted evidence use passive prediction or a separate full audit. Transferred answers are never written into the verified records.

### Controls

The table shows repairs / previously correct answers lost. Both similarity-only controls are diagnostics.

| Policy | Fresh | Related | Conflict |
|---|---:|---:|---:|
| Single nearest, no check |187 / 0|172 / 1|100 / 0|
| Two agreeing, no check |158 / 0|156 / 1|92 / 0|
| Two agreeing, clean check |158 / 0|156 / 0|92 / 0|
| Random eligible nearest, matched check cost |158 / 0|156 / 0|88 / 0|
| Two agreeing, up to 12 checks per seed |92 / 0|94 / 0|52 / 0|

The random control samples nearest-pin disagreements without a similarity floor, matching the two-neighbor checked arm's query count per seed. Those two policies tied on fresh and related views. The default's extra coverage costs additional questions. There is no demonstrated efficiency advantage over random selection on those two regimes at matched cost.

## Procedure and iteration

For each seed, fit the previous paired-view encoder and present one example for each of 48 distinct rules to the protected bank. Audit answered observations from two further draws per context with up to 384 clean queries per seed. This includes both verified hits and corrected mistakes. The final eight banks used 2,976 source queries in total, shared across policies and regimes. Initial bank acquisition is separate. The learner receives sensors and requested state outputs only.

Each test draws four new observations per context. Fresh uses the original centers. Related adds independent Gaussian perturbations of scale 0.18 to each latent center while retaining the rule. Conflict uses the shifted centers with new observations and swaps half the rules for previously unseen functions. Transfer is evaluated without updating the source bank. These tests cover familiar rules under a context shift. Discovering a genuinely new function requires more evidence.

Development seeds 1801–1808 exposed two related-context losses for unchecked pair agreement. Adding a clean check removed both, with 173 repairs. We then added single-neighbor fallback and ran the six policies on different seeds. These are CPU diagnostics without sealed qualification. [Development rows](development.json) and [final rows](trials.json) include per-seed switches, queries and persistent bytes. Source costs repeat across rows for a given seed.

## Using the learner

Load a previous correction checkpoint with TransferMemory.restore(encoder(), state, threshold=original_threshold) from research.green.correction_transfer. The inherited check and audit_hits methods acquire verified observations. Call model.transfer(batch, ask, budget) where ask(row, state) returns a clean integer in 0 through 3. The result contains predictions and a mapping from queried row to (state, accepted). Zero budget uses passive prediction. Set fallback=False to require two agreeing neighbors.

The learner recomputes normalized embeddings from existing pins. It ranks offers by the weakest supporting cosine similarity minus the strongest conflicting similarity, requires a positive gap and a supporting similarity of at least 0.80, and skips exact pins, quarantined views, misses and near-identical bank anchors. It stores no new persistent tensors. Final banks held 90–96 pins and used at most 14,335 of 14,336 persistent tensor bytes. Batch scores and temporary embeddings require extra working RAM. Each run checks that model state remains identical after transfer.

## Reproduction from repository root

    python -B -m unittest tests.test_transfer tests.test_self_correction tests.test_consolidation tests.test_neural_memory
    python -B research/green/transfer_trials.py development.json --development
    python -B research/green/transfer_trials.py trials.json

Next, compare one versus multiple disagreement probes with a fixed query allowance and count incorrect individual states as well as incorrect whole rules.
