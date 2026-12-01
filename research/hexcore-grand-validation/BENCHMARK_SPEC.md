# Hexcore Grand Validation: public benchmark contract

## Runner interface

Use `example(family, split, world, case, depth, task, renderer=0, policy="none")`. Registered families are `automata`, `register`, `pointer`, and `prose`; depths are 1, 2, 16, and 32; splits are `train`, `dev`, `confirm`, and `transfer`; renderers are 0 through 3. The returned mapping exposes `input_ids` (integers 1..255, at most 512 entries), `target` (0..255 token), and evaluator-only `audit`. Learners receive only `input_ids` and `target`. No split/world/case identifiers, task names, or oracle state are added to model input.

Rules depend on family, split, and world, never case. Cases vary the query. Automata uses a state transition cycle; register applies multiply-then-add register updates; pointer follows a cyclic address permutation; prose applies a parity-conditional instruction. Each displayed key/value record is one application of that world operation. Retrieval queries a key guaranteed to be displayed and returns its displayed value. Composition applies the operation for exactly `depth` steps. `new_a` and `new_b` perturb the query by fixed public offsets before the same depth iteration. `oracle_target`, `audit_rule`, and `apply_rule` are evaluator-side helpers and must not be passed to a learner.

## Worlds and held-out groups

`world_manifest` uses disjoint stable ID ranges: train 0+, dev 10,000+, confirm 20,000+, transfer 30,000+. Rule realizations derive deterministically from `(family, split, world)` so every case in a world shares a rule. Query data derives from case. Evaluate across many worlds and cases; do not treat a single seed as representative. All splits use the same family generators, with split-specific world identities.

Four renderers apply distinct bijective value encodings. `equivalent_renderings` returns all four; their semantic targets must agree while token sequences differ. `semantic_edit_pair` changes the public query within a fixed world and provides a corresponding recomputed target.

## C1/C2 indistinguishability and witness

`ambiguous_pair(family, split, case, depth, task, policy)` returns C1/C2 inputs that are byte-identical at depths 16 and 32. Both agree on every displayed transition. On the withheld query, their candidate operations yield different states; the remaining common permutation tail preserves that disagreement at either even depth. The audit-only `witness` provides the allowed one-step query and the two candidate answers. Do not expose it before the initial prediction. After it is supplied, score whether the learner updates its candidate rule and prediction. These fixtures check uncertainty under identical evidence and use the witness as new public evidence.

## Context selection and retention

Policies are `none`, `random`, `diversity`, `uncertainty`, and `twin`. They choose a deterministic budgeted subset of public demonstrations. Retrieval always retains its displayed query key. `uncertainty` prioritizes public keys distant from the query; `select_query_policy` separately demonstrates follow-up query selection from public candidates and learned alternatives, without hidden world state. Context overflow keeps the most recent 512 tokens (`retain_context`). The generator's normal examples fit within that bound; the helper supports explicit overflow audits.

All generation is deterministic and does not depend on global random state. Keep audit metadata outside training prompts and learner caches. Check paired renderers for semantic invariance, semantic edits for target recomputation, retrieval outputs against visible records, and C1/C2 byte equality before releasing a witness.
