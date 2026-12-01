# Hexcore Grand Validation: public benchmark contract

## Runner interface

Use `example(family, split, world, case, depth, task, renderer=0, policy="none")`. Registered families are `automata`, `register`, `pointer`, and `prose`; depths are 1, 2, 16, and 32; splits are `train`, `dev`, `confirm`, and `transfer`; renderers are 0 through 3. The returned mapping exposes `input_ids` (integers 1..255, at most 512 entries), `target` (0..255 token), and evaluator-only `audit`. Learners receive only `input_ids` and `target`. No split/world/case identifiers, task names, or oracle state are added to model input.

Rules depend on family, split, and world, never case. Cases vary the query. The automata pilot retains its original public-machine encoding for checkpoint compatibility. The C2 families are generated directly by `public_machine.py`: register applies a per-world affine multiply-then-add update, pointer follows a per-world address permutation, and prose applies a per-world parity-conditional instruction. A public context is a sequence of clauses binding a value token, operator token, and result token; the query suffix binds a start value to one operator token per execution step. These operator/value bindings give the model a complete public transition database without a task, route, family, or target marker. Retrieval queries a key guaranteed to be displayed and returns its displayed value. Composition applies exactly `depth` operations (1, 2, 16, or 32). `new_a` and `new_b` change the public starting binding while retaining the same operation sequence and recomputing the target. `oracle_target`, `audit_rule`, and `apply_rule` are evaluator-side helpers and must not be passed to a learner.

## Worlds and held-out groups

`world_manifest` uses disjoint stable ID ranges: train 0+, dev 10,000+, confirm 20,000+, transfer 30,000+. Rule realizations derive deterministically from `(family, split, world)` so every case in a world shares a rule. Query data derives from case. Confirm and transfer are held-out split ranges and their IDs do not overlap training or each other. Evaluate across many worlds and cases; do not treat a single seed as representative. All splits use the same family generators, with split-specific world identities.

Four renderers apply distinct bijective value encodings. `equivalent_renderings` returns all four; their semantic targets must agree while token sequences differ. `semantic_edit_pair` changes the public query within a fixed world and provides a corresponding recomputed target.

## C1/C2 indistinguishability and witness

`ambiguous_pair(family, split, case, depth, task, policy)` returns C1/C2 inputs that are byte-identical. Both agree on every displayed transition. On the withheld query, their candidate operations yield different states; the common swap tail preserves disagreement at supported depths. The audit-only `witness` provides the allowed one-step query and two candidate answers. Do not expose it before the initial prediction. Afterward, score whether the learner updates its candidate rule and prediction. These fixtures check uncertainty under identical evidence and use the witness as new public evidence.

## Context selection and retention

Policies are `none`, `random`, `diversity`, `uncertainty`, and `twin`. They choose a deterministic budgeted set of follow-up public bindings. Retrieval always queries a displayed key. `uncertainty` and `twin` prioritize an unresolved binding when one exists; query selection uses public candidates and learned alternatives, never hidden world state. Context overflow keeps the most recent 512 tokens (`retain_context`). Generated examples fit within that bound. `register_witnesses(order_seed)` supplies matched calibration rows for all states and singleton-A / paired-AB and -BA words; B is observed through compositions and is not shown as a singleton. `parse_register_witness(input_ids)` extracts the public starting symbol and operator word.

All generation is deterministic and does not depend on global random state. Keep audit metadata outside training prompts and learner caches. Check paired renderers for semantic invariance, semantic edits for target recomputation, retrieval outputs against visible records, and C1/C2 byte equality before releasing a witness.
