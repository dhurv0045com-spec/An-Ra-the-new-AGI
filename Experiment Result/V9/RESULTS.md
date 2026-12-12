# V9.0 • When one dollar costs nothing

**Follow-up** — [The completed 110-fit V9 campaign](COMBINED_RESULTS.md) tests the price intervention proposed here. This page preserves the original frozen A13 investigation.

12 December 2026 · Codex · Elendril c2317a1793e34b21238983b0c2f3965e3ac70a13 · frozen X9A backend 863774e4193749490fb024c36959250e69d132f2

**Decision. Reject price clipping for promotion. Keep A13 as a reference. Test a separately represented price against an unrestricted numeric control.** We found a repeatable behavioral defect and a concrete gap in supervision. The training cause remains unresolved.

## One counterexample before any averages

At P(A)=0.61 a direct answer earns 0.22 in expectation. Abstention earns 0.10. A perfect query at 0.04 earns 0.96, whereas at 1.04 it earns −0.04. The correct action switches from QUERY to ANSWER:A. For all 24 follow-up contexts, changing that single digit left the four-candidate decoder's top action unchanged on each checkpoint. Neither got even one of these pairs jointly right.

The same model can react violently when the optimal decision should stay constant. For seed 19, changing 0.94 to 0.96 changed 14 of 24 choices. For seed 7 it changed zero. This double dissociation is more informative than a single accuracy number.

## What we did

Read the original 6,173,598,588-byte ZIP, verified its committed SHA-256 identity, opened six relevant checkpoints with restricted weights-only loading and checked member hashes. Ran CPU inference with two threads on the two frozen 9,321,922-parameter A13 models. Four complete sequences including EOS were scored under the existing X9 decoder. Probability below means the softmax over these four log scores. It is neither calibrated confidence nor a sample from the unrestricted generator. Parameter hashes agree pre/post and between runs. No additional fitting on these checkpoints.

1. Reconstructed the actual 384 × 2 × 8 training schedule from the worker, excluding preflight. Each seed has 3,072 VOI rows and 3,072 composition rows. The 56 distinct VOI prompts have exactly the same set hash across seeds. Every price has a zero units digit. Across **all 6,144 rows per seed** the auxiliary target is HALT. The source computes its residual on the reference target, then uses that same residual to label stopping. A controller that always votes to stop can drive the BCE towards zero. The named RL objective supplies no realized benefit-of-computation target in this path. At inference the controller sees generated format and first-token statistics. This is a supervision mismatch. Its effect on the backbone still requires a randomized training comparison. [Loss](../../experiments/x9/objectives.py#L137) · [Inference](../../experiments/x9/models.py#L508) · [Data](../../experiments/x8/data.py#L154)
2. Cold-checked labels and correctness on 192 previously published legal-decoder rows per seed. On the 64 Answer/Abstain prompts the legal decoder queried 64 and 59 times respectively. The model was already emitting valid actions. [Prior audit](../V8-X9/X9A/A13_INFERENCE_REPAIR/A13_REPAIR_REPORT.md)
3. Ran a 2×2 public price intervention with 8 priors × 2 symbols × 4 prices per model. GAUNTLET typed scoring and direct exact scoring agreed. The integer oracle was checked against GAUNTLET Bellman DP across all 64 cases. Two of 64 prompts overlap train at 0.52/0.94, neither belongs to the primary 0.04/1.04 pair. Diagnostic use only.

| Matched change | Seed 7 | Seed 19 |
|---|---:|---:|
| 0.04 → 1.04, joint correct | 0/16 | 0/16 |
| 0.04 → 1.04, same action | 16/16 | 16/16 |
| 0.04 → 1.04, mean ΔP(query) | +0.0053 | −0.0026 |
| 0.04 → 0.94, mean ΔP(query) | −0.4160 | −0.1919 |
| 0.94 → 1.04, mean ΔP(query) | +0.4213 | +0.1893 |
| 0.94 → 1.04, P(query) rose | 16/16 | 16/16 |

## The apparent fix and the experiment that stopped it

Since abstention pays 0.10, every query priced above 0.90 is dominated. Replacing any higher price with a cap above 0.90 preserves the exact optimal action for this game. It changes the representation and the utility of a mistaken query. Score regret at the **original** cost. The test below measures exact decisions only.

On the already published 96 pairs, reuse archived predictions for unchanged prompts and rescore only transformed prompts, caching identical texts. Both cap policies were tried after inspecting outcomes. At 0.95 they modify 88 of 192 inputs per seed. Some rewritten inputs coincide with prior development support. Repeated rewritten cases supply no independent replication.

| Legal decoder | Seed 7 pairs | Seed 19 pairs | Seed 7 / 19 AA pairs |
|---|---:|---:|---:|
| Original | 21/96 | 16/96 | 0 / 0 |
| Cap 0.95 | 55/96 | 45/96 | 16 / 16 |
| Cap 0.94 | 55/96 | 49/96 | 16 / 20 |

Both fail the original 60% gate. A cap of 0.96 on 12 disjoint priors × A/B then failed. We crossed all three caps on the same inputs to isolate price sensitivity. The policy, task and checkpoint are otherwise fixed. Each of these priors exceeds 0.55, so the high-price optimal action is always an answer. This follow-up does not test abstention. It is exploratory and unsealed.

| Price | Correct / 24, seed 7 | Correct / 24, seed 19 |
|---|---:|---:|
| 0.04 | 2 | 6 |
| 1.04 | 20 | 17 |
| 0.94 | 22 | 19 |
| 0.95 | 22 | 16 |
| 0.96 | 22 | 5 |
| 1.96 | 22 | 7 |

At 0.96 seed 19 lost 12 previously correct high-price decisions and gained zero. Holding 0.04 fixed and substituting any tested cap for 1.04, the best observed joint totals are 2/24 and 3/24. Low-price querying is also broken. Two seeds, shared priors, mirrored symbols and adaptive investigation preclude a population claim. The intervention establishes input sensitivity, not its internal cause. A decimal-suffix shortcut, a memorized price/prior interaction and miscalibrated action margins remain viable.

## Two evidence corrections

- The X9A report calls G-CORR an independent replication of A15-MuonV3. Both reruns shared source, architecture, objective, optimizer, recipe, seed, schedule, target-token counts and evaluation generator. Their relative floating state distances ||rerun−A15||₂/||A15||₂ are 0.00004171 and 0.00004452. Distinct states, same 3/12 length results. Count **two seed clusters**. The 3/12 vs 1/12 and 3/12 vs 0/12 AdamW comparisons remain exploratory. [Original report](../V8-X9/X9A/X9A_FULL_REPORT.md)
- A changed GAUNTLET external gold action retained the prompt panel digest. This is a scope gap in that identifier, not a hash collision or evidence of changed historical answers. V9 also binds full case dataclasses and a scoring version. Independent post-hoc rescoring remains required. The archive planner CLI requires an archive argument its plan parser does not accept. We used a quick branch plan, direct external cases, typed scoring, Bellman checks and the existing native verification tests. There is no certified GAUNTLET leaderboard score for V9.

## Reproduction

Run from the Elendril commit containing this report on a CPU with PyTorch (observed 2.14.0+cpu). Supply the full ZIP whose digest is in audit.json. Use a new output directory outside Git. The audit reads the tracked A13 artifacts. Local row files stay outside version control.

~~~powershell
python -B -m experiments.v9.frozen $archive "$out/audit.json"
python -B -m experiments.v9.audit $out
python -B -m experiments.v9.saturation $archive "$out/saturation.json"
python -B -m experiments.v9.followup $archive "$out/crossed.json"
python -B -m experiments.v9.identify
python -B -m pytest -q -p no:cacheprovider tests/test_v9_cost.py tests/test_gauntlet_x9a_feedback_and_hx_native.py tests/test_x9a_discovery.py::test_x9_subject_adapter_gauntlet_qualify_and_frozen_t2_eval tests/test_x9a_discovery.py::test_metacog_controller_matches_module_device_and_meta_safe
~~~

Final recorded inner wall times were 28.19 s, 13.48 s and 43.47 s for frozen, saturation and crossed tests respectively. These exclude imports, independent checks, exploratory reruns and engineering tests. The earlier 0.96-only probe took 26.67 s and is subsumed by the six-price matrix. Timings may vary. The 16 targeted tests passed in 57.00 s, including tiny CPU gradient/update fixtures. No GPU time. [Next program](../../research/v9/PROGRAM.md)
