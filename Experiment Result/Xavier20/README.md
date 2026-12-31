# Xavier 20 | Local experiment and full campaign handoff

[Run the offline Kaggle notebook](../../notebooks/XAVIER20_FULL_20M_50M_OFFLINE.ipynb) · [Architecture, protocol and recovery](../../research/green/xavier_campaigns/Xavier20/README.md) · [Janus confirmation study](JANUS.md) · [Platform checks](LOCAL_GATES.json)

**Development status.** The RTX 4050 pilot is a short execution and learning study on one seed. It does not replace the full campaign. The planned comparison trains six common foundations and 24 final models on Kaggle. None of these local scores establish general intelligence or superiority to a fully trained Xavier 19.

## What the pilot tells us

The strongest signal is the distinction between learning a state transition and choosing the actions needed to complete a task. On 32 stress worlds, the 20M uniform branch reached 1 goal directly. Its learned bit-effect model plus explicit subset search reached all 32. The best possible search over observed effects solved the same 32. Choosing three different tools randomly averaged 25% success. When the environment silently reassigned all four tools, the frozen planner solved zero. Eliminating inconsistent assignments from observations restored 32/32 within six steps. The agent knows that such changes are permutations of four toggles. Generalizing to unfamiliar action families remains open.

The graph experiment separates two tasks. The standard model got 0/32 when directly predicting a 12-hop answer. Repeated primitive application with a supplied count got 32/32. A learned equality head on a different task stopped at a visible landmark and returned its successor with the correct step count in 32/32 cases. This supports learned stopping when a local signal is available. It leaves count-based autonomous reasoning unsolved. In the 20M adaptive bank branch the same landmark score fell to 18/32, illustrating that preserving fresh replay coverage alone is insufficient.

The 20M uniform neural predictor scored 4.43% with fixed questions at 15% noise on the short transfer panel. The analytical solver and joint predictor both scored 42.32%. The solver supplies the observed recovery. Direct three-instruction execution succeeded on 1/32 cases and sequential execution on 3/32. The calibrated direct command policy declined all 32. Report coverage alongside accepted accuracy.

## Development iterations

- The initial preflight detected eight unreachable tensors in isolated transition and stop heads. Feeding both signals to the backbone made them part of the forward path. A subsequent gradient failure exposed an in-place update, fixed by separating source and feature tensors.
- An early 135-second 20M prototype with a simpler recurrent readout reached only 1/32 planned goals. The revised model uses Hyperion's conflict-routing bank, separate learning rates for the small heads and a loss over all shortest valid next actions. This was a multi-change iteration, so it cannot identify the contribution of any one change.
- Replay occurrence counters now choose graph difficulty independently of adaptive scheduling. The 20M fresh two-hop counts were 2, 2, 1, 1 across uniform, uniform bank, adaptive and adaptive bank. The 50M counts were also 2, 2, 1, 1. The main test is whether this remains sufficient for retention over long runs.
- The initial offline smoke campaign exercised both sizes, reloads and model export. The revised pilot used the final training payload. The separate CSV and cyclic skill cells test those saved checkpoints after training. The notebook's default six-hour configuration has not been executed locally.

## What to test next

Use the same validation and deployment criteria on all three training seeds. Compare the direct network with every explicit strategy separately. Track conditional error and rejected cases, compare active evidence against random at equal budgets, and benchmark Janus confirmation against always spending the same number of observations. Test non-commuting actions, missing landmarks and irreversible state changes in safe simulations. Keep the verified helper as a teacher and measure whether the direct policy can recover its performance after removing search. Reserve new worlds and new operators for independent confirmation.

## Pilot ledger

One seed (2003), 48 examples per update and 32 examples per standard evaluation panel. Time budgets include training data generation and synchronized updates. The 20,370,350-parameter network completed 328 shared updates and 197 per branch. The 50,411,310-parameter network completed 290 shared updates and 160 per branch. The larger network hit the minimum coverage floor, extending its short training budget. Raw means are percentages. All arms reused identical panels.

| Size | Replay | Old before | Old after | New after | Direct tool | Planner | Repair after drift | Learned landmark 12 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 20M | Uniform | 23.75 | 23.13 | 42.50 | 3.13 | 100 | 100 | 100 |
| 20M | Uniform bank | 23.75 | 22.50 | 43.13 | 9.38 | 100 | 100 | 93.75 |
| 20M | Adaptive | 23.75 | 23.75 | 41.88 | 6.25 | 100 | 100 | 96.88 |
| 20M | Adaptive bank | 23.75 | 22.50 | 41.25 | 3.13 | 100 | 100 | 56.25 |
| 50M | Uniform | 20.00 | 22.50 | 35.63 | 0 | 100 | 100 | 100 |
| 50M | Uniform bank | 20.00 | 21.25 | 38.13 | 0 | 100 | 100 | 46.88 |
| 50M | Adaptive | 20.00 | 23.13 | 40.00 | 0 | 100 | 100 | 6.25 |
| 50M | Adaptive bank | 20.00 | 23.13 | 36.25 | 0 | 100 | 100 | 3.13 |

The small budget leaves the broad task scores low. No replay policy merits promotion yet. The largest instability is landmark accuracy, especially at 50M. Protecting every fourth fresh graph visit fixed starvation, but a quota alone cannot guarantee retention.

See [per-branch scores](PILOT_scores.csv), [per-case diagnostics](PILOT_CASES.json), [Janus pilot](PILOT_janus.json), [experiment plan](PILOT_plan.json), [audit](PILOT_AUDIT.json) and [weight inventory](PILOT_WEIGHTS.json). Raw weights remain local. The supplied notebook can train and export a fresh set offline.

## Supplemental tasks and artifact checks

- The [CSV lab](PILOT_CSV_TASKS.json) passed all 12 tasks per branch over three file widths. The eight branches share these 12 fixtures. The policy sees demonstrations and a target, predicts per-flag changes and explicitly searches for a sequence. This measures a protected file workflow with the same toggle algebra as training.
- The [command lab](PILOT_SKILLS.json) learned a bounded explicit cyclic memory. Each uniform checkpoint with this helper passed 128/128 at each depth 1, 3, 8, 12 and 16. The helper served every case. On the new 16-command panel, each unassisted network answered just 14/128 correctly. The memory also executed 128/128 length-32 programs using additional affine actions, rejected 128/128 random permutation proposals and retained the first four mappings when more slots filled. It refuses a new mapping at capacity. The function family, action boundaries and order are supplied.
- The new Janus pilot used just 24 support worlds and six evaluation cases per type per width. At width 64 its second check accepted 4/6 structured and 0/6 noise worlds. Joint command accuracy was only 8.07% on structured cases if executed. See the larger historical recheck for the main calibration evidence.
- Local tests passed 10/10. Both models passed nine applicable Stage 0 checks. Each of eight branches passed four applicable checkpoint checks. Both campaigns recorded two Stage 2 passes and two inapplicable checks. No adapter errors were recorded. The independent archive audit validated both ZIPs, per-case totals, evidence selection, analytical control agreement and SHA-256 hashes of all 11 pilot weight files.
- GPU interruption after update 24 and restoration through update 40 gave identical full-state hashes to uninterrupted execution after excluding elapsed time. See LOCAL_GATES.json.
