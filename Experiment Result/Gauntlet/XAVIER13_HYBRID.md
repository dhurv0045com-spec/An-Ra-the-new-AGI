# Xavier 13 structured choice results | 26 December 2026

On the RTX 4050 Laptop GPU, the saved mixed-curriculum pilot scored **6/14** with its original byte scorer and **14/14** with the hybrid agent. Reopening the hybrid bundle reproduced 14/14 with identical case outcomes. All applicable preflight tests passed. No adapter errors occurred. The original 20,000,000 weights remain frozen. No Gauntlet code or thresholds changed.

[Curated metrics and digests](XAVIER13_HYBRID.json) · [Agent handoff](../Xavier13/NOTEBOOK_HANDOFF.md) · [Reasoning module](../../research/green/xavier13_reasoning.py) · [Paired experiment](../../research/green/xavier13_upgrade.py)

## What changed

The original scorer only ranked text continuations. The upgraded agent reads scalar assignments and bullet lists, then executes bounded arithmetic, graph traversal, event replay and simple counterfactual expressions. It fits modular affine rules from demonstrations. Graphs and event streams are local to a request and never write into the persistent store. If there is no supported result among the choices it falls back to the original model. This is structured execution with a hand-written grammar informed by the public benchmark. The measured transfer includes support for both public renderings.

For evidence decisions a 256-unit random-feature network fits four action values by ridge regression from 32,768 simulated continuous scenarios. Inputs are prior, reliability, fee fraction and wrong-answer penalty. Positive stakes scale all utilities equally. The default penalty is 1.5. No benchmark examples, case IDs, task identifiers or hidden answers enter the fit. The additional memory holds 1,280 random projection coefficients and 1,024 fitted coefficients (9,216 bytes in FP32). On 16,384 new simulated scenarios it chose the utility-maximizing action 96.52% of the time. Average regret was 0.00093 per unit stake.

## Public results

| Test and measure | Byte | Hybrid |
|---|---:|---:|
| A03 net accuracy drop | 0 | 0.75 |
| C01 composition accuracy | 20.83% | 100% |
| C02 graph accuracy | 6.25% | 100% |
| C03 revision accuracy | 6.25% | 100% |
| C04 acquisition accuracy | 25% | 100% |
| C05 joint consistency | 0% | 100% |
| C06 clean four-shot accuracy | 0% | 100% |
| C07 alternate renderer accuracy | 18.75% | 100% |

A03 disables the learned decision route, exposing the byte fallback. Accuracy on eight decisions dropped from 100% to 25%. A 0.1-radian norm-preserving rotation of paired hidden channels retained 100%. This measures the new policy's contribution. The original latent thought mechanism remains unproven. A04 compares a one-operation limit with full execution. Its score delta mixes log-likelihoods and interpreter indicators and should not be interpreted as a calibrated effect size. E01 counts the exposed byte module only. Use the explicit full-system accounting above.

## Retention and limits

* The original sensor, byte, transfer and laboratory evaluations matched the archived pilot exactly before and after reload. The entire network state digest was unchanged. Byte composition and conditional probes remain at 0/64 each.
* Of 160 paired outcomes, 105 changed from wrong to correct, 30 stayed correct, 24 stayed wrong and one previously correct answer became wrong under corrupted demonstrations. The learner can follow a coherent false rule. Zero-shot and corrupted four-shot accuracy were both zero. Clean four-shot was based on just two cases.
* Stage 2 paired comparison and preservation passed. Matched exposure was unavailable because the adapter lacks update counters. There were no sealed cases for independent confirmation. This is one public pilot at seed 13001, without proof of long-horizon retention or general language reasoning.
* Test next on privately authored grammars, conflicts and missing data, unfamiliar rules and evolving streams. Compare symbol-only, byte-only and hybrid routes with equal exposure accounting. Record wrong overrides separately and require independent cold scoring before a generalization claim.

GPU assessment used e5133cf8. The 99-test extracted package used 26c4b4d2, adding the independent test module. The current handoff includes the subsequent Palantiri Level 9 integration and style cleanup.

The final 826,968-byte Level 9 archive verified 264 file hashes. Doctor, three shield suites, selfcheck, v4 and IVIL calibrations and 14 focused tests passed. Cold scoring from that environment again passed 14/14 and reproduced every live case outcome.
