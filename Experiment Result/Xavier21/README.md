# Xavier 21 | Did equal training fix the size gap?

[Offline notebook](../../notebooks/XAVIER21_MATCHED_20M_50M_OFFLINE.ipynb) · [Protocol and recovery](../../research/green/xavier_campaigns/Xavier21/README.md) · [Paired results](PILOT.json) · [Engineering checks](CHECKS.json)

**Pilot verdict.** The two sizes were effectively tied on fresh cases. Both learned with more exposure over the first two mixed milestones. More updates sometimes cost earlier skills. A larger model did not reliably outperform the smaller one. The strongest gain came from representing commands as reusable learned transitions.

## The original confound

Xavier 20's 20M paths averaged 3,287,792 presentations versus 1,663,632 for 50M. The 20M uniform model averaged 67.92% over ten domains and 50M uniform averaged 57.68%. Training to a clock gave the larger model only 50.6% as many examples. That result answers which recipe performed better under the time limit. It cannot establish why the larger model lagged. Xavier 21 now matches exposure. Since it also changes the architecture and curriculum, a dedicated Xavier 20 recipe pair is included in the full notebook.

## Local GPU pilot

One seed, 2003. NVIDIA GeForce RTX 4050 Laptop GPU, PyTorch 2.11.0+cu128. 20,373,492 and 50,414,452 parameters. Each model received 1,600 updates of 48 examples. All five hashes of the actual paired inputs and labels matched. These jobs ran with overlapping auxiliary checks, so elapsed times are unsuitable for speed rankings.

| Updates | Presentations | 20M routed | 50M routed | 20M backbone | 50M backbone |
|---:|---:|---:|---:|---:|---:|
| 400 | 19,200 | 39.69% | 37.81% | 31.56% | 28.75% |
| 720 | 34,560 | 58.13% | 58.13% | 36.88% | 35.00% |
| 1,120 | 53,760 | 61.25% | 62.19% | 37.81% | 38.44% |
| 1,440 | 69,120 | 61.56% | 63.13% | 38.44% | 39.06% |
| 1,600 | 76,800 | 61.25% | 63.44% | 38.13% | 39.69% |

The standard panel has 32 examples in each of ten domains. Rows 720 and 1,440 match cumulative task proportions. The final extension changes the mix. On the standard earlier-task panel 20M slipped from 49.38% to 46.88% over the extension. Relative to the first foundation, 20M lost five previously correct earlier cases and 50M lost one. New correct cases can mask this loss in an average.

## Independent fresh cases

This additional open panel was run after the models were fixed. It uses 512 cases per domain, with two-step graph, command and tool questions. The test distribution differs from the standard panel. Comparing the two sizes within the same panel is the relevant test.

| Measure | 20M | 50M |
|---|---:|---:|
| Final routed mean | 65.45% | 65.57% |
| Final backbone mean | 42.93% | 43.16% |
| Validation-selected routed mean | 64.16% | 65.57% |
| Routed four-command exact | 512/512 | 512/512 |
| Backbone four-command exact | 37/512 | 37/512 |
| Routed two-hop graph | 512/512 | 512/512 |
| Backbone two-hop graph | 0/512 | 0/512 |
| Three-action goals with learned decoder | 358/512 | 382/512 |
| Three-action goals with backbone | 2/512 | 2/512 |

The 50M advantage at the last checkpoint was 6/5,120 answers, or +0.12 percentage points. A paired bootstrap within domains gave a 95% interval of −0.68 to +0.94 points. This estimates case variability for one training seed. The larger model gained 47 correct strings and lost 41 shift answers. Evidence for native transfer remains poor at 36 and 35 correct words out of 512.

Both models answered both versions correctly on every one of 31 fourth-command interventions with a changed target. The executor has explicit symbol boundaries and learns its operator tables. The graph head has the count and a strong relation-matching prior. The tool decoder uses subset correlations. Treat routing as added structure. A backbone ablation at inference cannot establish the effect of retraining without that structure.

**Safeguard failure.** The validation rule kept step 1,440 at 20M and 1,600 at 50M. It selected 50M across sizes. The earlier 20M choice was 1.29 points worse on the large fresh panel than its last checkpoint. Keep both weights. A validation safeguard can reduce the risk of deployment regressions but cannot guarantee improvement. Before any production use, test several disjoint validation panels and bound per-domain losses under additional training seeds.

## Neon comparison

The separate DIA-86 study ran all 128 corridor worlds. With the same exploration per seed, both the BALAH planner and a learned three-parameter value update iterated over observed transitions solved 122. Freezing evidence after exploration solved 99. Removing iterative planning and using a feedforward student trained on random maps solved only three. On separate random maps the iterated update selected an optimal action in 4,095/4,096 states, the feedforward student in 1,980. This comparison supports iterative planning in this small setting. It does not show that the Xavier transformer has internalized a planner. The full Janus width and feature comparison is pending.

## Verification and limits

The platform and judge gates passed, including 28/28 v4 and 36/36 IVIL calibrations. The generic CLI architecture planner only resolves X7. A branch plan plus the live Xavier adapter was used. For each pilot model, Stage 0 recorded 9 PASS, 0 FAIL, 1 NOT_APPLICABLE, 0 ADAPTER_ERROR. Each evaluated trained checkpoint recorded 4 PASS, 0 FAIL, 10 NOT_APPLICABLE, 0 ADAPTER_ERROR. Stage 2 recorded 2 PASS, 0 FAIL, 2 NOT_APPLICABLE, 0 ADAPTER_ERROR. Numeric coverage only. GAUNTLET_NO_COGNITIVE_BENCHMARKS_MEASURED and GAUNTLET_MAJORITY_NOT_APPLICABLE apply.

Eight protocol tests passed. Restart at 24 through 38 matched the continuous full-state digest after excluding timing. Last and protected weights were cold reloaded. The pilot training runtime was pinned before the launcher, reporting and supplemental modules were added. Every training source matched the standalone notebook runtime. Smoke mode exercised both sizes, packaging and all supplemental labs. The short smoke models failed all 12 controlled CSV cases apiece. No claim of desktop competence follows. The three-seed full experiment, historical control pair, independent sealed confirmation and scientific completion remain pending.
