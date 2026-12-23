# Xavier 10 | Discovering contexts and learning continuous skills

[Protocol](PLAN.md) · [GPU results](local.json) · [Discovery sensitivity](overlap.json)

## Result

Across three independent runs on an RTX 4050 Laptop GPU, Xavier 10 discovered 12 contexts per run, learned six neural classifiers and reused them in six new contexts. It answered all 18,432 held-out binary questions with **93.10% accuracy**. All 27,648 repeated predictions on earlier test batches matched their first answers. These include repeated examples and preserve mistakes as well as correct answers.

Xavier 10 extends the trained Xavier 9.1 checkpoint. Xavier 8 arrived independently during development and is a separate architecture. The existing sensor core and the 24 named skills remain isolated from the new learning path. The new classifiers consume continuous 16-channel frames directly, with no Boolean hypothesis library, digit decoding, supplied context ID or specified cluster count.

## Learning protocol

Each seed generates four successive mixed batches, three hidden contexts per batch. Discovery uses 256 unlabeled frames per context. The synthetic contexts are Gaussian clouds around different orthogonal offsets of length 12. Within each context, three random projections of a continuous residual give u, v and w. The teacher labels whether u + 0.65vw is positive. The model has no access to the projections or formula. The last six contexts reuse the first six functions at new locations. This deliberately tests a setting where reuse is possible. The task remains binary, the examples are synthetic and labels are supplied for learning.

1. Estimate a group count from covariance eigenvalues above an estimated noise floor. Refine centers by clustering with six initializations. Re-examine unusually elongated groups for collinear mixtures. Route to the nearest center in the earliest matching wave, leaving previous decisions intact. Frames farther than 7.5 from every center receive -1.
2. For each new group, train a 6,386-parameter SiLU network on 384 examples with 30% random label corruption for 32 AdamW updates. If accuracy on 768 separately verified examples is below 95%, update a private copy for 48 steps on those verified examples. The model triggers the correction itself. An external source must supply trustworthy labels.
3. Accept a correction only if it gains more than one percentage point on 256 independent audit frames. All 36 candidates triggered and passed. Do not use the 512 final test frames per group for selection. The clean-only control starts from the same initialization and uses the same 48 verified updates without the noisy initial training.
4. Select a frozen prior classifier by verified performance and fit a 16-value input offset. To share, require at least 85% audit accuracy, at least 85% agreement with the selected local classifier and at most six percentage points of audit loss against it. Otherwise store a new classifier if it reaches 80% and space remains. Reject unsupported candidates. This consolidates at admission by discarding redundant private copies. Previously accepted classifiers are immutable.

| Test condition | Hits / 18,432 | Accuracy |
|---|---:|---:|
| Initial noisy training | 12,292 | 66.69% |
| Fresh training on verified examples alone | 17,075 | 92.64% |
| Selected local classifiers before sharing | 17,144 | 93.01% |
| Deployed after consolidation | 17,161 | 93.10% |

The 0.37 percentage point difference between corrected local classifiers and clean-only training is small. These exploratory runs cannot establish a reliable advantage over training from scratch on verified data. Most of the gain comes from access to clean examples.

## Retention and limits

- Six retained classifiers use 38,316 weights per run versus 76,632 for 12 separate classifiers. Twelve centers and twelve shifts add 384 floating-point values. The comparison concerns classifier storage only. Training requires temporary copies, optimizer state and a control model. The frozen backbone is unchanged.
- Capacity is 16 contexts and six distinct retained classifiers. When a new skill cannot safely share and the bank is full, it remains unanswered. There is no general solution here to unbounded learning, changing labels within an established context or new contexts fully inside an older acceptance region.
- All three runs reproduced 512 original sensor predictions and the original skill evidence logs. Reloading the final checkpoint reproduced all 24 original skill tables and all 6,144 final-run predictions. These checks do not guarantee retention on unseen inputs. Rejection controls produced zero answers on 1,536 distant frames and 768 midpoint probes.
- In [development](dev.json), a stricter direct sharing rule left four recurring groups unanswered. Different seeds and changes to both offset fitting and admission thresholds prevent attributing the improvement to one change. The [next version](before_split.json) served all groups on seeds 11021–11023. The final discovery change reused these seeds and preserved the aggregate results.
- The [initial neighborhood method](initial_overlap.json) merged all six clusters at smaller offsets. The final discovery-only stress test mixes six groups simultaneously. On five additional seeds 11106–11110, each offset yielded six distinct groups per seed. Majority-mapped routing hits were 15,360/15,360 at radii 12 and 7, 15,347/15,360 at 5 and 14,324/15,360 at 3. This measures clustering purity, not downstream classification. After the collinear split fix, discovery replay reproduced all main assignments, final centers and overlap rows.

## Reproduction

Run from the repository root with CUDA PyTorch, NumPy and the repository dependencies. The experiment expects the prior local Xavier 9.1 agent checkpoint. Weights stay outside Git.

~~~powershell
py -3.14 -B -m research.green.xavier10_trial ../Xavier91-final/Xavier91.pt ../Xavier10-repeat ../x10-repeat.json
py -3.14 -B -m research.green.xavier10_overlap ../x10-overlap.json
py -3.14 -B -m unittest tests.test_xavier10
~~~

~~~python
from research.green.xavier10 import Xavier10
agent = Xavier10.load("../Xavier10-final/Xavier10.pt", "cuda")
# For a float tensor of shape [N,16], agent.concepts.predict(frames) returns 0, 1 or -1.
# For fresh training start with Xavier10.upgrade("../Xavier91-final/Xavier91.pt", "cuda").
# ids = agent.concepts.discover(unlabeled_frames)
# for i in ids:
#     report = agent.concepts.learn(i, noisy_pair, verified_pair, audit_pair)
# Each pair is (frames, binary_labels) from a separate sample.
~~~

The saved agent is the last independent run, seed 11023. SHA-256 is a0c613e72f525ec6bb5acde0fc6efcfddc7a5101ccf818e6f6abc0a223203a6d.

Palantiri health checks, Gauntlet selfcheck and calibration passed. The concept network passed seven applicable Stage 0 checks. Before and after training and on the reloaded first classifier it passed four applicable checks each. Four Stage 2 checks were inapplicable. These are numeric interface checks on a classifier. The full agent has separate local evaluation and persistence tests. No sealed confirmation, real-world transfer test or large-scale backbone training was performed.
