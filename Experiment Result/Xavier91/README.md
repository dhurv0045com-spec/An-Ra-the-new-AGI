# Xavier 9.1 | Learning new binary skills and monitoring mistakes

[Plan](PLAN.md) · [Local results](local.json) · [Initial confidence policy](coarse.json)

## What the experiment established

On an RTX 4050 Laptop GPU, Xavier 9.1 learned 24 distinct named predicates sequentially from externally verified labels. All 3,072 withheld state labels were correct for both active and random teaching. Active requests used 526 labels versus 776 for random requests, a 32.2% reduction. Both totals include eight fresh checks per skill. All 276 comparisons of earlier tables after subsequent additions were identical across all 256 states. All 24 tables survived reload. The original core returned identical state predictions on 512 stress frames before learning, after learning and after reload.

This is bounded continual learning. The frozen Xavier 9 core supplies four digit distributions. A separate learner considers 12,506 unique Boolean functions of at most three of the eight state bits. Each task has a supplied name, a random pool of 128 verified states available for requests and a disjoint 128-state test set. Its hidden mapping and relevant bits are unknown to the learner. It asks for the state closest to a 50/50 vote among remaining rules. Once only one rule remains, eight previously unused examples must agree. A contradiction suspends that skill pending adjudication. The learner trusts the supplied evidence. Corrupted teaching data may require rebuilding a skill from clean evidence. This version does not infer task names or learn arbitrary functions.

The bank holds 32 names including pending tasks. At capacity it refuses new tasks without overwriting prior skills. An unsupported four-bit parity test triggered conflict. A reduced-capacity test exercised refusal. Neither finite samples nor eight checks guarantee correctness outside the assumed class. Protection applies to stored skills. Changes to sensors or optional neural updates can still change raw-input behavior.

## Metacognition on noisy observations

The agent calculates a skill probability over all 256 states using the product of neural digit distributions. It lowers confidence according to observed mistakes in the same task and confidence range. It answers above a 0.95 trust threshold, requests evidence when allowed and otherwise abstains. This is a decision heuristic. The threshold is not a statistical guarantee.

The initial ten equal-width buckets rejected all dropout cases. After inspecting development results I narrowed the highest confidence buckets. The following fresh tests use only skill-0, a separate 1,024-example graded prefix per regime and 1,024 later examples for scoring. The prefix is extra supervision excluded from teaching totals. The sensor calibrator can adapt on past frames. No test labels update reliability. Each cell below gives mistakes divided by answers. Unanswered cases count as abstentions.

| Fresh regime with sensor adaptation | Always answer | Confidence only | Feedback | Feedback coverage |
|---|---:|---:|---:|---:|
| Moderate | 1/1024 | 0/1019 | 0/1019 | 99.5% |
| Stress | 21/1024 | 13/994 | 6/867 | 84.7% |
| Channel dropout | 126/1024 | 94/953 | 6/274 | 26.8% |
| Reversed polarity | 1/1024 | 0/1021 | 0/994 | 97.1% |

Dropout remains costly. With sensor adaptation disabled and reversed polarity, feedback abstained on all 1,024 cases. Adaptation restored coverage. Confidence alone gave better coverage at zero errors on adapted polarity. Next compare evidence costs and error rates at matched coverage, vary task families, and test delayed and unreliable feedback.

## Use and verification

~~~powershell
py -3.14 -B -m research.green.xavier91_trial ../Xavier9-local/Xavier9.pt ../Xavier91-repeat ../x91-results.json
py -3.14 -B -m unittest tests.test_xavier91
~~~

~~~python
from research.green.xavier91 import Xavier91
agent = Xavier91.load("../Xavier91-final/Xavier91.pt", "cuda")
# For a new task, repeat until ready or the pool is exhausted.
state = agent.skills.request("new", range(256))
# agent.skills.teach("new", state, externally_verified_binary_label)
# decision = agent.assess("skill-0", frame, allow_query=True)
# agent.skills.reflect("skill-0", decision["score"], externally_checked_correctness)
~~~

Use skill_stream for causal sensor adaptation, or assess for a single reading with the current calibration. A query is a decision returned to the caller. It does not contact anyone. For a suspended skill use recheck with an independently verified label for the disputed state. The saved agent includes the 24 skills and resets benchmark-specific feedback counts. Feedback is persisted by subsequent saves. The agent inherits Xavier 9's limitations on transient planning and online optimizer state.

Palantiri health checks and Gauntlet controls passed. The frozen numeric core passed seven applicable preflight checks and four applicable checks before, after and on cold reload. Stage 2 had four inapplicable checks. The Gauntlet handoff tests only the core. Skill learning and agent persistence have separate tests. No neural retraining, sealed confirmation or broad intelligence claim. The initial coarse run used the same development seeds. The final regression suite passed 92 tests.

Checkpoint SHA-256 is 02901f6d442467711175910f5420b9003b17d06a1f40c487a92d806a93f6e911. Weights stay outside Git.
