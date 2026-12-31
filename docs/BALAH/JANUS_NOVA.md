# Janus Nova | The missing switch

**BALAH, DIA-56 to DIA-63 · 30 December 2026 · Working development model · Scaling on hold**

In DIA-55 the right explanation was missing from every list of proposed answers on one family. This time Nova can write a rule. It can also go back to the machine, change one part of a test, and use the result to challenge what it wrote.

Run the included demo and watch what happens. There are 16 switches. Nova gets 48 examples, can ask 12 questions, then gets 16 new labels to judge its proposed change. The original rule gets eight audit examples wrong. Its replacement gets none wrong and solves 128 fresh inputs. This is a reproducible illustration on one simulated device. The full screen is below.

## What we actually have

The model generates and executes small binary decision programs. Its neural network infers which inputs matter. Software supplies conditional splitting, a limited program language, the search algorithm and the right to ask questions. Nova can learn unfamiliar input-output mappings, reuse prior programs, compare challengers and serialize the result. It has no general language training, unrestricted code generation or autonomous weight rewriting. It has no demonstrated claim to AGI.

The central result is a distinction between **more capacity** and **better evidence**. A 96-weight addition exposing interactions of three variables produced a large improvement on a blind spot. Adding about 20,000 weights of depth alone did not reliably help. The three-way computation is hand-designed and costs more than the weight count suggests.

## The full system | DIA-63

Across 176 tasks in 11 families, each model faced the same 64 previously unobserved inputs per task. All 11,264 predictions count, including those flagged as uncertain. Exact means every one of those 64 answers was right. It does not establish equality across an entire input space.

| Policy | Labels per task | Correct bits | Perfect tasks |
|---|---:|---:|---:|
| Small network and generated program, initial | 48 | 76.15% | 48 |
| Same model with 24 extra random examples | 72 | 82.78% | 77 |
| Active symbolic agent | 72 | 88.33% | **106** |
| Nova demo, 57,169 weights | 72 | 89.76% | 97 |
| Nova interaction model, 10,081 weights | 72 | **90.00%** | 102 |

The active agents spent 12 questions on discovery and 12 on an independent decision to keep or discard the revision. The demo accepted 69 revisions. That is a count of choices, not a count of proven improvements. The demo led the equal-label random control by 6.99 percentage points, with a paired task bootstrap interval of +4.07 to +10.02. The lead over the active symbolic procedure was 1.44 points, with an interval of −0.19 to +3.07. The symbolic agent solved more whole tasks. **Keep both.** Active agents also spend more computation than one passive fit. Repeated draws from related families limit these intervals.

### Where it still breaks

| Selected family | Demo | Active symbolic | Random 72 |
|---|---:|---:|---:|
| Three-input parity | 100.00% | 99.41% | 56.54% |
| Four-input parity | 96.48% | 96.48% | 52.25% |
| Nested branching | 82.52% | 81.84% | 76.66% |
| Majority of three differences | 76.86% | 71.00% | 75.59% |
| Repeated input with 15% noise | 85.84% | 77.54% | 92.68% |
| Repeated input with 30% noise | 58.11% | 52.05% | 65.72% |
| Repeated input at width 32 | 95.51% | 98.54% | 97.66% |

The surprise is the reversal under noise. If two rows differ in one switch and give different answers, it is tempting to declare that switch important. A bad label can produce exactly the same evidence. The random baseline remains valuable.

## How the five capabilities work

1. **Discovery.** Given binary examples X and y, map each input column to 14 statistics of marginal and pair interactions. A shared neural block mixes each column with the mean over columns. The resulting logits z give relevance weights w = sigmoid(z). A direct prediction averages observed labels using softmax of 2.5 times a weighted signed match between each query and example. Training combines binary cross entropy on simulator-supplied relevance masks and on query answers. Those masks never enter the evaluation interface. The training generator supplies an inductive bias.
2. **Generation and composition.** Select each next wire by minimizing conditional empirical label entropy in bits minus 1.5 times its clipped neural logit. Keep the best prefix under a code-length penalty for support and occupied cells. A k-wire rule uses at most 2^k entries. In a cell with c positives out of n examples, predict (c + 0.5)/(n + 1). Empty cells borrow from nearby occupied cells. Emit nested conditionals, or use learned program outputs as input variables for another rule. A joint output is a collection of separate heads. There is no constraint that their outputs form a permutation.
3. **Context.** Score up to four stored programs on the last 12 observations, every fourth observation. Recent errors can trigger recall, a shorter history or a fresh fit. Keep at most 48 examples. Choices use recent outcomes without a task index. This is a bounded, hand-designed detector. Old rules can still be evicted.
4. **Metacognition.** Search for conflicting labels inside one predicted cell. Bisect the differing coordinates until a candidate cause is isolated, or the budget is spent. Otherwise explore a high-entropy cell. Flag a prediction when min(p, 1−p) exceeds the cost of a check. At 0.18, the demo answered 8,434 of 11,264 without flagging them and made 205 errors among those answers. The Brier score on all answers was 0.07145. Flags are recommendations. A flag alone provides no new evidence.
5. **Evolution.** Refit once without forced wires on the same examples. Compare fits by summing −log2((m−0.5)/n) over observations, where m counts matching labels in the cell including the observation itself. Then require two fewer errors on a fresh audit before replacing a program. Feature choice already saw the fitting examples, so leave-one-out scoring is heuristic. The final audit is separate. The change is to a finite program bank. Neural weights remain fixed during deployment.

## Experiment ledger

| DIA | Evidence | Decision |
|---|---|---|
| 56 | On 192 tasks with 48 examples, naive Bayes scored 64.32%, five-neighbor voting 68.60%, symbolic induction 79.77%, direct small network 80.64–81.82% and the small hybrid 80.75–82.19%. Shuffled labels gave 52.17%. | Keep the direct and symbolic controls. |
| 57 | With 600 matched updates, the 57,169-weight system beat 9,985 weights by 1.44 and 0.60 points across seeds. One noise panel fell 2.08 points. The 100-step larger model also beat the 600-step smaller one on average, but their training exposures differ. | No blanket scaling claim. |
| 58 | Twelve active questions gave 93.32% versus 87.03% random. Symbolic active reached 93.96%. Early stop spent 745 of 2,304 possible questions and scored 90.89%. In the copied-input test, random and active interventions both reached 100%. | Use interventions when allowed. No unique causal advantage on this test. |
| 59 | In 24 unmarked streams with three XOR contexts and returns, four slots got 630/960 early return predictions correct versus 463/960 with one slot. Both scored 4,261/5,190 on first visits. Full streams were 6,979/8,262 versus 6,691/8,262. Restart at observation 173 matched uninterrupted replay. | Retain bounded recall for this regime. Test gradual drift and eviction next. |
| 60 | Reusing three separately taught primitives solved 1,536/1,536 predictions versus 1,324 direct and 816 with shuffled intermediate examples. The experiment supplied the relevant primitives and 192 auxiliary labels per task. The initial revision guard improved 69 tasks and hurt zero versus the initial fit, but solved 121 perfectly versus 144 with unconditional revision. | Investigate independent skill selection. Do not credit extra supervision to architecture. |
| 60B | Fresh 288-task replication. Repair raised 15%-noise accuracy from 58.06% to 85.01%. Clean-family mean dropped 0.40 points. Nested rules lost 2.78. At 30% noise, random questions still led 60.89% to 57.47%. | Keep the repair as experimental. Reject unconditional trust in a single witness. |
| 61 | Two training seeds crossed extra depth with third-order interactions on 256 tasks. The small interaction arm raised parity from 55.86% to 94.39% and 52.98% to 94.58%. On one repeated-input panel it lost 2.44 points. Pure depth changed overall accuracy by +0.09 and −0.45 points. | Keep the representation experiment. Depth failed the prespecified test. |
| 62 | On 352 tasks, an interaction challenger with a 16-label audit beat the 48-label parent by 5.17 and 5.66 points. Against a parent fitting all 64 examples the leads were only 0.15 and 0.81 points, both uncertain. Protected depth plus interactions trailed protected interactions by 0.49 and 0.18 points. | Keep the parent available. The fallback cannot guarantee monotonic improvement. |
| 63 | Two new seeds, 176 tasks and five arms, repeated run with identical metrics. All active programs independently re-executed and input disjointness checked. | Candidate for integration experiments only. |

## Scaling and cost

Four original fits used 600 updates of 32 histories. Eight continuation fits used 300 additional updates each. Fresh test inputs were disjoint from public rows and purchases within each task. Test seeds were independent of training. Familiar families can share functions with training. The stronger transfer panels hold out operation structures, rather than claiming lifelong novelty for each sampled truth table.

A new block computes h + L(h) − R(h), with the difference taken first. Initially L and R are identical but separately trainable. Their difference starts exactly zero and gradients have opposite signs. Original weights are copied to a new model, leaving the parent unchanged. This guarantees initial equality on the tested path only. Training can later make the child worse.

| Configuration | Weights | FP32 weight bytes | Local status |
|---|---:|---:|---|
| 20M | 19,724,929 | 78,899,716 | CPU forward only |
| 20M plus 15 twin blocks and interaction projection | 49,352,993 | 197,411,972 | CPU forward, zero initial difference |
| Independent 50M | 49,921,249 | 199,684,996 | CPU forward only |

For n examples, d input bits, width w and L blocks, the base representation costs O(nd²) work and O(nd + d²) memory per task. Neural blocks cost about 8Ldw² dense multiply-accumulates per forward, excluding biases and normalization. The optional third-order statistics cost O(nd³) work and O(nd² + d³) temporary storage. They summarize triples without enumerating all functions. This is expensive for large d. For k selected inputs the program uses O(2^k) cells, default k ≤ 6 and hard limit 10. The active pair search can use O(n²d) transient space and may repeatedly re-fit. Stored context costs O(window × d + slots × 2^k). Optimizer, gradient and activation memory are additional. Step budgets approximate neural work. They do not match end-to-end FLOPs or wall time.

## Architecture evidence and limits

Xavier 18's local report found little benefit for the shared backbone over a compact predictor paired with the same explicit inference. Its eight-bit word metric is incompatible with the scalar accuracies here. The [Hexcore runtime](https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI/commit/840aa280) motivated cold load and separate hardware measurements. [Elendril V10](https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI/blob/1f771785/Experiment%20Result/V10/V10_FINAL_REPORT.md) motivated paired controls. [Hitchhiker Y11](https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI/blob/765e6cb1/Experiment%20Result/Avendi-V8-Y11/owner-run/RESULTS.md) motivated separating direct prediction from execution and extra calls.

Research influences include [Deep Sets](https://arxiv.org/abs/1703.06114) for permutation symmetry, [DreamCoder](https://arxiv.org/abs/2006.08381) for program reuse, [Bayesian online changepoint detection](https://arxiv.org/abs/0710.3742) for the context problem and [Net2Net](https://arxiv.org/abs/1511.05641) for function-preserving growth. Nova uses a threshold detector and a paired residual construction. It inherits no published performance guarantee.

The causal test breaks a known observational alias by intervening on inputs. It does not discover arbitrary hidden causal graphs. Supervised support masks, engineered moment features, a fixed decision language, explicit teaching feedback and a small synthetic universe remain substantial constraints. Next test novel operators, continuous inputs, incomplete interventions, teachers that copy earlier errors, and interference from irrelevant skills before scaling.

## Xavier integration

Start as a shadow predictor. Pass only public demonstrations and legal queries into generate. Use one column per output bit and compare joint word accuracy, not average bit accuracy. For intervention-capable tasks use Agent.discover with a budget-limited callback and independent post-proposal audit. Use Agent.observe on truly sequential feedback and store Agent.state separately from weights. Use compose for verified prior skills and challenge for optional replacement. Keep Xavier 18's current solver, a symbolic-only Nova and an equal-label passive baseline. Log labels, candidate fits, latency, memory and abstentions. Never expose task family, simulator noise, source identity or the final labels to proposal generation. Xavier weights were not modified.

## Verification and known failures

The local run used the BALAH working tree on 19087b2f with Palantiri Level 10 and GAUNTLET v4 / IVIL v3. All boot gates passed. Each final fit passed eight applicable stage-0 checks, four stage-1 checks and a separate IVIL stream causality test. A01 was inapplicable to the non-token output and L02 lacked a weight hook. Ten stage-1 tests were inapplicable to the numeric interface. Both stage-2 campaigns passed two checks with two inapplicable. These are engineering checks. The data fixture is an independent XOR sanity check. The research tasks use custom scoring. No sealed confirmation, GPU training measurement or certified campaign bundle exists.

The initial shape broadcast and a missing output directory were corrected before fitting. A first adapter failed serial versus batch parity and was replaced with fixed-size padded reads. The initial growth design had zero hidden gradients and failed A02 before training. An added projection changed checkpoint ordering and failed digest verification. The corrected builder uses identical registration order and passed cold reload. Failed runs remain outside Git in the sibling Nova56-20261230 directory. Checkpoint parity compares the next loss and resulting model digest at an early step. Long-horizon optimizer equivalence after arbitrary interruptions remains unverified.

Palantiri feedback: add native support for charged adaptive interactions and replay of program memories. GAUNTLET feedback: a scalar adapter cannot measure program execution or general reasoning. Keep A01 separate from the temporal no-future-answer test. This report is a development screen only.
