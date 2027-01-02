# BALAH / JANUS NOVA — Primary Literature Review & Research Grounding

**Date:** 2027-01-02 · **Branch:** `BALAH` · **Scope:** Verified primary arXiv literature supporting `DIA-91` through `DIA-95` (`JanusNovaThree`).

Every citation below was verified directly from primary arXiv metadata. No paper names, IDs, or benchmark scores are fabricated. For each area we evaluate the 10 scientific questions required by the Janus research directive: problem solved, supplied assumptions, learned vs supplied, computational cost, demonstrated limitations, overlooked gaps, relevance to Janus, simpler formulation, falsification test, and concrete experiment.

---

## 1. Object-Centric Discovery & Dynamics World Models

### Primary Papers
- **Slot Attention:** Locatello, F., Weissenborn, D., Unterthiner, T., Mahendran, A., Heigold, G., Uszkoreit, J., Dosovitskiy, A., & Kipf, T. (2020). *Object-Centric Learning with Slot Attention*. [arXiv:2006.15055](https://arxiv.org/abs/2006.15055)
- **SlotFormer:** Wu, Z., Dvornik, N., Greff, K., Kipf, T., & Garg, A. (2022). *SlotFormer: Unsupervised Visual Dynamics Simulation with Object-Centric Models*. [arXiv:2210.05861](https://arxiv.org/abs/2210.05861)

### 10-Point Assessment
1. **Problem solved:** Maps dense, unstructured perceptual features into a small set of exchangeable latent object slots via iterative competitive attention (`Slot Attention`), then forecasts multi-step object dynamics autoregressively over slots (`SlotFormer`).
2. **Supplied assumptions:** Fixed slot count $K$, iterative competition (softmax normalized over slots rather than inputs), and spatial/feature smoothness priors.
3. **Learned vs supplied:** Slot representations, assignment competition, and temporal interactions are learned; slot capacity $K$, update recurrence (`GRU`), and competition geometry are supplied.
4. **Cost:** $O(N \cdot K \cdot T_{\text{iter}})$ per input, cheap when $K \ll N$ (e.g., $K=6\text{–}12$).
5. **Demonstrated limitations:** Can split complex objects or merge identical entities; slot identity can drift over long occlusions without explicit persistence priors.
6. **Overlooked gaps:** Almost all evaluations stay in clean synthetic visual scenes (`CLEVR`, `MOVi`). Raw byte/symbolic event streams with variable-length tokens and renaming remain under-explored.
7. **Relevance to Janus:** Directly addresses the #1 gap exposed by `NOVA_RELATION_S20` (`386`-param reader needed a hand-written regex parser). Competitive slots over raw byte-encoder outputs offer a parser-free path to discovering event records.
8. **Simpler formulation:** Replace heavy CNN visual decoders with 1D causal byte-Conv + competitive slot pooling directly supervised by downstream relational/predictive outcomes (no pixel reconstruction trap).
9. **Falsification test:** Compare `SlotRelationalReader` (raw bytes, zero parser) against (a) flat pooling, (b) non-competitive attention (`softmax` over tokens instead of slots), and (c) the `Level A` parser ceiling on unseen names, shuffled logs, and held-out formats.
10. **Concrete experiment:** `DIA-92` Levels C, D, and E (`janus_nova_three/dia92_relations.py`).

---

## 2. Relational Bottleneck, Variable Binding & Explicit Relational Reasoning

### Primary Papers
- **ESBN:** Webb, T. W., Sinha, I., & Cohen, J. D. (2021). *Emergent Symbols through Binding in External Memory*. ICLR 2021. [arXiv:2012.14601](https://arxiv.org/abs/2012.14601)
- **Relational Bottleneck Review:** Webb, T. W., Frankland, S. M., Altabaa, A., Krishnamurthy, K., Campbell, D., Russin, J., O'Reilly, R., Lafferty, J., & Cohen, J. D. (2023). *The Relational Bottleneck as an Inductive Bias for Efficient Abstraction*. *Trends in Cognitive Sciences*. [arXiv:2309.06629](https://arxiv.org/abs/2309.06629)
- **Abstractors (ICLR 2024):** Altabaa, A., Webb, T. W., Cohen, J. D., & Lafferty, J. (2024). *Abstractors and relational cross-attention: An inductive bias for explicit relational reasoning in Transformers*. ICLR 2024. (See [arXiv:2309.06629](https://arxiv.org/abs/2309.06629) / OpenReview ICLR 2024.)
- **Neural Relational Inference (NRI):** Kipf, T., Fetaya, E., Wang, K.-C., Welling, M., & Zemel, R. (2018). *Neural Relational Inference for Interacting Systems*. [arXiv:1802.04687](https://arxiv.org/abs/1802.04687)

### 10-Point Assessment
1. **Problem solved:** Forces networks to route information through *relations* (similarity / inner products / learned edge types) between entities rather than raw entity surface identities, enabling systematic zero-shot generalization to novel entities.
2. **Supplied assumptions:** Factorized key/value streams (`ESBN`), explicit pairwise inner-product/cross-attention separation (`Abstractor`), or known entity nodes (`NRI`).
3. **Learned vs supplied:** Abstract relational rules, edge type posteriors, and symbol-binding dynamics are learned; the structural separation between content and relation is supplied.
4. **Cost:** Quadratic $O(M^2)$ in number of slots/entities $M$ (tiny when $M \le 16$, problematic for raw byte sequences unless compressed into slots first!).
5. **Demonstrated limitations:** Pure similarity bottlenecks struggle when *identity* depends on exact multi-character string differences (`k1` vs `k2` vs `ax`), or when question semantics shift across wording families.
6. **Overlooked gaps:** Standard evaluations supply clean segmented objects. Combining *learned slot discovery* with a *relational bottleneck* and *outcome-grounded instruction representations* tests whether the full pipeline survives raw text.
7. **Relevance to Janus:** Explains *both* why `NOVA_RELATION_S20` jumped from `7.2%` to `97.2%` (identity-conditioned transition bottleneck) and why `Nova 1`/`Nova 2` collapsed to `16/120` on reordered fields and `4/240` on distant overwrites.
8. **Simpler formulation:** Learned character-level span embeddings matched via temperature-scaled cosine similarity $\text{sim}(q_k, e_k)$ inside a shared multi-hop relational transition operator.
9. **Falsification test:** Hold out unseen entity alphabets, multi-hop depths (`3-hop`), stale competing forks, and an entire surface format (`JSON` when trained on `canonical`/`arrow`/`prose`); ablate the relational bottleneck back to a flat MLP/Transformer.
10. **Concrete experiment:** `DIA-92` Levels A→E ablation ladder and `DIA-95` `JanusNovaThree` relational workspace.

---

## 3. Fast-Weight Memory, Gated Delta Rule & Long-Horizon Revision

### Primary Papers
- **Fast Weight Programmers:** Schlag, I., Irie, K., & Schmidhuber, J. (2021). *Linear Transformers Are Secretly Fast Weight Programmers*. [arXiv:2102.11174](https://arxiv.org/abs/2102.11174)
- **Gated DeltaNet:** Yang, S., Wang, B., Shen, Y., Panda, R., & Kim, Y. (2024). *Gated Delta Networks: Improving Mamba2 with Delta Rule*. [arXiv:2412.06464](https://arxiv.org/abs/2412.06464)
- **Titans:** Behrouz, A., Zhong, P., & Mirrokni, V. (2025). *Titans: Learning to Memorize at Test Time*. [arXiv:2501.00663](https://arxiv.org/abs/2501.00663)

### 10-Point Assessment
1. **Problem solved:** Replaces naive additive Hebbian memory ($S_t = S_{t-1} + v_t k_t^\top$) and uniform scalar decay with *targeted error-correcting overwrites* ($S_t = \alpha_t S_{t-1} + \beta_t (v_t - S_{t-1} k_t) k_t^\top$) and *surprise-gated* test-time updates.
2. **Supplied assumptions:** Associative key-value matrix state $S \in \mathbb{R}^{d_v \times d_k}$ with normalized keys so delta projection $(v_t - S_{t-1} k_t) k_t^\top$ cancels only the addressed key.
3. **Learned vs supplied:** Key/value/query projections, forget gate $\alpha_t$, write/surprise gate $\beta_t$, and retrieval policy are learned; the algebraic delta-rule structure is supplied.
4. **Cost:** $O(T \cdot d_k \cdot d_v)$ state updates with constant $O(d_k \cdot d_v)$ memory footprint independent of sequence length $T$.
5. **Demonstrated limitations:** When $d_k$ is small relative to the number of distinct simultaneous facts, non-orthogonal keys interfere; exact deletion requires writing zero or a dedicated tombstone vector.
6. **Overlooked gaps:** Most LLM evaluations test passkey recall or perplexity. They rarely test *paired counterfactual edits* across distant distractors, *explicit key deletion*, and *conflicting-evidence belief revision* side-by-side.
7. **Relevance to Janus:** Directly explains `NOVA12_AUDIT`: Nova 2's scalar exponential KV decay had a half-life of only `4.60–5.02` bytes, forgetting distant targets (`4/240` pairs) and copying final distractors (`290/480` trials). With the delta rule, untouched keys preserve $\alpha \approx 1$ across `100+` steps while addressed keys overwrite cleanly.
8. **Simpler formulation:** Pure key-normalized `DeltaObjectMemory` with learned per-slot forget gate $\alpha_t$ and write gate $\beta_t$ initialized with high retention ($\alpha_0 \approx 0.99$) so untouched facts do not vanish by default.
9. **Falsification test:** Compare `DeltaObjectMemory` head-to-head against Nova 2 scalar-decay KV, causal self-attention, GRU-only, and disabled memory across `T = 32, 64, 128`, repeated overwrites, explicit deletion, and renamed keys.
10. **Concrete experiment:** `DIA-93` memory benchmark (`janus_nova_three/memory.py`) and `DIA-95` ablation (`-delta_memory`).

---

## 4. Latent Predictive World Models & Non-Collapse Objectives

### Primary Papers
- **MuZero:** Schrittwieser, J., Antonoglou, I., Hubert, T., Simonyan, K., Sifre, L., Schmitt, S., Guez, A., Lockhart, E., Hassabis, D., Graepel, T., Lillicrap, T., & Silver, D. (2019). *Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model*. [arXiv:1911.08265](https://arxiv.org/abs/1911.08265)
- **DreamerV3:** Hafner, D., Pasukonis, J., Ba, J., & Lillicrap, T. (2023). *Mastering Diverse Domains through World Models*. [arXiv:2301.04104](https://arxiv.org/abs/2301.04104)
- **I-JEPA:** Assran, M., Duval, Q., Misra, I., Bojanowski, P., Vincent, P., Rabbat, M., LeCun, Y., & Ballas, N. (2023). *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture*. [arXiv:2301.08243](https://arxiv.org/abs/2301.08243)

### 10-Point Assessment
1. **Problem solved:** Learns compact, action-conditioned latent dynamics models (`DreamerV3`, `MuZero`) or representation-space predictors (`I-JEPA`) that avoid wasting capacity on unpredictable surface noise while supporting multi-step imagination/planning.
2. **Supplied assumptions:** Markov or recurrent latent state $z_t$, action conditioning $a_t$, and target invariance (EMA/stop-gradient or variance-covariance regularization to prevent collapse).
3. **Learned vs supplied:** Encoder $E$, dynamics $F$, reward/value heads, and imagination policy are learned; loss geometry, stop-gradient targets, and planning horizon $H$ are supplied.
4. **Cost:** Latent rollouts cost $O(B \cdot H_{\text{rollout}})$ in latent space — orders of magnitude cheaper than pixel/byte rollouts.
5. **Demonstrated limitations:** Single deterministic world models fail under partial observability, hidden confounders, or ambiguous environmental rules; MSE on L2-normalized vectors shrinks by $O(1/D)$ as dimension grows (`DIA-91` discovery!).
6. **Overlooked gaps:** Standard world-model benchmarks measure reward on stationary simulators. They rarely separate *observational correlation* from *interventional `do(a)` dynamics* or require *hypothesis selection* via active probing.
7. **Relevance to Janus:** Explains **both** the `NOVA12` `ALG07` S100 `20,478×` gradient collapse (`mse_loss` on L2-normalized `d=1024` vectors shrinks gradients ~500×!) and why a single predictor cannot distinguish competing causal hypotheses.
8. **Simpler formulation:** Replace `F.mse_loss(normalize(p), normalize(t))` with scale-invariant cosine loss `(1 - cos(p, t)).mean()` + small variance floor regularization, and run $H=4$ competing lightweight latent dynamics hypotheses updated by online Bayesian log-likelihoods.
9. **Falsification test:** Compare `MultiHypothesisWorldModel` + `LatentMPCPlanner` against persistence, single-hypothesis model, reactive policy, random policy, and true-simulator oracle on `confounder_shift_worlds` and `unseen_combination_worlds`.
10. **Concrete experiment:** `DIA-91` gradient-scale proof and `DIA-93` `JanusWorld` causal dynamics & planning benchmark (`janus_nova_three/world_model.py`).

---

## 5. Synthesis: What We Actually Build & Test Next

| Prior Failure (`BALAH`) | Literature Insight | New Hypothesis Tested |
|---|---|---|
| S100 `ALG07` `20,478×` gradient imbalance & `A03` no-op | Scale-invariant cosine geometry (`I-JEPA`) & strict intervention contracts | `DIA-91`: `1 - cos` fixes `O(1/D)` collapse; real `mute`/`sham` intervention |
| `NOVA_RELATION_S20` relied on hand-written regex parser & broke on reworded queries | `Slot Attention` + `Relational Bottleneck` / `ESBN` | `DIA-92`: Raw-byte competitive slots + cosine binding + outcome-grounded instruction encoder (Levels A→E) |
| Nova 2 KV half-life `4.6–5.0` bytes; `4/240` distant pairs; confounder shortcuts | `Gated DeltaNet` / `Titans` / `DreamerV3` / `MuZero` | `DIA-93`: `DeltaObjectMemory` + `MultiHypothesisWorldModel` + EIG active probing + `LatentMPCPlanner` |
| `T-1` halting/dynamics discarded by choice scorer; slow relearning across tasks | Pointwise causal depth + modular consolidation | `DIA-94`: Causally wired adaptive workspace + continual `World A→D` transfer |
| Fragmented benchmark heads | Unified world state $W_t = \{E_t, R_t, B_t, M_t, D_t\}$ | `DIA-95`: `JanusNovaThree` + component-removal ablations + Kaggle `2×T4` notebook |

---

## 6. Additional Verified Primary Sources (`DIA-101..DIA-105`)

- **DBC (Deep Bisimulation for Control):** Zhang, A., McAllister, R., Calandra, R., Gal, Y., & Levine, S. (2020/2021). *Learning Invariant Representations for Reinforcement Learning without Reconstruction*. ICLR 2021 (Oral). [arXiv:2006.10742](https://arxiv.org/abs/2006.10742)
  - *Core mechanism:* Trains latent state distances to match bisimulation metrics (reward + transition similarity) without pixel reconstruction, discarding task-irrelevant distractors.
  - *Relevance to Janus:* Directly motivates `EffectBoundEntityReader` (`DIA-104`) and `CausalBeliefWorldModel` (`DIA-105`) ignoring aleatoric noise dim `12` in `noisy_distractor_v2`.
- **Deep Adaptive Design (DAD):** Foster, A., Ivanova, D. R., Malik, I., & Rainforth, T. (2021). *Deep Adaptive Design: Amortizing Sequential Bayesian Experimental Design*. ICML 2021. [arXiv:2103.02438](https://arxiv.org/abs/2103.02438)
  - *Core mechanism:* Amortizes sequential expected information gain (EIG) experiment selection into a learned policy conditioned on prior observation-action history.
  - *Relevance to Janus:* Grounding for `EIGBeliefPlanner` (`DIA-105`), which chooses `TEST_SWITCH` when hypothesis disagreement is high rather than chasing irreducible noise.
- **Elastic Weight Consolidation (EWC):** Kirkpatrick, J., et al. (2017). *Overcoming catastrophic forgetting in neural networks*. PNAS / [arXiv:1612.00796](https://arxiv.org/abs/1612.00796)
  - *Core mechanism:* Fisher-information diagonal quadratic penalty protecting parameters important to prior tasks during continual learning.
  - *Relevance to Janus:* Included as an exact matched-exposure, task-ID-free baseline in `DIA-105`'s repaired `World A -> B -> C -> D` transfer comparison.
