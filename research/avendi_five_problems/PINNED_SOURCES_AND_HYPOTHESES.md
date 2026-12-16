# Avendi Five-Problem Investigation: Pinned Sources, Environment Audit & Falsifiable Hypotheses

- **Session Start (UTC):** `2026-12-12T21:50:49Z`
- **Workspace:** `/app/applet` (outputs stored under `/research/avendi_five_problems/`)
- **Environment:** `python3` (stdlib only), `node`, `git`, `curl` available. **Absent / Blocked Binaries:** `torch` (NO), `numpy` (NO), `scipy` (NO), `sklearn` (NO), `lean` / `lake` (NO). No GPU training, no paid LLM API calls, no sealed-panel tuning, no edits to owner weights/notebooks.

## 1. Pinned Repository Heads & Artifact Digests

| Repository / Artifact | Branch / Commit / File | Pinned SHA / Digest |
|---|---|---|
| `dhurv0045com-spec/An-Ra-the-new-AGI` | `anra-hexcore` | `18fde73d7e1d9d9263910d0a7515153f886a915e` |
| `dhurv0045com-spec/An-Ra-the-new-AGI` | `neon/hexcore-grand-discovery` | `addfab968c35c5f73923fd9e8c33b524e0281646` |
| `dhurv0045com-spec/An-Ra-the-new-AGI` | `Elendril` | `19a3e693af6a6560e8634006ba8bd9f95757cfdc` |
| `dhurv0045com-spec/An-Ra-the-new-AGI` | `hitchhiker` | `41de50d218a7dfe771e2c6bf8af0f07eb792a5ec` |
| `dhurv0045com-spec/An-Ra-the-new-AGI` | `palantiri` | `386c26feab072d0cf6aa8b6439d01f54533f585d` |
| `dhurv0045com-spec/An-Ra-the-new-AGI` | `main` | `b620f1c2d084b0db5fa0d24196949f88c92edc1e` |
| Y8 Owner Report (fetched in `/tmp/chk_hitchhiker`) | Commit | `722881066bf1dac582985f8b9951bdb23edbc92d` |
| Y8 Owner Archive (external Kaggle ZIP, not in git) | `AVENDI_Y8_FULL.zip` | `49a33ecb6c50d69a7d6599dcd98cb0de8914636eebad80e6217d6cd4953dabdc` |
| A13 Frozen Retest (fetched in `/tmp/chk_Elendril`) | Commit | `c2317a1793e34b21238983b0c2f3965e3ac70a13` |
| `xiaowu0162/LongMemEval` | `main` | `9e0b455f4ef0e2ab8f2e582289761153549043fc` |
| `LongMemEval` Cleaned Short Dataset | `longmemeval_s_cleaned.json` (`500` Qs) | `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442` |
| `arcprize/ARC-AGI-2` | `main` (`1000` train / `120` eval) | `f3283f727488ad98fe575ea6a5ac981e4a188e49` |

## 2. Falsifiable Hypotheses & Smallest Runnable Discriminating Tests

### Problem 1 — Scaling Failure in a Structured Reasoning Executor (Y8)
- **Hypothesis (H1):** The `192/192` -> `6/192` collapse of the wide `AvendiY7Executor` under matched equal-exposure AdamW is caused primarily by **width-dependent AdamW bilinear logit shock** ($\Delta s = \Theta(\eta d^{3/2})$ for unnormalized embeddings + bilinear $q^\top k / \sqrt{d}$), which corrupts edge rankings during training and is then amplified by multi-hop soft-state transport and rollout error accumulation. Post-hoc cosine scoring or positive temperature scaling alone cannot restore `192/192` because edge rankings are already broken, though positive temperature scaling (while preserving single-hop argmax identically!) measurably alters multi-hop rollouts exclusively via soft-state transport sharpness.
- **Smallest Discriminating Test:**
  1. Independently audit Y8's saved `METRICS.json` + `FOLLOWUP.json` + Y8B `RESULTS.md`/`FROZEN_MEMORY.json` (while explicitly marking direct `.pt` checkpoint replay `blocked` due to absent `torch` + unattached `AVENDI_Y8_FULL.zip`).
  2. Build an exact pure-Python mathematical replica of `AvendiY7Executor` (exact `emb`, `q_proj`, `k_proj`, bilinear $q^\top k / \sqrt{d}$, softmax, soft-state transport $p_{t+1} = a^\top V$, AdamW) comparing small ($d=16$) vs wide ($d=128$) under matched training exposure across 3 seeds (`7, 19, 41`), then run **all 5 frozen interventions** (`native`, `cosine`, `temperature-only` $\alpha \in \{0.25, 0.5, 2.0, 4.0\}$ verifying 0 argmax changes, `first-edge gold oracle + unassisted rollout`, `every-step oracle`), PLUS test the mathematically derived $\mu$P scale-invariant training fix ($\eta_W \propto d^{-3/2}$ / QK-Norm + $\eta_W \propto d^{-1}$) to prove whether the training recipe repair solves width scaling!

### Problem 2 — Few-Shot Identification of Unseen Operators (+ ARC-AGI-2 Probe)
- **Hypothesis (H2):** In a finite compositional operator family, demonstration *count* does not determine identifiability — demonstration *informativeness* (version-space splitting across orbit/stabilizer structure) does. Matched-count ambiguous demonstrations leave $>1$ rule alive and cause confident wrong guesses on unseen compositions unless the system tracks the compatible rule set and abstains/queries; active rule-elimination reaches unique identification in $\approx \lceil \log_2 |\mathcal{F}| \rceil$ queries (strictly beating passive/random and matching or beating a lightweight learned selector) and transfers to both renamed symbols and unseen compositions.
- **Smallest Discriminating Test:**
  1. Exhaustive finite operator family of `144` distinct operators (bijective permutations + non-invertible rank-deficient semigroups over $S=5$) with exact version-space enumeration, matched-count ambiguous vs separating pairs, passive vs active rule-elimination vs lightweight learned selector at matched budgets $k=1..6$, mandatory abstention on version-space disagreement, separate renamed-symbol and unseen-composition ($f \circ g$) tests.
  2. Pinned 40-task official `ARC-AGI-2` external probe using an explicit grid-operator DSL (dihedral symmetries $\times$ color maps) testing multi-rule ambiguity and abstention on test inputs (explicitly marked as an external probe, not proof of identical mechanism).

### Problem 3 — Long-Term Memory with Corrections and Historical Queries (Official LongMemEval)
- **Hypothesis (H3):** Plain lexical retrieval and recency-biased timestamp retrieval suffer a structural trade-off on long-term memory with corrections: plain retrieval ranks stale superseded facts above current corrections on `knowledge-update` queries, while naive recency boosting degrades `temporal-reasoning` historical queries and fails on non-correction distractors. A versioned memory index that tracks entity-attribute supersession links while retaining full history reduces stale-above-current inversions on current queries without regressing historical recall, under identical extracted events, top-k, and byte budget (dates + text only, no gold tags).
- **Smallest Discriminating Test:** Evaluate `plain_retrieval` (BM25), `timestamp_aware_baseline` (BM25 + recency bias), and `versioned_memory_index` (slot supersession + historical-intent preservation) on official `longmemeval_s_cleaned.json` (all `78` `knowledge-update` + `60` pinned `temporal-reasoning` + `60` pinned `single-session-user` cases) PLUS `48` controlled paraphrased-correction / deliberate-non-correction cases. Strictly separate retrieval from reading (mark final answer accuracy `UNMEASURED_NO_FROZEN_LLM_READER`).

### Problem 4 — Learned Value of Information Under Cost and Uncertainty (Elendril V9/V9.1)
- **Hypothesis (H4):** Training a VoC policy with pure cross-entropy on static action labels fails under variable stakes and multi-sensor budgets (collapsing into fee shortcuts or miscalibrated abstain/query boundaries), whereas an executed-observation **Factored VoC / Bellman** model that estimates public posterior risk and expected net sensor gain $\mathbb{E}[\Delta V(s, a) - c_a]$ learns switching vs stay-same boundaries across variable stakes, achieves near-oracle realized net payoff after paying real query fees and executing terminal actions, and cleanly separates buy/decline regret from fallback regret.
- **Smallest Discriminating Test:**
  1. Audit Elendril V9 `combined_metrics.json` and confirm V9.1 owner results do not yet exist.
  2. Run a shared-world, **executed-observation** 2-sensor VoC simulator (variable stakes $R \in \{50,100,200,400\}$ blocking "buy below 1", 2 sensors of distinct reliabilities/costs, fixed budget, switching & stay-same pairs, real observation delivery on `BUY`, realized terminal payoff minus fees) across 5 seeds (`41, 73, 109, 151, 197`) comparing exact Bellman oracle, exact 1-step oracle, no-query baseline, myopic threshold baseline, CE-only neural policy, and Factored-VoC Bellman neural policy on disjoint train/dev/test splits.

### Problem 5 — Adaptive Computation at a Matched Inference Budget (A13 Frozen Retest)
- **Hypothesis (H5):** On the frozen A13 model (`c2317a17`), once legal-format decoding (`legal_4cand_decoder`, 1.0 forward call) eliminates syntax corruption, spending additional inference forward passes on confidence-triggered retries (`conf_retry_4cand` or matched-budget offline retry allocation using ONLY actually recorded frozen attempts) produces negative or negligible net lift on untouched Confirm-96 because `C->W` flips offset `W->C` rescues — meaning extra inference compute is strictly dominated by fixing the underlying frozen policy/training objective.
- **Smallest Discriminating Test:** Audit all `6,528` saved A13 per-case JSONL rows (`Dev-96`, `Confirm-96`, `Counterfactual`), select budget/confidence thresholds strictly on `Dev-96`, and evaluate `one_shot`, `fixed_retry`, `random_allocation` (200 paired Monte Carlo draws), and `confidence_based_allocation` on untouched `Confirm-96` at matched extra-forward-pass budgets (replaying ONLY recorded frozen outcomes, never inventing retries). Mark `miniF2F` Lean probe `blocked (lean/lake absent)`.
