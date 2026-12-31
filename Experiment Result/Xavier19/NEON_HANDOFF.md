# Neon handoff | AN-RA Xavier 20

Neon, take ownership of the next Xavier generation on **anra-hexcore**. You have full research and engineering freedom within this project. Challenge previous conclusions, invent mechanisms, replace architectures, delegate independent work, test competing generations and choose the strongest defensible design. Make routine decisions independently. Carry the work through implementation, local training, verification, Kaggle packaging and Git publication. Document any departures and the evidence behind them.

## Start with the evidence

- [Full Xavier 19 review](analysis19/REPORT.md) and [interactive dashboard](analysis19/XAVIER19.html) (open locally)
- [Original 133-entry archive](XAVIER19_RESULTS.zip) and [original review bundle](XAVIER19_REVIEW.zip)
- [Per-run scores](analysis19/runs.csv), [policy means](analysis19/means.csv), [skill outcomes](analysis19/skills.csv), [transfer](analysis19/transfer.csv), [replay audit](analysis19/replay.csv) and [matched intervals and hashes](analysis19/audit.json)
- [Campaign source and prior studies](../../research/green/xavier_campaigns/README.md) and [offline notebook](../../notebooks/XAVIER19_FULL_20M_50M_OFFLINE.ipynb)

Use the repository copies of the scripts for checkout-relative paths. Run these commands from the repository root with Python 3.10+, NumPy and PyTorch. Baselines reconstruct the exact notebook runtime in temporary storage and verify its digest. The review ZIP preserves the older local layout.

~~~sh
python research/green/xavier_campaigns/Xavier19/audit_output.py "Experiment Result/Xavier19/XAVIER19_RESULTS.zip"
cd "Experiment Result/Xavier19/analysis19"
python analyze.py
python baselines.py
python dashboard.py
~~~

The SMOKE files and VALIDATION.md describe earlier engineering tests. The full study ran six foundations, three forks each, three seeds and two T4s for 5.4 training hours per lane. The supplied results contain no trained weights. Seek the separate Kaggle output including x19-20-1913/uniform.pt and common.pt if available. Otherwise reproduce the required baselines. A weights-only checkpoint starts a new training trajectory.

## Research charter

Aim for a compact learner that communicates, models its world, acquires unfamiliar tools, experiments, plans and verifies outcomes while retaining established skills. Treat general intelligence as a research goal. Report only demonstrated capabilities.

Fetch current research from Hexcore, Balah DIA, Hitchhiker, Elendil, Magneto and other relevant branches. Trace NB1–3, Green, early adaptive learning, all Xavier generations and the six earlier variants. Read current repository, Gauntlet and Palantiri agent instructions. Build a hypothesis inventory with evidence, implementation, limitations and retain/modify/retest/discard decisions. Investigate primary research and original alternatives. Select Python, PyTorch, CUDA, Triton, C++, C or Rust by measured value and deployment compatibility.

## Priority experiments

1. Repair replay first. At 20M uniform replay reached 66.30% on old tasks and 82.03% on new ones, averaging 74.17%. It still lost 31 previously correct cases per run. Adaptive replay generated zero fresh two-hop graph batches after the fork across all six foundations. Separate data randomness from difficulty and scheduling. Persist per-domain counters, log depth and bank coverage, fail missing strata and test interruptions. Cross domain selection with bank use. Compare fresh uniform, stored, hard, diverse, novelty, uncertainty and forgetting-driven replay. Preserve the original benchmark alongside corrected variants.
2. Learn control over computation. One graph hop scored 100%, twelve direct hops 3.65%, twelve externally managed steps 100%. Investigate recurrent state, adaptive halting, hierarchical planning, neural search and verification. Train on short chains and evaluate unseen lengths through 64 where feasible. Isolate supplied loops, learned iteration, learned stopping and independent verification. Count computation and failures.
3. Recover transfer. At 0/15/30% noise Xavier 18 shared reached 73.34/42.26/20.63% against Xavier 19 uniform fixed at 19.55/9.72/5.26%. Compare pure neural prediction, explicit permutation inference, distillation, gated support, hypothesis verification and neural-guided search. Disclose all solver access. Match evidence budgets. Compare active selection with random, fixed and information gain under correlated errors, source reversals, duplicated evidence, disagreement and delayed feedback.
4. Optimize real goal completion. Xavier reached 2.34% against 9.89% random and 25.46% random distinct actions. Supervise alternative valid moves, successor states, trajectories, stopping, recovery and replanning. Randomize tool identity, dynamics, irrelevant actions and partial observability. Progress to sandboxed files, CSV, JSON, documents, simulated APIs and unfamiliar workflows. Use isolated reversible fixtures, protect private data and keep external actions within authorization.
5. Learn world dynamics without resets. Compare reactive, model-based and hybrid agents. Discover objects, relationships, latent causes and changes from interaction. Test stochastic outcomes, counterfactuals, interventions and cross-domain transfer. Design autonomous science tasks where the learner forms hypotheses, predicts outcomes, chooses experiments, updates beliefs and verifies discoveries without answer labels. Measure information gained per interaction versus passive and random controls.
6. Improve memory and generalization. Discover latent contexts and reusable abstractions beyond predefined slots. Test episodic, semantic, procedural and working memory, retrieval, consolidation, skill merging, compression, provenance and selective updates. Fill fixed budgets across 10 to 100+ sequential tasks where feasible. Count all auxiliary storage, frozen networks and replay. Measure forward/backward transfer, worst forgetting, recovered cases and time to learn.
7. Calibrate self-correction. The model confidently accepted all 384 three-command predictions with only nine correct. Train uncertainty, novelty recognition, contradiction detection, abstention, evidence requests, revision and recovery. Track accepted errors, coverage, calibration and gains after charging for extra work.
8. Ground language in action. Test natural paraphrases, clarification, dialogue memory, ambiguous instructions, explanations, unfamiliar tools and multi-step goals. Investigate compact language encoders, shared world representations and permitted distillation. Separate symbolic commands, templates and free generation. Test integrated behavior end to end.
9. Explore original alternatives. Consider shared neural state, modular routing, recurrent computation, explicit memory, hybrid reasoning and learned verification. Ablate each major mechanism. Prioritize a stronger discovery over completing an arbitrary architecture checklist. Explain what failed and why.

## Experimental discipline and execution

- Prototype and profile on the local GPU. Scale promising candidates to 20M and 50M or justified alternatives. The smaller model received 2.73 times more updates in Xavier 19. Separate equal-time, equal-update and equal-data comparisons. Report active and total parameters, memory, latency, throughput and inference compute.
- Use multiple seeds, independent generators and a sealed final set. Keep hidden rules, future outcomes and privileged state outside learner inputs. Compare constant, heuristic, random, classical, previous-generation and strong learned baselines. Preserve per-case outcomes, paired uncertainty, failures and learning curves. Distinguish open exploratory evidence from confirmation.
- Apply current Gauntlet and Palantiri guidance. Record passes, failures, unsupported cases and adapter errors. Provide separate copyable feedback for tool defects. Investigate failures before scaling.
- Build offline Kaggle notebooks under 900 KB each targeting T4 x2 with a practical fallback. Budget at least five hours of useful campaign work, preferably 8–10 hours where justified. Split coordinated runs if required. Supply verified offline assets. Avoid artificial delays.
- Exercise the packaged notebook end to end in a clean short run. Test forward/backward, memory, worker failures, invalid values, serialization, interruption and recovery. Atomically preserve model, optimizer, RNG, scheduler, replay and progress state. Save results incrementally and weights before evaluation. Allow independent re-evaluation and repackaging. Export separate results, models, source and analysis packages.
- Publish maintainable code, tests, experiment matrix, notebook builder and notebook, documentation, results analysis, validation and handoff to origin/anra-hexcore. Preserve unrelated work. Verify remote commit. Keep credentials and large weights outside ordinary Git history.
- Report original discoveries, architecture decisions, comparisons, limitations, exact notebook sizes, estimated resources, recovery steps and pending research. Clearly separate implemented, trained, verified and hypothetical claims. Never lower a test to obtain a pass.

Begin with independent verification. Follow the evidence wherever it leads.
