# Hexcore research index

[Xavier 14.2 raw training and 16-skill retention](Experiment%20Result/Xavier14/RAW.md)

[Xavier 14.1 neural reasoning and online acquisition](Experiment%20Result/Xavier14/NEURAL.md)

[Xavier 14 | Paired continual training, native parity and assisted reasoning](Experiment%20Result/Xavier14/README.md)

[Xavier 13 | 20M model, GPU qualification and notebook handoff](Experiment%20Result/Xavier13/README.md)

[Xavier Iron (pure Rust zero-dependency engine) 4-way benchmark](Experiment%20Result/Xavier-Iron/README.md)

[Xavier Iron `XavierIronSeq` (pure Rust) GAUNTLET v4.0 report (`7/14` PASS, `C03=1.0000`)](Experiment%20Result/Gauntlet/XAVIER_IRON_SEQ_GAUNTLET_V4.md)

[Xavier Iron sensor MLP (pure Rust) GAUNTLET v4.0 report](Experiment%20Result/Gauntlet/XAVIER_IRON_GAUNTLET_V4.md)

[Xavier 12 C++20 sequence transformer (`Xavier12SeqCpp`) GAUNTLET v4.0 report](Experiment%20Result/Gauntlet/XAVIER12_CPP_SEQ_GAUNTLET_V4.md)

[Xavier 12 C++20 native zero-dependency model and training stack](Experiment%20Result/Xavier12-Cpp/README.md)

[Xavier 12 zero-forgetting continual neural intelligence](Experiment%20Result/Xavier12/README.md)

[Xavier 11 observation-driven experiment design and backbone updates](Experiment%20Result/Xavier11/README.md)

[Xavier 10 concept discovery, neural correction and consolidation](Experiment%20Result/Xavier10/README.md)

[Xavier 9.1 active skill learning and metacognition](Experiment%20Result/Xavier91/README.md)

[Xavier 9 sensor calibration and switching tests](Experiment%20Result/Xavier9/README.md)

[Xavier 5 reset-free adaptation and backbone training](Experiment%20Result/Xavier5/README.md)

[Xavier 4 replay, interface alignment and targeted repair](Experiment%20Result/Xavier4/README.md)

[Xavier 3 learned worlds, exploration and transfer](Experiment%20Result/Xavier3/README.md)

[Xavier 2 continual learning and local GPU checks](Experiment%20Result/Xavier2/README.md)

[Xavier 22M model, training and results](Experiment%20Result/Xavier/README.md)

[Source reliability and shared errors](Experiment%20Result/Hexcore-Source-Trust/README.md)

[Robust novelty under unreliable evidence](Experiment%20Result/Hexcore-Robust-Novelty/README.md)

[Evidence-efficient novelty detection](Experiment%20Result/Hexcore-Novelty/README.md)

[Guarded transfer to related contexts](Experiment%20Result/Hexcore-Transfer/README.md)

[Evidence-driven self-correction](Experiment%20Result/Hexcore-Correction/README.md)

[Consolidation and stress tests](Experiment%20Result/Hexcore-Consolidation/README.md)

[Neural context discovery and bounded continual learning](Experiment%20Result/Hexcore-Neural-Memory/README.md)

[Adaptive learner, query budgets and retention tests](Experiment%20Result/Hexcore-Adaptive-Learner/README.md)

[Adaptive growth, all-start execution and hidden-rule transfer](Experiment%20Result/Hexcore-Adaptive-Transfer/README.md)

[Growth, operator execution and the next controlled study](Experiment%20Result/Hexcore-Growth-Execution/README.md)

[Full Kaggle results, scale diagnosis and next experiments](Experiment%20Result/Hexcore-Magneto-Full/README.md)

[Run HEXCORE MAGNETO on Kaggle](notebooks/HEXCORE_MAGNETO.ipynb) · [432-job plan, CPU results and recovery](research/green/MAGNETO.md)

[Historical GREEN 204](notebooks/HEXCORE_GREEN.ipynb) · [Post-NB4 scope, admission and recovery](research/green/README.md)

`anra-hexcore` is the single consolidated Hexcore branch, combining the standalone Hexcore program, Magneto validation (`Magneto/` and `research/magneto-validation/`), and the full Generation C program and owner results previously developed on `neon/hexcore-grand-discovery`.

## Find the evidence

| Question | Start here |
|---|---|
| Which claims are supported, and what is still open? | [Knowledge registry v2.6](research/neon_hexcore_program/RESEARCH_KNOWLEDGE_REGISTRY.md) |
| What did the four Generation C GPU runs show? | [Grand synthesis and owner reports](Experiment%20Result/Hexcore-GenC-Grand-Synthesis/GRAND_SYNTHESIS_REPORT.md) |
| How were the mechanisms implemented? | [Mechanism atlas](research/neon_hexcore_program/docs/MECHANISM_ATLAS.md) |
| Where are the early proofs? | [Discovery cycles and handoff](research/HEXCORE_COMPLETE_SYNTHESIS_AND_CODEX_HANDOFF.md) |
| What comes after Generation C? | [Magneto first-principles report](Magneto/HEXCORE_FIRST_PRINCIPLES_MASTER_REPORT.md), [Magneto validation](research/magneto-validation/README.md), and [192-job campaign](research/magneto-validation/campaign/README.md) |

## Reproduce the CPU checks

Run from the repository root with Python 3.11, PyTorch, NumPy, and pytest installed:

```bash
python -m pytest research/neon_hexcore_program/tests tests/test_research_knowledge_registry.py
```

These checks do not launch Kaggle notebooks or rerun owner GPU experiments.

## Source decisions

- Keep the standalone runtime, historical worker, validation results, Knowledge Registry v2.6, Magneto first-principles/192-job campaign, and all Generation C NB1–NB4 reports/metrics together on `anra-hexcore`.
- Use portable relative links across the Generation C reports and docs so every reference resolves directly inside this repository.
- Magneto pins Elendril `b5f8426a`, Hitchhiker `aa669b83`, Palantiri `fedaea5f`, and Gauntlet `0c74e1b6`. The [X8 adapter](https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI/blob/b5f8426a/experiments/x8/hexcore.py) and its test match between those Elendril and Gauntlet revisions.
