# ELENDRIL

**Latest owner result · V9.1 · 13 December 2026**

[Start here for the next agent](context.md) · [Detailed study report](Experiment%20Result/V9.1/REPORT.md) · [Verified metrics](Experiment%20Result/V9.1/metrics.json) · [Registered design](research/v91/PROGRAM.md)

Value supervision raised paired decision accuracy from **50.99% to 57.79%** across five frozen seeds. It also reduced abstention recall by 30.10 percentage points and increased expected regret. **No promotion.** The next question is whether separately learning the best alternative to buying information can preserve the gain while reducing costly errors on unfamiliar stakes.

The owner archive passed replay for 80/80 required fits, 12/30 optional fits and 25/25 frozen evaluations. Two unfinished optional fits have recovery state. The [review tool](tools/v91_owner_review.py) reproduces the evidence. [Gauntlet 2.1](gauntlet/AGENT.md) provides public development controls for future work.

## Research lineage

ELENDRIL studies cumulative, resource-efficient learning through one neural cognitive loop. Completed V7.1 and S8/S20 owner studies show narrow evidence dependence with brittle generalization and substantial seed variation. Historical implementations and ELD-DEV-001–004 evidence remain preserved. The [V7.17 owner study](Experiment%20Result/V7.17/README.md) demonstrates a matched lower-LR improvement while novel chain tasks still fail. Underlying causes of the remaining grounding/composition failure are unresolved; [the registered investigation](research/v7.17/README.md) separates initialization/order effects from capacity claims.

- [Current state](docs/CURRENT_STATE.md), [handoff](docs/HANDOFF.md) and [cognitive kernel](docs/COGNITIVE_KERNEL.md)
- [Foundation decisions](docs/FOUNDATION_AUDIT.md), [qualification](docs/FOUNDATION_QUALIFICATION.md) and [algorithm comparisons](docs/ALGORITHM_COMPARISONS.md)
- [Hypotheses](docs/HYPOTHESIS_REGISTER.md), [next cognitive experiment](docs/NEXT_COGNITIVE_EXPERIMENT.md) and [owner operations](docs/OPERATIONS.md)
- [Evidence custody](docs/EVIDENCE_AND_PROVENANCE.md) and [archived programs](docs/ARCHIVED_PROGRAMS.json)
- [GAUNTLET Universal Evaluation](gauntlet/AGENT.md) ([constitution](gauntlet/GAUNTLET.md), `python -m gauntlet --help`)
- Preserved V7.1 core reproduction: [Kaggle two T4s](notebooks/ELENDRIL_V71_KAGGLE_T4X2.ipynb), [launch and recovery instructions](research/v7.1/README.md), [protocol](research/v7.1/PROTOCOL.md), [hypotheses](research/v7.1/HYPOTHESES.md) and [CPU data qualification](research/v7.1/DATA_QUALIFICATION.json).
- [Completed V7.1 core results](Experiment%20Result/V7.1/20c80f66e76e4b589aed2053afbddffc/RESULTS.md) preserve raw evidence, negative findings, measured costs and the [next paired diagnostic iteration](research/v7.1/NEXT_EXPERIMENT.md). The original core notebook remains a reproduction, not the new follow-up launcher.
- Completed V7: [preserved notebook](notebooks/ELENDRIL_V7_KAGGLE_T4X2.ipynb), [handoff](research/v7/HANDOFF.md), [protocol](research/v7/PROTOCOL.md), [historical evidence audit](research/v7/EVIDENCE.md) and [owner-run results](Experiment%20Result/V7/c9981309a94847a4a97d8115c56d75c8/RESULTS.md), documenting all nine runs and measured successes and failures.
- Preserved V6 campaign: [notebook](notebooks/ELENDRIL_V6_KAGGLE_T4X2.ipynb), [launch instructions](docs/V6_CAMPAIGN.md), [protocol package](research/v6/README_FIRST.md) and [implementation amendment](research/v6/IMPLEMENTATION_AMENDMENT_2026-11-07.md).
- Preserved V5 reproductions: [Colab one T4](notebooks/ELENDRIL_ACTION_COLAB_T4.ipynb), [Kaggle two T4s](notebooks/ELENDRIL_ACTION_KAGGLE_T4X2.ipynb).

Use Python 3.11+, the appropriate native PyTorch, and `python -m pip install -e ".[test]"`. Local hardware is for lightweight correctness tests and inference only.

~~~text
python -m pytest -q
python -m tools.verify_elendril_evidence
python -m elendril --help
python -m elendril inspect-checkpoint --root <checkpoint-root> --lineage <lineage>
python -m elendril verify-checkpoint --root <checkpoint-root> --lineage <lineage>
python -m elendril resume-dry-run --root <checkpoint-root> --lineage <action-lineage>
~~~

The owner-authorized V7 notebook launches with Run All; `RUN_STUDY = True` is already set. It automatically obtains source and generates data. Both physical GPUs must pass learning and same-session fresh-process recovery controls before training. Completion additionally requires all registered results and both verified current-run ZIPs. Fresh-VM recovery remains unqualified. No capability promotion follows from passing tests or completing a campaign. [License](LICENSE)
