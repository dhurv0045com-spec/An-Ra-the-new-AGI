# BALAH | Research handoff

Read [the branch guide](agent.md) and [vision](docs/BALAH/VISION_AND_FIRST_PRINCIPLES.md). The current work asks whether old evidence helps a learner buy better new evidence.

| Study | What survived testing |
|---|---|
| [DIA-09](docs/BALAH/DIA09.md) | Separating conflicts helped with two hidden mappings. The two-group limit failed to generalize to three. |
| [DIA-10](docs/BALAH/DIA10.md) | A beam over group counts solved 76/96 three-rule lessons versus 56/96 with a fixed pair. |
| [DIA-11](docs/BALAH/DIA11.md) | Keep singleton votes. Suppression lost two rare solves out of 18 and showed no common-task advantage. |
| [DIA-12](docs/BALAH/DIA12.md) | Choosing examples improved first guesses on recurring rules, 720/1,024 versus 616/1,024. Hold the change. The first interval included zero. Rare returns scored 69/512 versus 71/512. |
| [DIA-13](docs/BALAH/DIA13.md) | All replies scored 318/1,024 on rare returns versus 235 with hit-only conditioning and 166 for DIA-12. Both rare blocks passed. Independent rules showed no benefit. |

**Next experiment** Replicate DIA-13 with fresh histories and a compute-matched rival. Then test changes of rule during the three purchases. Keep privileged labels outside the learner.

For a worked example, run the [offline viewer](notebooks/BALAH_ACTIVE.ipynb) on panel `rare` with seed `4340`. See the [registered design](docs/BALAH/DIA12_PLAN.md), [results](Experiment%20Result/BALAH/DIA12.json), [archive verifier](tools/verify_dia12.py) and [Palantiri feedback](research/BALAH/PALANTIRI_FEEDBACK.md).

The symbolic learner sees strings and replies. The researcher supplied a family of position permutations, a partition prior and a memory update. There is no neural transfer claim. [Janus](docs/BALAH/JANUS.md) and [Optimus-1](docs/BALAH/ARCHITECTURE_AND_MODELS.md) are separate lines. The [inherited Elendril work](README.md#inherited-elendril-history) remains available. Run lightweight CPU checks here. Cloud studies require the owner.
