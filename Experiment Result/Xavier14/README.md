# Xavier 14 | Local engineering pilot, 27 December 2026

[Xavier 14.2 raw training and 16-skill retention](RAW.md)

[Follow-up with neural scoring and six new tasks](NEURAL.md)

[Measurements, digests and test scores](../Gauntlet/XAVIER14_PILOT.json) · [Model](../../research/green/xavier14.py) · [Training](../../research/green/xavier14_train.py) · [Experimental design](PLAN.md)

## What was built

The new 20,001,675-parameter sequence network trains from scratch. Its two causal RoPE blocks use the Transformer control design. Grouped left-only convolution stems adapt Briareus. Two Xavier 10 layers mix six centroid experts each. Xavier 12 supplies the first associative memory block. Iron supplies the second. C++-style prefix mean halting mixes their outputs independently per position. Both states are computed in normal operation. This design does not imply inference speedup.

The protected arm projects actual AdamW updates of query, key and value weights away from consolidated input directions. It stores at most 24 directions and 96 replay examples during training. This protection is local to three projections. Other layers can drift. Four of 16 examples per update come from replay after A. The bank samples stage-ending batches and may contain duplicates. Confidence modulates temperature, with a secondary correctness loss. Routing balance and hidden channel decorrelation are training objectives. The pilot has no proof of improved out-of-distribution calibration, isotropy or modularity.

The combined checkpoint embeds the previous Xavier 13 agent and its decision memory. Its two networks total **40,001,675 parameters**, plus optional stores. The retained agent exposes the previous evidence, concept, world, experiment and continual systems through agent.legacy. The forced ranker uses structured execution and the inherited policy when applicable, falling back to Xavier 14. The selective decide method can also ask when networks disagree or confidence is low. Public scoring used rank. Selective deployment requires separate calibration.

## GPU findings

RTX 4050 Laptop GPU, seed 14001, 16 updates per stage, 16 examples per update. Each arm had 48 updates and 768 example slots. The first gate found the isolated confidence head. After correction every trainable tensor received a gradient and the suffix perturbation caused zero prefix change. Tests use exact greedy answer plus end token on 56 generated examples per domain. Random draws may repeat.

| Arm | A after A | A after B | A after C | B after C | C after C | D without evidence |
|---|---:|---:|---:|---:|---:|---:|
| Fresh | 14 | 10 | 16 | 14 | 13 | 0 |
| Replay and projection | 14 | 14 | 14 | 14 | 12 | 0 |

Protection helped A temporarily. Fresh training finished ahead on A and C. Both arms need stronger acquisition. Do not promote protection as superior on this sample. The current checkpoint uses the protected arm to test the mechanism. Both alternatives are preserved locally.

Initially both neural arms failed serial/batch equivalence. The per-prompt scoring fix held GPU reduction shapes constant. The original pilot JSON fields preserve those failures. Use stable_scoring for corrected results. Each neural arm passed five public checks, failed A03 and C01–C07 and had no A04 diagnostic. The combined agent passed 14/14 live and cold. A04 measures one-step versus full structured execution on eight prompts, with a normalized score difference of 0.053899. A03 measures dependence on the inherited utility policy. On 160 case outcomes, protected neural scored 39 and assisted scored 135 with zero correct-to-wrong changes. The combined score matches Xavier 13's public pass count. The grammar is benchmark-informed. Both applicable Stage 2 checks passed. Matched exposure and sealed confirmation remain unavailable.

## Learning from measurements

An added finite hypothesis library covers quadratic and single-threshold rules over small domains. The learner asks for measurements where remaining hypotheses disagree, tolerates one mismatch, reserves a verification point and refuses conflicting overwrites. Six queries sufficed for five of five remaining D inputs both clean and with one deliberately wrong observation. Across 12 additional quadratic rules it made 70 queries and predicted 110/110 remaining inputs. The neural zero-shot D panel contained repeated inputs. The evidence-assisted assessment uses distinct remaining inputs and extra feedback. These scores have different denominators and information budgets.

The saved pilot agent contains these 14 demonstration laws in a 16-slot store. For clean evaluation start from protected.pt plus an original Xavier 13 agent, never reuse demonstration laws as unseen evidence. The store refuses new keys when full. The test suite checks conflicts, insufficient evidence, an unsupported cubic, protected AdamW directions, persistence, causal suffixes and batch independence. A finite set of probes cannot exclude all unsupported functions.

## Reproduction

Use a CUDA PyTorch environment in the repository root. Run the repository Palantiri doctor, shield, scientific-shield and level9-shield, then Gauntlet selfcheck, calibrate-v4 and calibrate-ivil. All passed locally. The trainer includes mandatory Stage 0 checks. Use fresh result directories outside Git.

~~~sh
python -m unittest tests.test_xavier14 tests.test_xavier13 tests.test_xavier13_reasoning tests.test_ivil_causal tests.test_ivil_5model_20m
python -m research.green.xavier14_train --out ../pilot14 --seed 14001 --steps 16 --batch 16
python -m research.green.xavier14_rescore ../pilot14 ../stable14
python -m research.green.xavier14_transfer ../pilot14 ../Xavier13-reason/agent.pt
python -m research.green.xavier14_assisted ../pilot14/agent14.pt ../assisted14 ../stable14/protected
~~~

The last two commands require the prior trusted upgraded checkpoint. The final agent14.pt loads independently with Xavier14Agent.load(path, device="cuda"). Use agent.learn_rule(key, domain, observe) with a measurement callback and agent.inquiry.predict(key, x) for recall. Saved model exports support inference, not exact optimizer restart.

The optional native comparison uses the same C source compiled in C and C++20 modes and an independent Rust implementation. Compile research/green/xavier14_native/halt.c with Zig cc and Zig c++ (-x c++ -std=c++20 -nostdlib++), both with -shared -O2, and halt.rs with rustc --crate-type cdylib -O. Name the outputs c, cpp and rust with platform library suffixes in an external directory. Run python -m research.green.xavier14_parity ../pilot14/protected.pt PATH_TO_LIBRARIES. All three matched CUDA within 4.77e-7 over four lengths. This verifies only the stopping kernel. Full native training and language speed comparisons were outside this pilot.

## Next experiments

Use matched seeds and compare replay-only, projection-only, combined and fresh arms. Balance the replay reservoir by family. Measure confidence on novel families with coverage and error together. Include unseen rule classes and corrupt verification measurements. Separate operator-assisted results from neural-only transfer. Gate any scale-up on acquisition and retention together. No claim of general intelligence or scientific completion follows from this pilot.
