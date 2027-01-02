# Janus S20 | Learning which write to follow

**2 January 2027 · Keep the structured reader as an experimental option. Hold general promotion.**

The new reader solved **1,680/1,728 paired evaluations (97.2%)** on fresh assignment histories. Both edits had to be correct. A hand-written interpreter solved 1,728. A learned reader that replaced S20 with a two-entry lookup solved 1,614, including every pair in the familiar language conditions. This is evidence for the structure of the reader. There is little evidence here that 20 million pretrained parameters are necessary.

[Plan](NOVA_RELATION_PLAN.md) · [Earlier audit](NOVA12_AUDIT.md) · [Scores and provenance](../../Experiment%20Result/Gauntlet/NOVA_RELATION_S20/summary.json)

## What changed in training

* **ALG06.** The curvature check and optimizer now share the tier's peak learning rate. The prior S100 probe used 0.00030. At the real 0.00015 peak, the same top eigenvalue estimate of 7,650.93 gives ηλ = **1.148**, down from 2.295. The threshold remains 2.0. This fixed the rate mismatch. It cannot guarantee stability on every batch.
* **ALG07.** The old all-negative synthetic calibration target gave an infinite gradient norm ratio on the trained Nova 1 S20 seed 7 checkpoint. The replacement uses two answerable and two unidentifiable records from one family without selecting by model output. Calibration reads each prompt boundary before answers or padding. The corrected ratio was **82.20**, below 100. Both the campaign loss and diagnostic use that boundary. The Stage 0 loss checks now measure sensitivity on balanced examples and compare actual full vs accumulated gradients on the calibration head. No benchmark thresholds changed.
* **Residual risk.** The balanced probe exposed a separate S100 Nova 2 gradient imbalance. The largest norm is 20,478 times the smallest, with a very weak latent dynamics term. Keep S100 training on hold. The S20 fixes were checked on saved weights and unit tests. No full model was retrained.
* The newer IVIL directional finite difference test reported 0.980823 on Nova 1 S20 seed 7 in FP32. The S20 experiment explicitly used an isolated FP64 copy for finite differences and exact descent, including FP64 accumulation in normalization and temporal layers. All four passed. The FP32 discrepancy remains recorded. The original weights, S20 computation and FP32 curvature checks were preserved.

## What was supplied and what was learned

The user-visible input is a target identifier, an assignment log, a question and four possible digits. `A@5=C` records that A points to C at time 5. For unversioned logs, position supplies time. Shuffling an unversioned log can change the answer. A parser supplies field boundaries, equality between opaque identifiers, timestamp comparisons and terminal digit slots. The schema words `log` and `target` are fixed. Renaming refers to entities, including previously unseen strings. No gold path, version selection or hop count is passed to the reader.

A frozen S20 model encodes the question by averaging the hidden states of its non-padding bytes including BOS. Centering uses training questions only. A 384-input linear layer learns the direction and strength of the time preference. One scalar learns how much identifier matches matter, for **386 trainable parameters** in all. For each record, its rank compares its time only with other writes to the same key. The final score is

```text
same_identifier × (learned_match_weight + learned_query_weight × relative_time_rank)
```

Softmax distributes attention over records. Terminal values deposit their mass in the corresponding choice. Unresolved mass follows the same transition from the retrieved value, up to four reads. This supplies copying, branching and a maximum depth. Training sees only cross entropy on the final choice. The reader is separate from the general byte model. It does not infer arbitrary schemas, repair free-form planning, or extend the 223-byte prompt limit. Equality comparisons are quadratic in the number of records.

## Iterations on development data

Each row pools four fits over 32 pairs per condition. Seeds 7 and 19 are represented for each of Nova 1 and Nova 2. A single changed terminal write reverses the correct answer.

| Reader | Two links / 128 | Three links / 128 | Evidence for next change |
|---|---:|---:|---|
| Single read | 68 | 68 | Near-perfect direct recall did not carry to chains. |
| Tied repeated reads | 128 | 122 | Test whether comparing only local times removes dilution from long logs. |
| Local time rank, additive score | 76 | 48 | A strong time score could still favor an unrelated write. |
| Time score conditioned on key match | 128 | 128 | Lock the heads and test new graphs. |

The earlier S20 audit's recent, distant and renamed overwrite panels gave 19, 2 and 3 complete pairs out of 96 respectively on the frozen models. The new reader got 96 on each. Those earlier examples are development controls.

## Cold results

Each of the four fits used the same 192 labeled examples, with one- and two-link histories. Every trained control got 160 Adam updates with batch size 32 and the same draw order within a seed. The trainable linear control has 1,540 parameters and reads the mean full-prompt representation. The unlinked control learns time preference without identity. The literal control uses separate indicators for the two training questions and zero for unseen language. The deterministic interpreter explicitly knows the grammar and question convention. It serves as an achievable ceiling.

We saved weight digests before generating 432 new pairs per fit and reloaded the heads in a new process. The 1,728 evaluations reuse questions across fits and related layouts. Counts are descriptive.

| Method | Both correct / 1,728 | Three links / 192 | Stale competing path / 192 | Reworded query / 192 |
|---|---:|---:|---:|---:|
| Frozen S20 | 125 | 4 | 18 | 16 |
| Full-prompt linear readout | 123 | 5 | 6 | 4 |
| No identity links | 842 | 110 | 24 | 88 |
| Single read | 1,298 | 100 | 44 | 96 |
| Repeated reads | 1,561 | 180 | 144 | 144 |
| Additive local ranks | 1,460 | 60 | 192 | 144 |
| Literal question lookup without S20 | 1,614 | 192 | 192 | 78 |
| **S20 with time conditioned on identity** | **1,680** | **192** | **192** | **144** |
| Interpreter | 1,728 | 192 | 192 | 192 |

Each fit solved 48/48 pairs in each familiar-query group, including shuffled fields, new names, longer histories, their combination, two and three links, and an additional fork with nonconsecutive timestamps and an obsolete path. Turning off the match matrix dropped fork performance from 192 to 4. Removing the question or time signal dropped it to zero. The two Nova 1 fits each reached 432/432 overall. The Nova 2 fits reached 408/432. All of that difference came from two alternate question strings.

**Wording stress test.** After the cold comparison, we tried 16 further phrase pairs on one fixed two-link graph with four answer rotations. Correctly answering both phrases under every rotation succeeded on 2, 6, 4 and 1 pairs for Nova 1 seed 7, Nova 2 seed 7, Nova 1 seed 19 and Nova 2 seed 19 respectively. A character trigram overlap rule solved 2/16. This small check weakens any claim of robust language transfer. The next study should hold out complete question families and compare several supervised paraphrases per operation with a lightweight text encoder.

## Verification and reproduction

The frozen S20 backbones passed 10/10 preflight checks each and yielded identical v4.1 Stage 1 counts of 5 passes, 11 failures, 2 inapplicable and zero adapter errors. C08 and C10 lacked hooks. The earlier A03 no-op limitation still applies. These are backbone scores. The CPU heads received additional D01–D04 and L01–L03 checks on the actual assignment data, directional gradient checks, exact optimizer restart and serial/batch checks. No cached label or held-out example was used to fit the heads. Model weights stayed unchanged.

Within-seed backbone comparisons passed G01 and G02. The per-checkpoint comparisons of seven trained heads against the linear baseline passed G01–G03. G04 is inapplicable. This is a local cold test without a sealed external confirmation receipt. The memory guard interrupted one feature extraction at 75 MiB free during another process's GPU workload. After that workload ended, only the unfinished checkpoint was rerun. Successful feature extraction samples peaked at 68°C. All head fitting and wording tests ran on one CPU thread. A separate reload reproduced every cold score and wording count.

The companion summary ZIP includes small trained reader states and scorecards. Keep the original 41ab92e1 RESUME ZIP in Downloads. From the repository root with the existing Torch environment, set `$out` to the unpacked evidence folder and run

```powershell
python -m tools.nova_relation_predict $out --key nova1_s20_s7 --target A --log "C@10=3;A@5=C;A@3=B;B@8=2;C@1=0"
```

Expected choices are 2 for first and 3 for latest. Only well-formed, resolvable histories with terminal digits 0–3 are supported. The CLI produces a ranking and does not certify that a path exists. This experimental reader is separate from the earlier comparison app.

To reproduce the full experiment from scratch, use an empty external directory for `$out`, a free CUDA device and one CPU thread. Run the platform preflight and calibrations first. Stop on any failure. The diagnostic command records the baseline FP32 discrepancy. The subsequent gate must pass before any training.

```powershell
python -m tools.nova_relation_check $out
python -m tools.nova_relation_gate $out
python -m tools.nova_relation_features $out dev
python -m tools.nova_relation_fit $out initial
python -m tools.nova_relation_fit $out walk
python -m tools.nova_relation_fit $out local
python -m tools.nova_relation_fit $out bound
python -m tools.nova_relation_lock $out
python -m tools.nova_relation_features $out cold
python -m tools.nova_relation_fit $out cold
python -m tools.nova_relation_words $out
python -m tools.nova_relation_summary $out
```

The preserved lock hashes refer to the original experiment code in the evidence archive under `locked/`. The repository copy includes subsequent formatting, phase selection and checks against retraining a locked study. The independent replay used this cleaned copy.
