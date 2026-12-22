# Xavier 22M

Xavier combines a neural proposal model and a protected Hexcore rule bank. The pilot works on CPU with float32 batches of 16 sensor features. It predicts four outputs per observation, one for each starting state. This is a four-state research model. It has no text tokenizer, language pretraining or general agent environment.

## Run the pilot

The standalone ZIP includes the pilot checkpoint. Extract it and run these commands from the extracted directory with Python and PyTorch installed. In a source checkout, generate the checkpoint first using the training command below. Tested with PyTorch 2.14.0 CPU.

    python -m research.green.xavier_demo Xavier-22M-pilot.pt
    python -m research.green.xavier_eval Xavier-22M-pilot.pt fresh.json

To train from scratch with a new output name, run

    python -m research.green.xavier_pilot new.pt new.json --steps 128 --seed 2401

The pilot file is an inference and continual memory checkpoint. It contains core weights, memory state and threshold. Optimizer and generator state are absent. Xavier.load restores the dynamic bank before loading the core. Use Xavier.save for subsequent snapshots. The training command starts fresh. Pilot SHA-256 is 3A44AE9281BBE439077E098338180376DA4880C54E3E47BC1143AD11312F5D96.

## Architecture and decisions

Seven pre-normalized Transformer blocks each use width 512, eight attention heads and a 2,048-wide GELU feedforward network. Four tokens combine local sensor measurements, state identity, the frozen paired-view context embedding, recalled transitions and available evidence. The shared decoder predicts four class logits and a current-answer error score for each state. Every trainable tensor received a nonzero gradient in the first update.

The core has 22,086,149 trainable parameters. The frozen context encoder adds 940, giving 22,087,089 total. The 14,336-byte bound covers adaptive memory tensors including the encoder. The pilot bank uses 14,293 bytes. Neural weights, activations, optimizer, transient computations and user-owned session data are separate. The checkpoint is 88,393,627 bytes.

- decide uses protected recall first and neural proposals on misses. A quarantined exact observation stays unanswered without evidence. The learned error score prioritizes clean state purchases above a price threshold. Raw logits and recalled answers remain visible.
- generalize checks similar verified observations before spending the remaining clean budget on neural risk. A single disagreement probe only checks the disputed state. Transferred answers remain provisional.
- learn accepts a clean callback and optional prior pairs from the same observation. It reuses answers during exact novelty detection, acquisition, deduplication and self-correction. Contradictory pins trigger quarantine. Consolidation and expansion operate within the inherited budget. Check the returned storage status at capacity.
- memory.feedback updates reliability from independently verified labels. consult uses adaptive source grouping or monitored screening with a separate verifier. It restricts answers to transitions shared by all compatible completions. Uncertain reports abstain. Neural logits are available for planning and never write source feedback. Cold profiles require verified calibration. The pilot ships without simulated source trust.
- execute composes indexed rules from all four starts. execute_events implements transient push, pop, save, load, overwrite, drop and apply operations. Unknown states propagate. The controller uses typed events supplied by the caller.
- calibrate_channels selects among 24 common sensor permutations using verified session anchors. Use align before inference or learning throughout that session. This does not modify existing knowledge or infer arbitrary changes of domain.

The architecture takes the positive findings on replay, binding edits, typed execution and verified evidence from earlier Hexcore experiments. It keeps separate mechanisms for rule execution and evidence purchases after previous scale failures. Historical control arms and negative ablations remain separate experiments. This pilot does not establish that combining the components improves every earlier task.

## CPU results

The training generator samples independent four-state functions. Each output produces a fixed four-channel pattern plus Gaussian noise. A paired sensor calibration precedes 128 AdamW updates, each with 24 fresh examples, eight replay samples and partially revealed labels. Sixteen independent clean anchors populate memory. On 256 evaluation examples exact accuracy moved from 2 before acquisition to 4 after loading memory and 230 after training. State accuracy reached 97.07%. All 16 anchor rules survived training and reload. See [pilot measurements](pilot.json).

A second evaluation used three fresh draws of 128 examples. A four-centroid classifier trained on 3,072 fresh examples scored 342/384, ahead of Xavier at 332/384. Eight neural purchases per draw and eight random purchases both reached 333/384. The pilot does not demonstrate an advantage for learned purchasing or model scale.

Rolling the four channels by one position reduced both uncalibrated models to 0/384 exact. In a follow-up designed after seeing that failure, eight separately drawn labeled anchors per draw allowed Xavier to select the correct permutation on all three seeds and recover 332/384. This costs 32 verified state outputs per draw. Calibration was not tested on arbitrary transformations or independently confirmed. See [evaluation rows](evaluation.json).

The combined regression run passed 44 tests, including the underlying memory modules. Unit coverage of the individual mechanisms does not imply full joint training. Next compare smaller backbones and calibrated centroid controls with matched evidence costs on unseen sensor transformations. No GPU qualification or sealed research claim is made.
