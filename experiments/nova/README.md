# Janus Nova · BALAH DIA-56 to DIA-63

A neural and symbolic learner for binary devices. Give it input-output examples. It generates executable rules, can request more measurements and checks proposed changes against fresh evidence.

## Try it offline

From the extracted kit directory, use Python 3.11 with NumPy and PyTorch installed. No GPU, server, account or data download is required once those libraries are present. The supplied checkpoints are inference weights only.

```powershell
python -m experiments.nova --checkpoint models/demo.pt
python -m experiments.nova --checkpoint models/moments.pt --input switches.json
python -m experiments.nova
python verify_nova.py evidence results/NOVA_SYSTEM.json
```

The first command simulates a hidden 16-switch device. The second accepts your JSON, generates one expression per output and returns predictions, uncertainty flags and portable decision tables. With no checkpoint the same experiment uses the symbolic control. The fourth command independently checks the full 176-task screen and needs only the Python standard library.

The input format is a matrix of binary examples, corresponding labels and new queries. Single-bit labels may be a vector. For multiple bits use one row per example. The optional limit is the maximum number of input wires per head, from 1 through 10. Run a returned Program with its run method. Avoid executing untrusted text. The printed expressions are for inspection.

## Use in Python

```python
import json
from experiments.nova.__main__ import restore
from experiments.nova.engine import generate
from experiments.nova.agent import Agent

model = restore("models/demo.pt")
with open("switches.json") as f:
    rows = json.load(f)
program = generate(model, rows["examples"], rows["labels"])
print([p.source() for p in program.heads])
print(program.run(rows["queries"]) >= 0.5)
agent = Agent(model, capacity=4, window=48)
```

For an active single-output task, call agent.discover(x, y, ask, audit, budget=12). The ask callback accepts a new binary row and returns a bit. The audit callback returns a fresh pair of input and label arrays after both candidates are built. Reserve those examples and a final test set separately. For ongoing learning call agent.observe(row, bit), which returns the prediction made before the label enters memory. Persist agent.state() as JSON and restore with Agent.restore(model, state). The generated programs and active memory are distinct from the neural checkpoint.

## Included material

- models/demo.pt contains the 57,169-weight small-561 network. models/moments.pt contains the separate 10,081-weight interaction arm. The complete screen used both plus the symbolic control.
- JANUS_NOVA.md contains the study, model mathematics, limits, recommendations and Xavier interface. results contains compact metrics. evidence contains synthetic DIA-63 receipts. SHA256.json covers the archive contents except itself.
- The experiments package is standalone. The research directory contains the corresponding tools, tests and protocols for the full BALAH checkout. Training and platform gates require the existing repository dependencies and manuals. The kit does not include the entire Git repository.

## Reproduce in the BALAH checkout

Use a fresh sibling directory. Follow the branch boot gates first. All local experiments are CPU only. Raw files belong outside Git. Run the following from the checkout root in PowerShell. Stop if any command fails.

```powershell
$dir = "../Nova-reproduction"
$env:OMP_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
$env:OPENBLAS_NUM_THREADS="1"
$env:CUDA_VISIBLE_DEVICES="-1"
python -m tools.train_nova $dir
python -m tools.study_nova $dir
python -m tools.audit_nova $dir "$dir/NOVA.json"
python -m tools.revise_nova $dir "$dir/NOVA_REPAIR.json"
python -m tools.grow_nova $dir
python -m tools.audit_nova_growth $dir "$dir/NOVA_GROWTH.json"
python -m tools.admit_nova $dir "$dir/NOVA_ADMISSION.json"
python -m tools.system_nova $dir "$dir/NOVA_SYSTEM.json"
python -m tools.verify_nova $dir "$dir/NOVA_SYSTEM.json"
python -m tools.nova_shapes "$dir/NOVA_SHAPES.json"
python -m pytest -q tests/test_nova.py
```

The 20M and 50M presets support forward execution. No large trained weights or Kaggle notebook are included. Scientific confirmation remains open.
