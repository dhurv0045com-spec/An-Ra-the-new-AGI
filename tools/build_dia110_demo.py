"""Package a minimal offline replay notebook with a trained Janus agent."""

import base64
import hashlib
import io
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent / "Janus-110"


def cell(kind, text):
    item = {"cell_type": kind, "source": text.splitlines(True), "metadata": {}}
    if kind == "code":
        item.update(outputs=[], execution_count=None)
    return item


def build():
    files = ["__init__", "dia102_benchmark", "dia106", "dia108", "dia109"]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as package:
        for filename in files:
            rel = f"janus_nova_three/{filename}.py"
            package.write(ROOT / rel, rel)
        package.write(OUT / "janus110-7.pt", "model.pt")
    raw = buf.getvalue()
    sha = hashlib.sha256(raw).hexdigest()
    init = f"""import base64, hashlib, io, sys, tempfile, zipfile
from pathlib import Path
import torch
torch.set_num_threads(1)
data = base64.b85decode({base64.b85encode(raw).decode()!r})
assert hashlib.sha256(data).hexdigest() == '{sha}'
directory = tempfile.TemporaryDirectory()
with zipfile.ZipFile(io.BytesIO(data)) as archive:
    archive.extractall(directory.name)
sys.path.insert(0,directory.name)
from janus_nova_three.dia108 import PersistentTrace
from janus_nova_three.dia109 import JanusAgent, Route, interact
ck = torch.load(Path(directory.name)/'model.pt', map_location='cpu',weights_only=True)
agent = JanusAgent().eval()
agent.load_state_dict(ck['state_dict'],strict=True)
print('DIA-110 pilot',sum(p.numel() for p in agent.parameters()),'parameters')
"""
    memory = """# Use three-letter names and values from 0 to 3.
trace = PersistentTrace(agent.reader)
for row in ['abc=1;def=2', ';abc = 3', ';abc-', ';abc+']:
    trace.append(row)
    prediction = trace.query('abc').argmax().item()
    print(row, ' -> abc', ('0','1','2','3','NONE')[prediction])
"""
    episode = """# Change the seed for another world. Each test costs 0.045.
episode = interact(agent, Route(11099,2,'DEV_STRESS'))
for e in episode['trace']:
    print('Lock', e['lock'], 'sensor', e['sensor'], 'key', e['query'],
          'read', round(e['read'],3), 'belief',round(e['prior'],3),'->',round(e['posterior'],3))
print({k:v for k,v in episode.items() if k!='trace'})
"""
    cells = [
        cell(
            "markdown",
            "# Janus | DIA-110 live pilot\nRun top to bottom in a fresh Python kernel with PyTorch. The notebook embeds the seed 7 weights and code. It uses no network or GPU.\n\nThe reader receives a query, a three-byte name and a short byte history. The planner knows the action set, costs and route composition. The model learns noisy sensor likelihoods. These are bounded synthetic tasks.",
        ),
        cell("code", init),
        cell(
            "markdown",
            "## Read a changing memory\nThe expected sequence is 1, 3, NONE, 3. Try asking about def instead.",
        ),
        cell("code", memory),
        cell(
            "markdown",
            "## Decide whether a route is open\nThe agent can pay for tests before attempting the route or declaring it blocked. The returned trace records actual predictions. A false decision is possible.",
        ),
        cell("code", episode),
    ]
    notebook = {
        "cells": cells,
        "nbformat": 4,
        "nbformat_minor": 4,
        "metadata": {
            "kernelspec": {
                "name": "python3",
                "display_name": "Python 3",
                "language": "python",
            }
        },
    }
    (OUT / "JANUS_DIA110_DEMO.ipynb").write_text(
        json.dumps(notebook, indent=1), encoding="utf8"
    )


if __name__ == "__main__":
    build()
