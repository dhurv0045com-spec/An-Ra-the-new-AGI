"""Package a reproducible, offline CPU experiment without shipping checkpoints."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    "loom",
    "loops",
    "probes",
    "arena",
    "transfer",
    "analogy",
    "apprentice",
    "induce",
    "elastic",
    "trust",
    "positions",
    "scholar_study",
    "trust_study",
    "selector",
    "selector_study",
    "grouping",
    "group_study",
]


def build():
    cells = []

    def add(text, kind="code"):
        cell = {
            "id": f"selector-{len(cells)}",
            "source": text.strip().splitlines(True),
            "cell_type": kind,
            "metadata": {},
        }
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    add(
        """# AnRq · When do two lessons belong together?

**DIA-09 | Offline CPU experiment** · Python 3.11+ · No weights, GPU or network required.

Run all cells to compare four policies on one mixed history. Two hidden rules rearrange the same eight positions. Can earlier answers reveal which memories belong together? Each policy can ask up to 128 binary questions using at most 1,024 input symbols per lesson. The judge tests the entire finite machine after restarting it.

**Main experiment.** Use ORDER 'mixed' with SEED 2601 and COUNT 8 to reproduce the repeat. Other options are 'fixed' for one rule, 'three' for three or 'unrelated' for a new ordering every time. Set COUNT to 1 for a short demonstration. For a matched-history control, set SHARED to True, SEED to 2801, COUNT to 6 and ORDER to 'mixed'. Each new lesson then starts with both methods seeing the previous unsplit history.

**Earlier experiment.** To test changing lengths instead, select a new SEED to try a different history. Set ORDER to 'blocks', 'shuffle' or 'independent'. Set COUNT to 6 for a larger local run. The published comparisons start at 2001 for blocks and 2101 for shuffle. Independent controls start at 2201 with COUNT set to 3. A single history is a demonstration.""",
        "markdown",
    )
    add("""SEED = 2601
ORDER = "mixed"
COUNT = 1
SHARED = False
grouped = ORDER in ("fixed","mixed","three","unrelated")
assert grouped or ORDER in ("blocks","shuffle","independent")
assert type(COUNT) is int and 1 <= COUNT <= 12
assert type(SEED) is int and SEED > 0""")
    add(
        """## Implementation

This cell contains the source modules as readable strings. The run cell writes them to a temporary directory and runs the local Python interpreter. Only the report is retained in notebook memory.""",
        "markdown",
    )
    files = {
        name: (ROOT / f"experiments/dia03/{name}.py").read_text(encoding="utf8")
        for name in FILES
    }
    add("sources = " + json.dumps(files, indent=1))
    add("""import json
import subprocess
import sys
import tempfile
from pathlib import Path

with tempfile.TemporaryDirectory() as root:
    package = Path(root)/"pilot"
    package.mkdir()
    (package/"__init__.py").touch()
    for name, text in sources.items():
        assert name.isidentifier()
        (package/(name+".py")).write_text(text, encoding="utf8")
    module = "pilot.group_study" if grouped else "pilot.selector_study"
    cmd = [sys.executable, "-m", module, str(SEED), str(COUNT), ORDER, "result.json"]
    if not grouped:
        cmd.append("--confirm")
    elif SHARED:
        cmd.append("--shared")
    subprocess.run(cmd, cwd=root, check=True)
    result = json.loads((Path(root)/"result.json").read_text(encoding="utf8"))""")
    add(
        """## Read the evidence

For the main experiment, **cold** ignores previous trial examples. **Single** estimates one rule from all the examples. **Unsplit** checks for a shared mapping and falls back to Single if none fits. **Group** tries two sets of examples if one mapping fails, then falls back to Single if neither explanation works. Early and late are the first and last eight trials per history.

For the earlier experiment, **Copies** preserves symbol counts. **Elastic** allows length and count changes. **Equal** alternates the two rankings after separating their memories. **Cover8** prefers questions that can test multiple possible triggers per symbol. **Cold cover** uses the same coverage calculation without memories acquired during these scored lessons.

A plus is an exact procedure, an x a wrong write and a dash an unfinished or deferred lesson. Early means a positive reply within six questions. Compare early hits and exact procedures separately. Each strategy keeps its own feedback history.""",
        "markdown",
    )
    add("""for group in ("all","early","late","first_half","last_half","switch","stay"):
    if group not in result["scores"]:
        continue
    print(group.upper())
    print("Policy        Exact      Early   Wrong    Symbols")
    for name,row in result["scores"][group].items():
        score = f'{row["exact"]}/{row["n"]}'
        print(f'{name:<13} {score:<10} {row["early"]:>4} {row["wrong"]:>7} {row["symbols"]:>10}')
    print()
for name,row in result["scores"]["all"].items():
    print(name, row["outcomes"])""")
    add(
        """## Optional local export

Set SAVE to True to keep a JSON file. An existing file is never overwritten.""",
        "markdown",
    )
    add("""SAVE = False
if SAVE:
    destination = Path(f"DIA09-{ORDER}-{SEED}-{COUNT}-shared{SHARED}.json")
    with destination.open("x",encoding="utf8") as f:
        json.dump(result,f,indent=2)
    print(destination.resolve())""")
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


if __name__ == "__main__":
    (ROOT / "notebooks/BALAH_SELECTOR.ipynb").write_text(
        json.dumps(build(), indent=1) + "\n", encoding="utf8"
    )
