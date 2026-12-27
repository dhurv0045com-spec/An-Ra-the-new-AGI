"""Build a stand-alone, CPU-only DIA-12 decision viewer from the study modules."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/BALAH_ACTIVE.ipynb"
SOURCE = "218ae51fd04ab5a45ee803c2c72d7ec520b6fe2b"
FILES = (
    "loom",
    "loops",
    "probes",
    "arena",
    "transfer",
    "analogy",
    "apprentice",
    "induce",
    "trust",
    "positions",
    "scholar_study",
    "grouping",
    "adaptive_groups",
    "active",
    "active_study",
    "active_audit",
)

DRIVER = """import json, sys
from pathlib import Path
from pilot.active_study import PANELS, arms, run, world
from pilot.active_audit import score

name, seed = sys.argv[1], int(sys.argv[2])
regime, demo = PANELS[name]
case = world(regime, seed)
records = {m:run(case,seed,m,demo) for m in arms(name)}
scores = {m:score(case,seed,m,demo,r) for m,r in records.items()}
result = {"prior":case.prior, "pool":case.pool, "test":case.test,
          "answers":[case.answer(x) for x in case.test], "records":records, "scores":scores}
Path("result.json").write_text(json.dumps(result), encoding="utf8")
"""


def build():
    cells = []

    def cell(text, kind="code"):
        c = {
            "cell_type": kind,
            "id": f"dia12-{len(cells)}",
            "metadata": {},
            "source": text.strip().splitlines(keepends=True),
        }
        if kind == "code":
            c.update(execution_count=None, outputs=[])
        cells.append(c)

    cell(
        f"""# BALAH · Which three examples would you buy?

One rule rearranges the letters of a word. A second rule can appear without warning. Four known pairs are your starting evidence. You may buy three more examples before predicting eight unfamiliar words.

**Run All** on a Python 3.11 CPU kernel. No network, accelerator, packages or input files required. The notebook runs one teaching history and checks every reply in a fresh local Python process. It uses the DIA-12 source from `{SOURCE}`. The registered study covers 320 independent histories. One example here is for inspection only.

The selector sees the candidate words and earlier paid evidence. Answers, hidden rules and future tests stay with the judge. In the ordinary panels, each purchase costs seven replies including the empty reference plus six guesses. A miss adds no pair. In the demonstration panels a purchase reveals the full answer instead.""",
        "markdown",
    )
    cell("""# Change either setting to explore a new history.
PANEL = "recurring"  # recurring, repeat, stable, rare, independent, recurring_demo, repeat_demo
SEED = 4001
if PANEL not in ("recurring","repeat","stable","rare","independent","recurring_demo","repeat_demo"):
    raise ValueError("Choose a panel from the list above.")
if type(SEED) is not int or SEED < 1:
    raise ValueError("SEED must be a positive integer.")""")
    cell(
        """## Source and execution

The next cell embeds the actual learner and judge. The runner uses a temporary directory, removes it automatically and keeps the transcript in the variable `result`. Changing the seed and rerunning regenerates the same inputs for every strategy.""",
        "markdown",
    )
    files = {
        name: (ROOT / f"experiments/dia03/{name}.py").read_text(encoding="utf8")
        for name in FILES
    }
    cell("sources = " + json.dumps(files, indent=1) + "\ndriver = " + repr(DRIVER))
    cell("""import json
import subprocess
import sys
import tempfile
from pathlib import Path

with tempfile.TemporaryDirectory() as work:
    root = Path(work)
    package = root / "pilot"
    package.mkdir()
    (package / "__init__.py").touch()
    for name, text in sources.items():
        if not name.isidentifier():
            raise ValueError(name)
        (package / (name + ".py")).write_text(text, encoding="utf8")
    (root / "view.py").write_text(driver, encoding="utf8")
    subprocess.run([sys.executable, "view.py", PANEL, str(SEED)], cwd=root, check=True)
    result = json.loads((root / "result.json").read_text(encoding="utf8"))

print(PANEL, SEED)
print("Prior pairs", *(" -> ".join(p) for p in result["prior"]), sep="    ")
print("Teaching pool", *result["pool"])""")
    cell(
        """## Where do the strategies diverge?

**Within** seeks examples that can distinguish positions *if* a purchase yields a pair. **Entropy** seeks the most uncertain answer. **Hit** seeks the easiest positive. **Shape** sees only letter counts. **Random** takes the next word in shuffled order. Scratch removes the prior, frozen ignores new replies, flat pools old evidence, and episodic can only recall an exact input.

The four numbers are correct first guesses out of eight before teaching and after each purchase. The final column checks the saved program on every reachable state pair after restart. It has its own teaching budget. A correct guess and an exact procedure are different outcomes.""",
        "markdown",
    )
    cell("""print(f'{"Strategy":10} {"Three choices":28} {"Top one / 8":13} {"Hits":5} Procedure')
for name, row in result["scores"].items():
    picks = " ".join(row["choices"])
    path = " ".join(str(t["top1"]) for t in row["trajectory"])
    print(f'{name:10} {picks:28} {path:13} {sum(row["positives"]):5} {row["save"]}')""")
    cell(
        """## Inspect the evidence

Set `SHOW` to any listed strategy. The question marks are separate teacher queries. Only positives enter the position memory. A ranking can get worse after a correct acquisition when several rules are competing.""",
        "markdown",
    )
    cell("""SHOW = "within"
trial = result["records"][SHOW]
for i, purchase in enumerate(trial["purchases"], 1):
    reply = purchase["reply"]
    if purchase["queries"]:
        reply = "  ".join(f'{q or "empty"}? {reply[q]}' for q in purchase["queries"])
    print(i, purchase["word"], " -> ", reply)
print()
print("Test       Truth       Prediction   Correct rank after 0, 1, 2, 3 examples")
for j, (x, answer) in enumerate(zip(result["test"], result["answers"])):
    ranks = [r[j].index(answer) + 1 for r in trial["predictions"]]
    print(f'{x}   {answer}    {trial["predictions"][-1][j][0]}     {ranks}')
print("Additional procedure labels", result["scores"][SHOW]["labels"])
print("First distinguishing input for a wrong save", trial["procedure"]["witness"])""")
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
    NOTEBOOK.write_text(
        json.dumps(build(), indent=1) + "\n", encoding="utf8", newline="\n"
    )
