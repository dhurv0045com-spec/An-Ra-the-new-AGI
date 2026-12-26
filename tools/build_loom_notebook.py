"""Generate the standalone teacher notebook. No network, GPU, or installed package required."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULES = ("loom", "loops", "workshop", "reuse", "studio")


def build():
    cells = []

    def cell(kind, text):
        obj = {
            "cell_type": kind,
            "source": text.strip().splitlines(True),
            "id": "loom-" + str(len(cells)),
            "metadata": {},
        }
        if kind == "code":
            obj.update(execution_count=None, outputs=[])
        cells.append(obj)

    code = []
    for name in MODULES:
        s = (ROOT / f"experiments/dia03/{name}.py").read_text(encoding="utf8")
        code.append(
            "\n".join(
                line for line in s.splitlines() if not line.strip().startswith("from .")
            )
        )
    source = "\n\n".join(code)
    key = hashlib.sha256(source.encode()).hexdigest()
    cell(
        "markdown",
        f"""# AnRq · Teach Loom a rule I didn't choose

This notebook runs offline with Python 3.11+. It includes the learner. It needs no GPU.
Pick a private yes/no rule over strings of any length over **two distinct characters** before answering. Keep the rule and test answers outside the learner. A blank string is a valid question. Keep answers consistent.

**Freeze** · Learner source SHA-256 `{key}`. Changing the source begins a new experiment. The teacher and learner share a Python process. Keep the answer key in a separate file or on paper. This process relies on the teacher following the protocol.

The first three cells load the implementation and run a disposable restart check. The last cells are for teaching. Save **AnRq-lessons.json** and **prediction-*.json** before leaving a hosted session. Restore them in your working directory before reopening. The history contains your examples.""",
    )
    cell("code", source)
    cell(
        "code",
        """import tempfile
with tempfile.TemporaryDirectory() as folder:
    demo = Desk(Path(folder)/"test.json")
    q = demo.start()
    for _ in range(40):
        q = demo.answer(int(q.count("u")==q.count("v")))
    demo.finish()
    assert Desk(demo.path).predict("uv"*60)==1
print("Restart check passed. The demo did not train your learner.")""",
    )
    cell(
        "markdown",
        """## 1 · Teach

Set BEGIN to True. Pick an alphabet, or keep u and v. Enter 0 or 1 for each question. Press Enter on an empty response to pause. Rerun the cell to resume. Once 64 labels have been recorded the desk tries to freeze a consistent procedure. Keep the first result, including a failure to fit. To end an unfinished lesson run desk.abandon() in a separate cell. Increasing BUDGET counts as another experiment. A frozen program can still be wrong. Keep the source unchanged for a fair test.""",
    )
    cell(
        "code",
        """BEGIN = False
ALPHABET = "uv"
BUDGET = 64
desk = Desk()
print("Stored procedures",len(desk.mind.bank))
if BEGIN:
    if desk.mind.live is None:
        desk.start(ALPHABET)
    while desk.mind.live["queries"] < BUDGET:
        response=input(f'{desk.mind.live["queries"]+1} / {BUDGET}  {desk.question()!r}  → ').strip()
        if response=="":
            break
        if response in ("0","1"):
            desk.answer(response)
    if desk.mind.live["queries"]>=BUDGET:
        print(desk.finish())""",
    )
    cell(
        "markdown",
        """## 2 · Freeze predictions

Provide fresh inputs only. Include close counterexamples to the simplest wrong explanation, both possible answers and lengths beyond the teaching examples. No answer key enters this step. To revisit an older skill, set INDEX to its number, starting at 0.""",
    )
    cell(
        "code",
        """WORDS = []
INDEX = -1
if WORDS:
    receipt=desk.blind(WORDS,INDEX)
    print("Saved",receipt)""",
    )
    cell(
        "markdown",
        """## 3 · Grade

Now supply the true 0/1 answers in the same order. The second score comes from a procedure fitted to the same questions without prior program contents. It shares the question policy. A test failure is evidence to preserve. New teaching goes into a separate revision.""",
    )
    cell(
        "code",
        """GOLD = []
# After a restart, set receipt to the saved filename here before grading.
if GOLD:
    print(grade(receipt,GOLD))""",
    )
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "name": "python3",
                "language": "python",
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


if __name__ == "__main__":
    nb = build()
    env = {}
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            exec(compile("".join(c["source"]), c["id"], "exec"), env)  # noqa: S102
    (ROOT / "notebooks/BALAH_LOOM.ipynb").write_text(
        json.dumps(nb, indent=1) + "\n", encoding="utf8"
    )
