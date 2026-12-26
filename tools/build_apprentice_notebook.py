"""Build an offline CPU demonstration directly from the learner modules."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build():
    cells = []

    def cell(text, kind="code"):
        row = {
            "id": "lesson-" + str(len(cells)),
            "cell_type": kind,
            "metadata": {},
            "source": text.strip().splitlines(True),
        }
        if kind == "code":
            row.update(outputs=[], execution_count=None)
        cells.append(row)

    def markdown(text):
        cell(text, "markdown")

    code = []
    for name in ("loom", "analogy", "apprentice"):
        src = (ROOT / f"experiments/dia03/{name}.py").read_text(encoding="utf8")
        code.append(
            "\n".join(
                line for line in src.splitlines() if not line.startswith("from .")
            )
        )
    source = "\n\n".join(code)
    markdown(f"""# AnRq · When old lessons change the next question

Run all cells on CPU with Python 3.11+. No packages or network needed. The first exercise runs in memory. The last section is optional and stores lessons locally. This experimental learner accepts deterministic binary answers over two symbols.

**Learner SHA-256** `{hashlib.sha256(source.encode()).hexdigest()}`

The teacher knows the rule. The learner sees the alphabet and the answers to its own questions. The examples test learning within a family that favors insertion of repeated symbols. The demonstration and the larger study use different early lessons. Treat this as a worked example.""")
    cell(source)
    markdown("""## 1 · Teach a few short rules

Each lesson starts a new procedure. The learner can retrieve older procedures after restarting. A consistent program can still be wrong.""")
    cell("""def teach_demo(student, ending, seed):
    query = student.start("rs", seed)
    questions = []
    for i in range(128):
        if student.mind.live["cost"] + len(query) > 1024:
            break
        questions.append(query)
        query = student.answer(int(query.endswith(ending)))
    result = student.finish()
    if "index" not in result:
        student.abandon()
    return result, questions

demo = Apprentice()
for i, ending in enumerate(["rrs","rss","rrrs","rsss","rrrrs","rssss"]):
    print(ending, teach_demo(demo, ending, 37 + i)[0])
checkpoint = demo.snapshot()
assert len(demo.mind.bank) >= 2""")
    markdown("""## 2 · Change the meaning of the symbols

Try a different ENDING and run this cell again. Both learners start the new lesson from scratch, but one can propose informative questions from the earlier bank. The judge checks every string through length 10, including training words. This is a bounded diagnostic. The research harness checks exact finite-machine equivalence separately.""")
    cell("""from itertools import product

ENDING = "ssssssr"
for name, student in [("Earlier skills", Apprentice(checkpoint)), ("Empty", Apprentice())]:
    result, qs = teach_demo(student, ENDING, 51)
    print(name, result)
    print("First questions", qs[:16])
    print("First positive answer", next((i+1 for i,q in enumerate(qs) if q.endswith(ENDING)), None))
    if "index" in result:
        restored = Apprentice(student.snapshot())
        errors = sum(restored.predict(w) != int(w.endswith(ENDING))
                     for n in range(11) for w in map("".join, product("rs", repeat=n)))
        print("Errors through length 10", errors, "of 2047")""")
    markdown("""## 3 · What happens if every answer is zero?

An untested ending gives a second rule consistent with all the answers so far. The learner leaves this lesson open. A genuinely constant rule is also deferred.""")
    cell("""uncertain = Apprentice(checkpoint)
uncertain.start()
for _ in range(64):
    uncertain.answer(0)
status = uncertain.finish()
assert status["status"] == "ambiguous"
print(status)
print("Old procedures retained", len(uncertain.mind.bank))""")
    markdown("""## 4 · Optional private lessons

Set TEACH to True. Have your private rule and evaluation examples ready before starting. Enter 0 or 1, or press Enter to pause. The empty string is a valid question. Rerun this cell to resume from AnRq-apprentice.json. Download that file before leaving a hosted session and restore it in the working directory to continue.

The demo history is excluded. A consistent lesson saves automatically at the budget. For an ambiguous or incomplete lesson, raise BUDGET to investigate or call `owner.abandon()` and then `save()` to discard the pending lesson. Keep a copy of the first attempt. The snapshot contains examples. Use the original Loom notebook for frozen blind scoring.""")
    cell("""from pathlib import Path
TEACH = False
BUDGET = 128
file = Path("AnRq-apprentice.json")
owner = Apprentice(file.read_text(encoding="utf8") if file.exists() else None)
def save():
    pending = file.with_suffix(".pending")
    pending.write_text(owner.snapshot(), encoding="utf8")
    pending.replace(file)

if TEACH:
    if owner.mind.live is None:
        owner.start("rs", 51 + len(owner.mind.bank))
        save()
    while owner.mind.live["queries"] < BUDGET:
        reply = input(f'{owner.mind.live["queries"]+1} / {BUDGET}   {owner.question()!r}   ').strip()
        if not reply:
            break
        if reply in ("0","1"):
            owner.answer(reply)
            save()
    if owner.mind.live["queries"] >= BUDGET:
        print(owner.finish())
        save()
print("Stored procedures", len(owner.mind.bank))""")
    cell("""WORDS = []
INDEX = -1
if WORDS and owner.mind.bank:
    print([(w,owner.predict(w, INDEX)) for w in WORDS])""")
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
    (ROOT / "notebooks/BALAH_APPRENTICE.ipynb").write_text(
        json.dumps(build(), indent=1) + "\n", encoding="utf8"
    )
