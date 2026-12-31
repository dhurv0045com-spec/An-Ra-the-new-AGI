"""Remaining goal combinations on varied synthetic folders, with real neural encoding for every prompt."""

import csv
import itertools
import json
import random
import tempfile
import zipfile
from pathlib import Path

from evaluate_joint import HELD
from joint_agent import Brain
from joint_data import BASE
from joint_language import load_language
from workspace import group


def main():
    random.seed(926)
    brain = Brain(*load_language())
    previous = {
        tuple(r["goals"])
        for r in json.loads((BASE / "joint_final.json").read_text())["trials"]
    }
    records = []
    with tempfile.TemporaryDirectory() as tmp:
        for size in (4, 5, 6):
            for goals in itertools.combinations(range(7), size):
                if goals in previous:
                    continue
                i = len(records)
                source = Path(tmp) / str(i)
                source.mkdir()
                files = {}
                for j in range(1 + (i * 7) % 17):
                    name = f"Note {j} é" + random.choice(
                        [".csv", ".json", ".txt", ".png", ".md"]
                    )
                    content = b"" if i % 4 == 0 else f"{i} {j % (i % 5 + 2)}".encode()
                    (source / name).write_bytes(content)
                    files[name] = content
                parts = [random.choice(HELD[g]) for g in goals]
                random.shuffle(parts)
                request = " then ".join(parts)
                rec = dict(
                    request=request,
                    goals=goals,
                    files=len(files),
                    unique=len(set(files.values())),
                )
                records.append(rec)
                try:
                    job = brain.prepare(request, source, Path(tmp) / "out")
                    if job.goals != list(goals):
                        rec["result"] = "wrong preview"
                        continue
                    block = (
                        [a for a in job.plan if a in (1, 2)][:1] if i % 3 == 0 else []
                    )
                    rec["block"] = block
                    result = job.run(job.token, block)
                except ValueError as e:
                    rec["result"] = str(e)
                    continue
                path = Path(result["folder"])
                if 0 in goals:
                    with (path / "inventory.csv").open(
                        encoding="utf-8-sig", newline=""
                    ) as f:
                        assert {r[0]: int(r[2]) for r in list(csv.reader(f))[1:]} == {
                            n: len(v) for n, v in files.items()
                        }
                if 1 in goals:
                    clusters = {
                        tuple(sorted(n for n, v in files.items() if v == value))
                        for value in set(files.values())
                    }
                    assert {
                        tuple(sorted(row))
                        for row in json.loads((path / "duplicates.json").read_text())
                    } == {g for g in clusters if len(g) > 1}
                if 2 in goals:
                    assert all(
                        (path / "By type" / group(Path(n)) / n).read_bytes() == data
                        for n, data in files.items()
                    )
                if 3 in goals:
                    assert sorted(
                        f.read_bytes() for f in (path / "Unique").iterdir()
                    ) == sorted(set(files.values()))
                if 4 in goals:
                    with zipfile.ZipFile(path / "source.zip") as z:
                        assert {name: z.read(name) for name in z.namelist()} == files
                if 5 in goals:
                    actual = json.loads((path / "summary.json").read_text())
                    assert sum(t["bytes"] for t in actual.values()) == sum(
                        map(len, files.values())
                    )
                    assert sum(t["files"] for t in actual.values()) == len(files)
                if 6 in goals:
                    pos = int(next(p for p in parts if p in HELD[6]).split()[-1])
                    assert (
                        json.loads((path / "motion.json").read_text())["observed"]
                        == pos
                    )
                assert {p.name: p.read_bytes() for p in source.iterdir()} == files
                rec.update(result="verified", steps=len(result["actions"]))
    counts = dict(
        total=len(records),
        verified=sum(r["result"] == "verified" for r in records),
        recoveries=sum(
            bool(r.get("block")) and r["result"] == "verified" for r in records
        ),
    )
    print(counts)
    (BASE / "joint_stress.json").write_text(
        json.dumps(dict(counts=counts, trials=records), indent=2)
    )


if __name__ == "__main__":
    main()
