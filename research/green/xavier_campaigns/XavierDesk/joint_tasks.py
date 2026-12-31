"""Finite real tools. Previews cannot write. Every task output is new and verified."""

import csv
import hashlib
import json
import random
import secrets
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path

from joint_core import effect, forecast_plan, scope
from joint_data import ACTIONS, NAMES
from motion import Motion
from motion_env import KINDS, Machine, make
from workspace import digest, scan, unsafe


def safe_csv(s):
    return (
        "'" + s
        if s.lstrip().startswith(("=", "-", "+", "@"))
        or s.startswith(("\t", "\r", "\n"))
        else s
    )


def summary(rows):
    totals = {}
    for r in rows:
        d = totals.setdefault(r["group"], dict(files=0, bytes=0))
        d["files"] += 1
        d["bytes"] += r["bytes"]
    return totals


def groups(rows):
    copies = defaultdict(list)
    for r in rows:
        copies[r["sha256"]].append(r["name"])
    return list(copies.values())


def checked_json(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, indent=2)
    if json.loads(path.read_text(encoding="utf8")) != obj:
        raise OSError("JSON verification failed")


def snapshot(root):
    if not root or not root.is_dir() or unsafe(root):
        raise ValueError("Choose a local folder first.")
    rows, _ = scan(root, False)
    if not rows or sum(r["bytes"] for r in rows) > 128 * 1024**2:
        raise ValueError(
            "Choose a nonempty folder with at most 128 MiB of eligible files."
        )
    return rows


class Job:
    def __init__(self, request, goals, position, root, output, brain, priority):
        self.goals = sorted(set(goals))
        self.allowed, self.target = scope(self.goals)
        self.request = request
        self.position = position
        self.root = Path(root) if root and self.goals != [6] else None
        self.output = Path(output)
        self.brain = brain
        self.priority = priority
        self.token = secrets.token_hex(16)
        self.expected = snapshot(self.root) if self.goals != [6] else []
        self.actions = []
        self.state = 0
        self.blocked = set()
        self.rows = []
        self.predicted = brain.predicted
        self.plan = self.path()
        if not self.plan:
            raise ValueError(
                "I could not predict a complete path to those outputs. Try fewer goals."
            )

    def path(self):
        return forecast_plan(
            self.state,
            self.target,
            self.predicted,
            self.allowed,
            self.blocked,
            self.priority,
        )

    def preview(self):
        deliverables = [
            NAMES[g] + (f" to {self.position}" if g == 6 else "") for g in self.goals
        ]
        info = (
            f"All {len(self.expected)} eligible top-level files in {self.root}"
            if self.root
            else "Simulation only"
        )
        return dict(
            token=self.token,
            outputs=deliverables,
            goals=self.goals,
            description=info
            + "\nCreate "
            + ", ".join(deliverables)
            + ".\nForecast: "
            + " → ".join(ACTIONS[i] for i in self.plan)
            + f".\nNew output under {self.output}. Includes a verified action log. No original files will be changed.",
        )

    def check(self):
        if self.root and snapshot(self.root) != self.expected:
            raise ValueError("The source changed. Request a new plan.")

    def read(self, r):
        src = self.root / r["name"]
        if unsafe(src) or not src.is_file():
            raise ValueError("Source changed")
        with src.open("rb") as f:
            data = f.read(r["bytes"] + 1)
        if len(data) != r["bytes"] or hashlib.sha256(data).hexdigest() != r["sha256"]:
            raise ValueError("Source content changed.")
        return data

    def perform(self, a, out):
        if a == 0:
            self.rows = snapshot(self.root)
            if self.rows != self.expected:
                raise ValueError("Source changed")
        elif a in (1, 2):
            for r in self.rows:
                p = self.root / r["name"]
                if unsafe(p):
                    raise ValueError("Unsafe source")
                if a == 1:
                    r["sha256"] = digest(p)
                else:
                    h = hashlib.sha256()
                    with p.open("rb") as f:
                        for block in iter(lambda: f.read(65536), b""):
                            h.update(block)
                    r["sha256"] = h.hexdigest()
        elif a == 3:
            table = [["file", "type", "bytes"]] + [
                [safe_csv(r["name"]), r["group"], str(r["bytes"])] for r in self.rows
            ]
            path = out / "inventory.csv"
            with path.open("x", newline="", encoding="utf-8-sig") as f:
                csv.writer(f).writerows(table)
            with path.open(newline="", encoding="utf-8-sig") as f:
                if list(csv.reader(f)) != table:
                    raise ValueError("Bad inventory")
        elif a == 4:
            checked_json(
                out / "duplicates.json", [g for g in groups(self.rows) if len(g) > 1]
            )
        elif a in (5, 6):
            seen = set()
            for r in self.rows:
                if a == 6 and r["sha256"] in seen:
                    continue
                seen.add(r["sha256"])
                parent = out / "By type" / r["group"] if a == 5 else out / "Unique"
                parent.mkdir(parents=True, exist_ok=True)
                file = parent / r["name"]
                with file.open("xb") as f:
                    f.write(self.read(r))
                if digest(file) != r["sha256"]:
                    raise ValueError("Copy verification failed")
        elif a == 7:
            archive = out / "source.zip"
            with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as z:
                for r in self.rows:
                    z.writestr(r["name"], self.read(r))
            with zipfile.ZipFile(archive) as z:
                if z.namelist() != [r["name"] for r in self.rows] or any(
                    hashlib.sha256(z.read(r["name"])).hexdigest() != r["sha256"]
                    for r in self.rows
                ):
                    raise ValueError("Bad archive")
        elif a == 8:
            checked_json(out / "summary.json", summary(self.rows))
        elif a == 9:
            machine = Machine(make(random.choice(KINDS), random.choice((-1, 1))), 5)
            robot = Motion(out, machine)
            robot.agent.predictor = self.brain.motion
            robot.goal = self.position
            robot.run()
            if robot.machine.position != self.position:
                raise ValueError("Robot target not reached.")
            checked_json(
                out / "motion.json",
                dict(
                    goal=self.position,
                    observed=robot.machine.position,
                    trace=[list(r) for r in robot.log],
                ),
            )
        else:
            raise ValueError("Unknown action")

    def run(self, token, unavailable=()):
        if not self.token or token != self.token:
            raise ValueError("The preview is no longer valid.")
        self.token = None
        self.check()
        self.output.mkdir(exist_ok=True, parents=True)
        if unsafe(self.output):
            raise ValueError("Unsafe output")
        final = self.output / ("Plan-" + secrets.token_hex(6))
        with tempfile.TemporaryDirectory(dir=self.output) as tmp:
            out = Path(tmp) / "result"
            out.mkdir()
            for _ in range(20):
                if self.state & self.target == self.target:
                    break
                path = self.path()
                if not path:
                    raise ValueError("No verified route remains. No output published.")
                a = path[0]
                prediction = self.predicted[self.state][a]
                observed = effect(self.state, a)
                event = dict(action=ACTIONS[a], prediction=prediction, state=self.state)
                if a in unavailable or observed == 9:
                    self.blocked.add(a)
                    event.update(result="blocked", observed=9)
                else:
                    try:
                        self.perform(a, out)
                    except OSError:
                        if a != 1:
                            raise
                        self.blocked.add(a)
                        event.update(result="read failed", observed=9)
                    else:
                        self.state |= 1 << observed
                        event.update(result="verified", observed=observed)
                self.actions.append(event)
            if self.state & self.target != self.target:
                raise ValueError("Unfinished plan")
            self.check()
            if self.state & 2:
                if any(
                    unsafe(self.root / r["name"])
                    or digest(self.root / r["name"]) != r["sha256"]
                    for r in self.rows
                ):
                    raise ValueError("Content changed")
            checked_json(
                out / "actions.json", dict(goals=self.goals, actions=self.actions)
            )
            out.rename(final)
        return dict(folder=str(final), actions=self.actions, goals=self.goals)
