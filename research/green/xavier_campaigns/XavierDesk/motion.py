"""Outcome-only inference, active exploration and a bounded library of observed dynamics."""

import hashlib
import json
import random
import re
from collections import deque
from functools import lru_cache
from pathlib import Path

from motion_env import GAINS, KINDS, MOVES, Machine, make, unseen


@lru_cache(maxsize=1)
def weights():
    return json.loads(Path(__file__).with_name("motion_weights.json").read_text())


def neural_map(obs):
    w = weights()
    active = [11 * key + dest for key, dest in obs.items()]
    x = [
        max(0, b + sum(row[i] for i in active))
        for row, b in zip(w["0.weight"], w["0.bias"])
    ]
    hidden = [
        max(0, b + sum(a * y for a, y in zip(row, x)))
        for row, b in zip(w["2.weight"], w["2.bias"])
    ]
    chosen = [(i, y) for i, y in enumerate(hidden) if y]
    scores = [
        b + sum(row[i] * y for i, y in chosen)
        for row, b in zip(w["4.weight"], w["4.bias"])
    ]
    return [
        max(range(11), key=scores[i : i + 11].__getitem__) for i in range(0, 484, 11)
    ]


def route(start, goal, table, frontier=False):
    queue = deque([(start, [])])
    visited = {start}
    while queue:
        at, path = queue.popleft()
        if not frontier and at == goal:
            return path
        for i in range(4):
            key = at * 4 + i
            if key not in table:
                if frontier:
                    return path + [i]
                continue
            nxt = table[key]
            if nxt not in visited:
                visited.add(nxt)
                queue.append((nxt, path + [i]))
    return None


class MapStore:
    def __init__(self, folder):
        self.folder = Path(folder) / "Motion"
        self.folder.mkdir(parents=True, exist_ok=True)

    def load(self):
        maps = {}
        for file in sorted(self.folder.glob("*.map"))[:64]:
            blob = file.read_bytes()
            if (
                len(blob) == 44
                and all(b < 11 or b == 255 for b in blob)
                and hashlib.sha256(blob).hexdigest() == file.stem
            ):
                maps[file.stem] = list(blob)
        return maps

    def keep(self, obs):
        if not obs:
            return "No observations to save."
        blob = bytes(obs.get(i, 255) for i in range(44))
        key = hashlib.sha256(blob).hexdigest()
        maps = self.load()
        if key in maps:
            return "I already know this mapping."
        if len(maps) >= 64:
            return "Memory is full. I left every earlier mapping intact."
        file = self.folder / (key + ".map")
        with file.open("xb") as f:
            f.write(blob)
        if file.read_bytes() != blob:
            raise OSError("Map readback failed")
        return f"Saved and verified {len(obs)} transitions. {44 - len(obs)} remain unknown."


class Learner:
    def __init__(self, maps, use_net=True):
        self.maps = maps
        self.obs = {}
        self.use_net = use_net
        self.predictor = neural_map
        self.misses = 0
        self.compatible = True
        self.revisions = 0
        self.cached = None

    def infer(self):
        if self.cached is not None:
            return self.cached
        matches = [
            m for m in self.maps.values() if all(m[k] == v for k, v in self.obs.items())
        ]
        if len(self.obs) >= 3 and len(matches) == 1:
            forecast = {k: v for k, v in enumerate(matches[0]) if v != 255}
            reason = "a matching saved map"
        elif self.use_net and self.obs and self.misses < 4 and self.compatible:
            forecast = dict(enumerate(self.predictor(self.obs)))
            reason = "a neural forecast"
        else:
            forecast = {}
            reason = "observations only"
        forecast.update(self.obs)
        self.cached = (forecast, reason)
        return self.cached

    def learn(self, k, y, expected):
        if k in self.obs and self.obs[k] != y:
            self.obs.clear()
            self.misses = 0
            self.revisions += 1
        if expected is not None and y != expected:
            self.misses += 1
        self.obs[k] = y
        self.compatible = all(
            weights()["support"][key][dest] for key, dest in self.obs.items()
        )
        self.cached = None

    def decide(self, at, goal, explore=False):
        if explore:
            path = route(at, goal, self.obs, True)
            return (path[0] if path else None), "gathering evidence"
        known = route(at, goal, self.obs)
        if known:
            return known[0], "an observed path"
        forecast, source = self.infer()
        path = route(at, goal, forecast)
        if path:
            return path[0], source
        return self.decide(at, goal, True)


class Motion:
    def __init__(self, folder, machine=None, use_net=True):
        self.store = MapStore(folder)
        self.agent = Learner(self.store.load(), use_net)
        self.machine = machine or Machine(
            make(random.choice(KINDS), random.choice(GAINS)), 5
        )
        self.goal = 9
        self.log = []
        self.paused = False

    def intro(self):
        return "I control a simulated robot at position 5. I can see where it lands, but I have to learn how it moves. Ask me to reach 9, learn this world, try a new world, revisit a saved world or exit motion."

    def status(self):
        return f"At {self.machine.position}, aiming for {self.goal}. I observed {len(self.agent.obs)} of 44 moves. I have {len(self.agent.maps)} saved maps. I revised my observations {self.agent.revisions} times."

    def step(self, explore=False):
        if self.paused:
            return "Paused."
        x = self.machine.position
        if x == self.goal and not explore:
            return "Target already observed."
        i, source = self.agent.decide(x, self.goal, explore)
        if i is None:
            return "No reachable unexplored move or known route."
        key = 4 * x + i
        pred = self.agent.obs.get(key) if explore else self.agent.infer()[0].get(key)
        y = self.machine.act(i)
        self.agent.learn(key, y, pred)
        self.log.append((x, MOVES[i], pred, y, source))
        expect = f"expected {pred}, " if pred is not None else ""
        return f"From {x} I tried {MOVES[i]:+d} using {source}, {expect}observed {y}."

    def run(self, explore=False):
        self.paused = False
        before = len(self.log)
        for _ in range(600 if explore else 60):
            if explore and len(self.agent.obs) == 44:
                break
            if not explore and self.machine.position == self.goal:
                break
            old = len(self.log)
            self.step(explore)
            if len(self.log) == old:
                break
        if explore:
            result = self.store.keep(self.agent.obs)
            self.agent.maps = self.store.load()
            self.agent.cached = None
        else:
            result = (
                "Target reached and observed."
                if self.machine.position == self.goal
                else "I could not verify success."
            )
        return f"{result} {len(self.log) - before} actions. " + self.status()

    def ask(self, text):
        q = text.lower().strip().rstrip(".!?")
        if q in ("pause", "stop", "cancel", "wait"):
            self.paused = True
            return "Paused."
        if q in ("why", "plan", "what next"):
            if self.goal == self.machine.position:
                return "I already observed the requested position."
            i, source = self.agent.decide(self.machine.position, self.goal)
            return (
                "I would try " + str(MOVES[i]) + " based on " + source + "."
                if i is not None
                else "No route found."
            )
        if q in ("history", "show your work"):
            return (
                "\n".join(
                    f"{x} move {a:+d}, forecast {p}, saw {y} using {s}"
                    for x, a, p, y, s in self.log[-12:]
                )
                or "No actions yet."
            )
        if q in ("status", "where are you"):
            return self.status()
        if q in ("step", "next"):
            return self.step()
        if q in ("continue", "go", "resume", "run"):
            return self.run()
        if q in (
            "learn this world",
            "learn the rules",
            "explore",
            "map this world",
            "teach yourself",
        ):
            return self.run(True)
        if q in (
            "new world",
            "try a new world",
            "change world",
            "revisit a saved world",
            "revisit",
            "random world",
        ):
            if "revisit" in q:
                if not self.agent.maps:
                    return "Learn a world first."
                full = [m for m in self.agent.maps.values() if 255 not in m]
                if not full:
                    return "Only partial maps are saved. Learn a random world for a complete simulation."
                table = random.choice(full)
            elif q == "random world":
                table = unseen(random.getrandbits(32))
            else:
                table = make(random.choice(KINDS), random.choice(GAINS))
            self.agent = Learner(self.store.load())
            self.machine = Machine(table, 5)
            self.log = []
            return self.intro()
        m = re.fullmatch(
            r"(?:can you |could you |please )?(?:reach|go to|move to|take me to|get to|target|goal) (?:position )?(10|[0-9])",
            q,
        )
        if m:
            self.goal = int(m[1])
            return self.run()
        return None
