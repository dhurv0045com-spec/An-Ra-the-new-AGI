"""Live policy tests and a restart test. No hidden family labels reach the learner."""

import json
import random
import tempfile
from pathlib import Path
from statistics import mean

from motion import MapStore, Motion, route
from motion_env import GAINS, KINDS, Machine, make, unseen

BASE = Path(__file__).resolve().parent


def evaluate(tables, folder, net, seed=414):
    rng = random.Random(seed)
    solved = within = trials = attempts = unreachable = 0
    for table in tables:
        for start in (2, 5, 8):
            for goal in rng.sample([g for g in range(11) if g != start], 4):
                shortest = route(start, goal, dict(enumerate(table)))
                if not shortest:
                    unreachable += 1
                    continue
                trials += 1
                m = Motion(folder, Machine(table, start), net)
                m.goal = goal
                for _ in range(16):
                    if m.machine.position == goal:
                        break
                    m.step()
                success = m.machine.position == goal
                solved += success
                within += int(success and len(m.log) <= 5)
                attempts += len(m.log)
    return dict(
        trials=trials,
        unreachable=unreachable,
        solved=solved,
        within_five=within,
        actions=attempts,
    )


def main():
    trained = [make(k, g) for k in KINDS for g in GAINS]
    new = [make(k, g) for k in KINDS for g in (-3, 3)]
    novel = [unseen(i) for i in range(10)]
    data = json.loads((BASE / "motion_training.json").read_text())
    results = {}
    for replay in (False, True):
        runs = [r for r in data["runs"] if r["replay"] == replay]
        results["replay" if replay else "no_replay"] = dict(
            final_old=mean(mean(r["accuracy"][-1][:3]) for r in runs),
            drop=mean(mean(r["forgetting"]) for r in runs),
        )
    with tempfile.TemporaryDirectory() as folder:
        for title, group in (
            ("trained_maps", trained),
            ("new_speed", new),
            ("novel", novel),
        ):
            results[title] = {}
            for net in (False, True):
                results[title]["neural" if net else "explore"] = evaluate(
                    group, folder, net
                )
        for title, group in (
            ("fresh_trained", trained),
            ("fresh_speed", new),
            ("fresh_novel", [unseen(i) for i in range(201, 211)]),
        ):
            results[title] = {}
            for net in (False, True):
                results[title]["neural" if net else "explore"] = evaluate(
                    group, folder, net, 709
                )
        for table in trained:
            Motion(folder, Machine(table, 5)).run(True)
        old = MapStore(folder).load()
        for table in novel:
            Motion(folder, Machine(table, 5)).run(True)
        reloaded = MapStore(folder).load()
        results["retention"] = dict(
            original=len(old),
            after=len(reloaded),
            preserved=sum(reloaded.get(k) == v for k, v in old.items()),
            partial=sum(255 in v for v in reloaded.values()),
        )
        results["novel_after_learning"] = evaluate(novel, folder, True)
        results["trained_after_learning"] = evaluate(trained, folder, True)
    (BASE / "motion_results.json").write_text(json.dumps(results, indent=2))
    print(results)


if __name__ == "__main__":
    main()
