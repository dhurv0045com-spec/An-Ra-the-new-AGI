"""Janus revision study 02. Reuse completed lifetimes and buy three labels."""
from collections import defaultdict
import argparse
from pathlib import Path
import platform
from statistics import mean, stdev
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED

from .janus.mind import Janus, digest, load, save
from .janus.screen import PROFILES, boot, source, stage0
from .janus.world import KINDS, answer, audit, score, trial


def provisional(previous, changed, cue, mass):
    """Mix context weights on the first conflict. Never write to either parent."""
    if not 0 < mass < 1:
        raise ValueError("mass must be interior")
    obj = Janus.restore(changed.state)
    entry = obj.state["contexts"][cue]
    stable = previous.state["contexts"][cue]["p"]
    edited = entry["p"]
    a, b = sum(stable), sum(edited)
    if any(u and v for u, v in zip(stable, edited)):
        raise ValueError("expected conflicting evidence")
    entry["p"] = [mass*u/a + (1-mass)*v/b for u, v in zip(stable, edited)]
    # A stable rule resolving after a provisional error is not a new edit.
    # Disposable evaluation fork, no shared learning during follow-ups.
    entry["origin"] = None
    return obj


POLICIES = ("active", "verify", "joint", "joint_random", "joint_half", "joint_flat")


def evaluate(mind, seed, i, target, n):
    raw = trial(f"joint-v1/{seed}", i, target, n)
    old, new, setup, correction, pool, test = raw
    audit(setup + [correction[0]] + pool, test)
    prior = Janus.restore(mind.state)
    cue = "joint"
    for x in setup:
        prior.observe(cue, x, answer(old, x))
    predictions = {}
    for name in POLICIES:
        branch = Janus.restore(prior.state)
        event = branch.observe(cue, *correction, mode="flat" if name == "joint_flat" else "janus")
        conflict = event in ("conflict", "resolved")
        if name.startswith("joint") and conflict:
            branch = provisional(prior, branch, cue, .5 if name == "joint_half" else .2)
        remain = pool.copy()
        queries = []
        for step in range(3):
            check = name == "verify" and step == 0 and event == "conflict"
            if check:
                k = branch.challenge(prior, cue, remain)
            elif name == "joint_random":
                k = 0
            else:
                k = branch.ask(cue, remain)
            x = remain.pop(k)
            queries.append(pool.index(x))
            label = answer(new, x)
            if check:
                branch.checked_update(prior, cue, x, label)
            else:
                branch.observe(cue, x, label)
        predictions[name] = dict(**score(branch, cue, test, new), queries=queries)
    return dict(target=target, index=i, width=n, trials=predictions,
                split=digest([setup, correction, pool, test]))


def summarize(rows):
    samples = defaultdict(lambda: defaultdict(list))
    for history, seed, row in rows:
        for scope in ("all", history):
            samples[f"{row['width']}/{scope}/{row['target']}"][seed].append(row["trials"])
    out = {}
    for name, seeds in samples.items():
        stats = {}
        for mode in POLICIES:
            for field in ("acc", "brier"):
                stats[f"{mode}_{field}"] = mean(mean(v[mode][field] for v in group)
                                                for group in seeds.values())
            gain = [mean(v[mode]["brier"]-v["joint"]["brier"] for v in group)
                    for group in seeds.values()]
            stats[f"vs_{mode}"] = mean(gain)
            stats[f"vs_{mode}_se"] = stdev(gain)/len(gain)**.5
        out[name] = stats
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    protocol = load(root/"protocol.json")
    seeds, repeats, widths = PROFILES[protocol["profile"]]
    token = digest([source(), platform.python_version()])
    if token != protocol["source"]:
        raise ValueError("parent implementation changed")
    boot(root)
    checks = stage0()
    folder = root/"joint"
    folder.mkdir(exist_ok=True)
    fingerprint = digest(Path(__file__).read_text(encoding="utf8"))
    results, files, failed = [], [], {}
    for seed in seeds:
        for history in KINDS:
            path = folder/f"{seed}-{history}.json"
            try:
                parent = load(root/path.name)
                if not parent["complete"] or parent["key"] != [token, seed, history, repeats, list(widths)]:
                    raise ValueError("wrong lifetime")
                key = [fingerprint, digest(parent["mind"])]
                if not path.exists():
                    t = perf_counter()
                    mind = Janus.restore(parent["mind"])
                    rows = [evaluate(mind, seed, i, target, n)
                            for n in widths for i in range(repeats) for target in (*KINDS, "glitch")]
                    if digest(mind.state) != key[1]:
                        raise RuntimeError("probe mutated the parent")
                    save(path, dict(key=key, rows=rows, seconds=perf_counter()-t))
                result = load(path)
                if result["key"] != key or len(result["rows"]) != len(widths)*repeats*5:
                    raise ValueError("incompatible follow-up result")
                files.append(path)
                results.extend((history, seed, row) for row in result["rows"])
                print(f"Joint {len(files)}/{4*len(seeds)}", flush=True)
            except Exception as exc:
                failed[path.name] = repr(exc)
    if failed:
        raise RuntimeError(failed)
    save(folder/"metrics.json", dict(stage0=checks, parent=token, source=fingerprint,
                                    profile=protocol["profile"], metrics=summarize(results)))
    with ZipFile(root/"joint.zip", "w", ZIP_DEFLATED) as z:
        for p in files+[folder/"metrics.json"]:
            z.write(p, "joint/"+p.name)
        z.write("experiments/janus_joint.py")
        z.write("tests/test_janus_joint.py")


if __name__ == "__main__":
    main()
