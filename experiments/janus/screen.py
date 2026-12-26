"""CPU-only analytical developmental screen. No gradient updates."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
import sys
import subprocess
import platform
from time import perf_counter
import traceback
from zipfile import ZipFile, ZIP_DEFLATED

from .mind import Janus, canonical, digest, save, load
from .world import KINDS, lesson, trial, audit, answer, score, draw
from random import Random

PROFILES = {"smoke": (range(11, 14), 2, (8,)),
            "pilot": (range(81, 85), 2, (10,)),
            "screen": (range(201, 233), 16, (8, 12))}
MODES = ("janus", "fixed", "flat", "invert", "frozen", "active", "verify", "random_check")
STAGES = (0, 1, 4)


def boot(root):
    gates = [("gauntlet", x) for x in ("selfcheck", "calibrate-v4", "calibrate-ivil")]
    gates += [("anra_v5.palantiri", x) for x in (
        "doctor", "shield", "scientific-shield", "level9-shield")]
    for module, gate in gates:
        print("Checking", gate, flush=True)
        with (root/f"{gate}.log").open("wb") as log:
            subprocess.run([sys.executable, "-m", module, gate], check=True,
                           stdout=log, stderr=subprocess.STDOUT)
    subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_janus.py"], check=True)


def stage0():
    from anra_v5.planthir.gauntlet_bridge import GauntletBridge
    from .world import fixture
    report = GauntletBridge.run_v4_stage0_preflight(None, dataset=fixture(), fail_fast=True)
    checks = {v["test_id"]: v["status"] for v in report["verdicts"]}
    if (not report["preflight_passed"] or report["has_adapter_error"] or
            any(checks.get(k) != "PASS" for k in ("D01", "D02", "D03", "D04"))):
        raise RuntimeError(report["verdicts"])
    return checks


def source():
    return digest({p.name: p.read_text(encoding="utf8")
                   for p in Path(__file__).parent.glob("*.py")})


def probe(parent, seed, index, target, n):
    old, new, setup, correction, pool, test = trial(seed, index, target, n)
    audit(setup + [correction[0]] + pool, test)
    before = digest(parent.state)
    cue = "novel"
    branch = Janus.restore(parent.state)
    for x in setup:
        branch.observe(cue, x, answer(old, x))
    known = score(branch, cue, test, old)
    rows = {}
    for mode in MODES:
        fork = Janus.restore(branch.state)
        policy = "janus" if mode in ("active", "verify", "random_check") else mode
        event = fork.observe(cue, *correction, mode=policy)
        one = score(fork, cue, test, new)
        remaining = pool[:]
        decision = None
        for step in range(3):
            checking = step == 0 and mode in ("verify", "random_check") and event == "conflict"
            k = 0
            if checking and mode == "verify":
                k = fork.challenge(branch, cue, remaining)
            elif not checking and mode in ("active", "verify", "random_check"):
                k = fork.ask(cue, remaining)
            x = remaining.pop(k)
            y = answer(new, x)
            if checking:
                decision = fork.checked_update(branch, cue, x, y)
            else:
                fork.observe(cue, x, y, mode=policy)
        four = score(fork, cue, test, new)
        rows[mode] = dict(one=one, four=four, event=event, decision=decision)
    if before != digest(parent.state):
        raise RuntimeError("intervention leaked into lifetime")
    return dict(target=target, width=n, index=index, known=known,
                split=digest([setup, correction, pool, test]), results=rows)


def retained(mind, seed, kind):
    stream = list(lesson(seed, 0, kind))
    seen = {x for _, x, _ in stream}
    rows = draw(Random(f"retention/{seed}"), 6, 32, seen)
    # Rebuild the teacher independently of the learner's inferred rules.
    rng = Random(f"lesson/{seed}/0")
    ring = rng.sample(range(6), 6)
    shift = dict(reverse=0, left=5, right=1, neither=2)[kind]
    scores = []
    for i in range(6):
        pair = ring[(i+shift+1) % 6], ring[(i+shift) % 6]
        scores.append(score(mind, f"door-0-{i}", rows, pair)["acc"])
    return mean(scores)


def lifetime(path, seed, kind, repeats, widths, fingerprint, stop=None):
    key = [fingerprint, seed, kind, repeats, list(widths)]
    mind = Janus(f"{seed}-{kind}")
    job = dict(key=key, stages=[], next_block=0, elapsed=0, complete=False)
    if path.exists():
        job = load(path)
        if job["key"] != key:
            raise ValueError("source or plan changed, use another output directory")
        mind = Janus.restore(job["mind"])
    if job["complete"]:
        return job
    for block in range(job["next_block"], max(STAGES)+1):
        t = perf_counter()
        if block:
            for cue, x, y in lesson(seed, block-1, kind):
                mind.observe(cue, x, y)
        if block in STAGES:
            rows = [probe(mind, seed, i, target, n)
                    for n in widths for i in range(repeats) for target in (*KINDS, "glitch")]
            job["stages"].append(dict(block=block, clock=mind.state["clock"],
                                      edits=mind.state["edits"].copy(),
                                      retained=retained(mind, seed, kind) if block else None,
                                      bytes=len(canonical(mind.state).encode()), rows=rows))
        job.update(next_block=block+1, mind=mind.state, complete=block == max(STAGES),
                   elapsed=job["elapsed"]+perf_counter()-t)
        save(path, job)
        restored = Janus.restore(load(path)["mind"])
        if digest(restored.state) != digest(mind.state):
            raise RuntimeError("state restore mismatch")
        mind = restored
        if block == stop:
            break
    return job


def summarize(paths):
    groups = defaultdict(lambda: defaultdict(list))
    seen = {}
    for path in paths:
        job = load(path)
        _, seed, kind, _, _ = job["key"]
        if not job["complete"]:
            raise ValueError("incomplete trajectory")
        for stage in job["stages"]:
            for r in stage["rows"]:
                key = (seed, r["width"], r["target"], r["index"])
                if seen.setdefault(key, r["split"]) != r["split"]:
                    raise ValueError("unpaired conditions")
                label = f'{stage["block"]}/{r["width"]}/{kind}/{r["target"]}'
                bucket = groups[label][seed]
                vals = r["results"]
                bucket.append({f"{m}_{step}_{metric}": v[step][metric]
                               for m, v in vals.items() for step in ("one", "four")
                               for metric in ("acc", "brier", "confidence")} |
                              dict(initial=r["known"]["acc"],
                                   gain=vals["fixed"]["one"]["brier"]-vals["janus"]["one"]["brier"],
                                   active_gain=vals["janus"]["four"]["brier"]-vals["active"]["four"]["brier"]))
    out = {}
    for label, by_seed in groups.items():
        fields = next(iter(by_seed.values()))[0]
        metrics = {}
        for field in fields:
            samples = [mean(t[field] for t in rows) for rows in by_seed.values()]
            metrics[field] = mean(samples)
            if field in ("gain", "active_gain"):
                metrics[field+"_se"] = stdev(samples)/len(samples)**.5 if len(samples)>1 else None
        out[label] = dict(n=len(by_seed), **metrics)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    seeds, repeats, widths = PROFILES[args.profile]
    root = args.out
    root.mkdir(parents=True, exist_ok=True)
    fingerprint = digest([source(), platform.python_version()])
    if (root/"protocol.json").exists():
        previous = load(root/"protocol.json")
        if previous["source"] != fingerprint or previous["profile"] != args.profile:
            raise ValueError("incompatible output directory")
    boot(root)
    checks = stage0()
    save(root/"protocol.json", dict(profile=args.profile, source=fingerprint, python=sys.version,
                                   stage0=checks, seeds=list(seeds), widths=widths, repeats=repeats,
                                   stages=STAGES, modes=MODES, status="exploratory"))
    plan = [(seed, kind) for seed in seeds for kind in KINDS]
    paths, failures = [], {}
    for seed, kind in plan:
        path = root/f"{seed}-{kind}.json"
        try:
            job = lifetime(path, seed, kind, repeats, widths, fingerprint)
            paths.append(path)
            if len(paths) == 1:
                print(f"First-job projection: {job['elapsed']*len(plan):.0f}s, "
                      f"{path.stat().st_size*len(plan)/1e6:.1f} MB raw. "
                      f"Peak persistent learner {max(v['bytes'] for v in job['stages'])} bytes. "
                      f"Max {max(widths)*(max(widths)-1)} rule weights per new context.")
            print(f"{len(paths)}/{len(plan)} {path.stem}: {job['elapsed']:.2f}s "
                  f"{path.stat().st_size} bytes", flush=True)
        except Exception:
            failures[path.name] = traceback.format_exc()
            print(failures[path.name], flush=True)
            save(root/"failures.json", failures)
    if failures:
        raise RuntimeError("incomplete campaign, see failures.json")
    summary = summarize(paths)
    save(root/"metrics.json", summary)
    with ZipFile(root/"janus.zip", "w", ZIP_DEFLATED) as z:
        for p in list(root.glob("*.log"))+paths+[root/"metrics.json", root/"protocol.json"]:
            z.write(p, p.name)
        z.write("tests/test_janus.py")
        for p in Path(__file__).parent.glob("*.py"):
            z.write(p, "experiments/janus/"+p.name)


if __name__ == "__main__":
    main()
