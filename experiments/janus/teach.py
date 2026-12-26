"""Persistent teaching console. Each accepted example creates a new revision."""
import argparse
import json
from pathlib import Path
from .mind import Janus, load, save, digest


def session(root, identity, commands):
    root.mkdir(parents=True, exist_ok=True)
    versions = sorted(root.glob("????????.json"))
    current = versions[-1] if versions else None
    if current:
        record = load(current)
        mind = Janus.restore(record["mind"])
        if mind.state["identity"] != identity:
            raise ValueError("different learner in this directory")
    else:
        mind = Janus(identity)
    for line in commands:
        fields = line.split()
        if fields == ["quit"]:
            break
        if fields == ["state"]:
            yield mind.state
            continue
        if len(fields) < 3 or fields[0] not in ("teach", "ask", "predict"):
            raise ValueError("teach CUE Y RANKS... | predict CUE RANKS... | ask CUE JSON_POOL | state | quit")
        op, cue = fields[:2]
        if op == "ask":
            pool = json.loads(" ".join(fields[2:]))
            yield dict(question=pool[mind.ask(cue, pool)])
            continue
        x = list(map(int, fields[3 if op == "teach" else 2:]))
        prior = mind.predict(cue, x)
        if op == "predict":
            yield dict(p=prior)
            continue
        old = digest(mind.state)
        event = mind.observe(cue, x, int(fields[2]))
        record = dict(mind=mind.state, command=line.strip(), parent=old,
                      event=event, prior=prior, posterior=mind.predict(cue, x))
        target = root/f"{mind.state['clock']:08}.json"
        if target.exists():
            raise FileExistsError(target)
        save(target, record)
        yield dict(version=mind.state["clock"], event=event, prior=prior,
                   posterior=record["posterior"], edits=mind.state["edits"].copy())


if __name__ == "__main__":
    import sys
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--identity", default="AnRq")
    args = cli.parse_args()
    for response in session(args.directory, args.identity, sys.stdin):
        print(json.dumps(response), flush=True)
