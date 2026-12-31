"""Single-writer, resumable DIA-41 interviews. Predict and audit are separate steps."""

import argparse
import json
from pathlib import Path
import secrets

from experiments.dia03.loom import digest
from experiments.dia41 import Tracker
from tools.discover_dia33 import explain
from tools.interview_dia37 import interview
from tools.query_dia34b import save
from tools.target_dia41 import pick
from tools.cost_dia41 import MODES, action

AUDIT_MODES = ("random", *MODES)


def read_state(root):
    path = root / "trust.json"
    if not path.exists():
        return dict(version=1, pending=None, completed={})
    state = json.loads(path.read_bytes())
    if state["version"] != 1:
        raise ValueError("unknown memory format")
    return state


def predict(
    root, case_id, source, examples, answer, *, pool=None, seed=37, mode="random"
):
    """Commit the route from prior bits, then publish a rule before requesting a check."""
    if (
        not isinstance(case_id, str)
        or not case_id
        or not isinstance(source, str)
        or not source
    ):
        raise ValueError("case ID and source are required")
    if mode not in AUDIT_MODES:
        raise ValueError("unknown audit mode")
    state = read_state(root)
    key = digest([case_id, source, examples, pool, seed, mode])
    if state["completed"] and state["mode"] != mode:
        raise ValueError("use separate memory for each audit mode")
    if case_id in state["completed"]:
        old = state["completed"][case_id]
        if key != old["key"]:
            raise ValueError("case ID already used")
        return old["decision"]
    pending = state["pending"]
    if pending:
        if pending["key"] != key:
            raise ValueError("resume or audit the pending interview first")
        if "decision" in pending:
            return pending["decision"]
    else:
        tracker = Tracker(
            (v["source"], v["miss"] if "miss" in v else v["warning"])
            for v in state["completed"].values()
        )
        pending = dict(
            key=key,
            case_id=case_id,
            source=source,
            route=tracker.choices(source)["recent"],
        )
        state.update(mode=mode, pending=pending)

    # Existing interviews atomically save every paid reply. Reserve the
    # current case only after input validation, when the first prompt opens.
    def ask(x):
        save(root / "trust.json", state)
        return answer(x)

    result = interview(
        examples,
        ask,
        pool=pool,
        seed=seed,
        checkpoint=root / (key + ".json"),
        policy="learned",
    )
    late = [(q["x"], q["y"]) for q in result["questions"][-4:-1]]
    guard, learned = result["guard_postfix"], result["postfix"]
    program = guard if pending["route"] == "guard" else learned
    start = secrets.randbelow(3)
    index = pick(guard, learned, late, start) if mode != "random" else start
    x, y = late[index]
    feedback = "audit" if mode == "random" else action(mode, guard, learned, x, y)
    pending["observed"] = y
    pending["decision"] = dict(
        case_id=case_id,
        source=source,
        selector=pending["route"],
        postfix=program,
        expression=explain(program),
        observations=result["observations"],
        requires_audit=feedback == "audit",
    )
    if feedback == "audit":
        pending["decision"].update(audit_input=x, audit_observation=33 + index)
    else:
        pending["warning"] = int(feedback == "warn")
        pending["decision"].update(unverified_warning=bool(pending["warning"]))
        state["completed"][case_id] = pending
        state["pending"] = None
    save(root / "trust.json", state)
    return pending["decision"]


def audit(root, case_id, label):
    """One trusted binary reply. Repeated submission cannot append new history."""
    if type(label) is not int or label not in (0, 1):
        raise ValueError("audit requires an integer bit")
    state = read_state(root)
    if case_id in state["completed"]:
        old = state["completed"][case_id]
        if "warning" in old:
            raise ValueError("this decision did not request an audit")
        if int(label != old["observed"]) != old["miss"]:
            raise ValueError("conflicting audit")
        return old["miss"]
    pending = state["pending"]
    if not pending or pending["case_id"] != case_id or "decision" not in pending:
        raise ValueError("commit a decision for this case first")
    pending["miss"] = int(label != pending["observed"])
    state["completed"][case_id] = pending
    state["pending"] = None
    save(root / "trust.json", state)
    return pending["miss"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("memory", type=Path)
    parser.add_argument("case_id")
    commands = parser.add_subparsers(dest="command", required=True)
    predict_args = commands.add_parser("predict")
    predict_args.add_argument("source")
    predict_args.add_argument("examples", type=Path)
    predict_args.add_argument("--pool", type=Path)
    predict_args.add_argument("--mode", choices=AUDIT_MODES, default="random")
    commands.add_parser("audit").add_argument("label", type=int, choices=(0, 1))
    args = parser.parse_args()
    if args.command == "predict":

        def ask_user(x):
            while True:
                response = input(f"Output at {x} ({x:08b}) [0/1]? ").strip()
                if response in ("0", "1"):
                    return int(response)

        result = predict(
            args.memory,
            args.case_id,
            args.source,
            json.loads(args.examples.read_bytes()),
            ask_user,
            pool=json.loads(args.pool.read_bytes()) if args.pool else None,
            mode=args.mode,
        )
    else:
        result = dict(disagreement=audit(args.memory, args.case_id, args.label))
    print(json.dumps(result, indent=2))
