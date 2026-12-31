"""DIA-37 through DIA-40 interview from 24 initial examples or a saved 32-example prefix."""

import argparse
import json
from pathlib import Path
import random

from experiments import dia34, dia38, dia39, dia40
from tools.discover_dia33 import explain
from tools.query_dia34b import save
from tools.query_dia37 import interview as complete
from tools.verify_dia38 import candidates, verify


VERIFY_POLICIES = tuple(m for m in dia39.ARMS if m != "guard")
POLICIES = ("active", "review", "guard", "learned", *VERIFY_POLICIES)


def interview(
    examples,
    answer,
    *,
    pool=None,
    seed=37,
    checkpoint=None,
    policy="active",
    verify_extra=False,
):
    if policy not in POLICIES:
        raise ValueError("unknown interview policy")
    if verify_extra and policy != "guard":
        raise ValueError("additional verification requires guard")
    examples = [list(pair) for pair in examples]
    if len(examples) not in (24, 32) or any(
        type(x) is not int or not 0 <= x < 256 or type(y) is not int or y not in (0, 1)
        for x, y in examples
    ):
        raise ValueError("expected 24 initial examples or 32 including eight answers")
    seen = {x for x, _ in examples}
    if len(seen) != len(examples):
        raise ValueError("duplicate example")
    if pool is None:
        available = [x for x in range(256) if x not in seen]
        pool = random.Random(seed).sample(available, 160 - len(examples))
    pool = list(pool)
    needed = 36 - len(examples)
    if (
        len(pool) < needed
        or len(set(pool)) != len(pool)
        or any(type(x) is not int or x in seen or not 0 <= x < 256 for x in pool)
    ):
        raise ValueError("expected distinct unseen inputs")
    identity = dict(
        version="DIA40-learned-1"
        if policy == "learned"
        else f"DIA39-{policy}-1"
        if policy in VERIFY_POLICIES
        else "DIA38-guard-1"
        if policy == "guard"
        else "DIA37-1",
        examples=examples,
        pool=pool,
    )
    old = []
    if checkpoint is not None and checkpoint.exists():
        data = json.loads(checkpoint.read_bytes())
        if data.get("identity") != identity:
            raise ValueError("different interview")
        old = data["answers"]
        if not isinstance(old, list) or len(old) > needed + int(verify_extra):
            raise ValueError("invalid transcript")
    replies = []

    def ask(x):
        i = len(replies)
        if i < len(old):
            if old[i]["x"] != x:
                raise ValueError("question drift")
            y = old[i]["y"]
        else:
            y = answer(x)
        if type(y) is not int or y not in (0, 1):
            raise ValueError("answer must be a binary integer")
        replies.append(dict(x=x, y=y))
        if checkpoint is not None and i >= len(old):
            save(checkpoint, dict(identity=identity, answers=replies))
        return y

    prefix = examples + [[x, ask(x)] for x in pool[: needed - 4]]
    mask = dia34.bits(x for x, _ in prefix)
    labels = dia34.bits(x for x, y in prefix if y)
    purchased = dia34.bits(x for x, _ in prefix[24:])
    extra = {}
    if policy == "active":
        _, result, _ = complete(mask, labels, purchased, pool[needed - 4 :], ask)
        (expr, used, table), n, _ = result
    elif policy == "learned":
        state = dia39.prepare(mask, labels, pool[needed - 4 :], ask)
        decision = dia40.decide(state, ask)
        expr = decision["programs"]["learned"]
        guard = decision["programs"]["guard"]
        table = dia38.scalar(expr)
        used = sum(1 << int(ch) for ch in set(expr) if ch.isdigit())
        n = 5 * dia38.PROPOSALS
        extra = dict(
            policy=policy,
            guard_rule=explain(guard),
            guard_postfix=guard,
            changed=table != dia38.scalar(guard),
            candidates=len(decision["options"]),
            coefficients=dia40.PARAMETERS,
        )
    elif policy in VERIFY_POLICIES:
        state = dia39.prepare(mask, labels, pool[needed - 4 :], ask)
        decision = dia39.finish(state, policy, ask)
        if len(replies) < len(old):
            raise ValueError("unused verification answer")
        expr = decision["program"]
        table = dia38.scalar(expr)
        used = sum(1 << int(ch) for ch in set(expr) if ch.isdigit())
        n = 4 * dia38.PROPOSALS
        x = decision["x"]
        question = None if x is None else dict(x=x, y=decision["y"])
        extra = dict(
            policy=policy,
            before_verification=explain(state.incumbent),
            verification=question,
            changed=table != dia38.scalar(state.incumbent),
            candidates_before_check=len(state.survivors),
            rechecked=x in dict(state.history),
            stopped_at_35=x is None,
        )
    else:
        history, points, initial_rules = dia38.session(
            mask, labels, pool[needed - 4 :], policy, ask
        )
        decision = points[-1]
        expr = decision["reviewed"]
        detail = {}
        if verify_extra:
            viable = candidates(initial_rules, history)
            remaining = [x for x in pool if x not in {q["x"] for q in replies}]
            before = expr
            expr, question = verify(viable, remaining, expr, "targeted", ask)
            if len(replies) < len(old):
                raise ValueError("unused verification answer")
            detail = dict(verification=question, before_verification=explain(before))
            if question:
                detail["candidates_after_check"] = sum(
                    t >> question["x"] & 1 == question["y"] for _, _, t in viable
                )
        used = sum(1 << int(ch) for ch in set(expr) if ch.isdigit())
        table = dia38.scalar(expr)
        n = 5 * dia38.PROPOSALS
        flag = decision["flag"]
        suspect = None
        if flag:
            q = history[flag - 1]
            suspect = dict(
                purchase=8 + flag,
                x=q["x"],
                observed=q["y"],
                predicted=table >> q["x"] & 1,
            )
        extra = dict(
            policy=policy,
            possible_error=suspect,
            **detail,
            remaining_candidates=decision["remaining"],
            ordinary_rule=explain(decision["ordinary"]),
        )
    return dict(
        **extra,
        expression=explain(expr),
        postfix=expr,
        inputs=[i for i in range(8) if used >> i & 1],
        observations=len(examples) + len(replies),
        mistakes=sum((table >> x & 1) != y for x, y in examples)
        + sum((table >> q["x"] & 1) != q["y"] for q in replies),
        questions=replies,
        proposals=n,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("examples", type=Path)
    parser.add_argument(
        "--pool", type=Path, help="Ordered JSON list of permitted question inputs"
    )
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--policy", choices=POLICIES, default="active")
    parser.add_argument(
        "--verify-extra",
        action="store_true",
        help="Guard only. Allow one additional answer from a reliable source if ambiguity remains.",
    )
    args = parser.parse_args()

    def ask_user(x):
        while True:
            reply = input(f"Output at {x} ({x:08b}) [0/1]? ").strip()
            if reply in ("0", "1"):
                return int(reply)

    result = interview(
        json.loads(args.examples.read_bytes()),
        ask_user,
        pool=json.loads(args.pool.read_bytes()) if args.pool else None,
        seed=args.seed,
        policy=args.policy,
        verify_extra=args.verify_extra,
        checkpoint=args.checkpoint,
    )
    print(json.dumps(result, indent=2))
