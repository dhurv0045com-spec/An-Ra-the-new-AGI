"""Ask an external teacher questions with the DIA-34B policy and resume on interruption."""

import argparse
import json
import random
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

from experiments import dia34, dia34b
from tools.discover_dia33 import REFITS, discover


def save(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf8", delete=False) as f:
        json.dump(state, f, indent=2)
    Path(f.name).replace(path)


def interview(
    examples,
    answer,
    *,
    policy="frozen",
    seed=34,
    budget=12,
    checkpoint=None,
    pool=None,
    refit="current",
):
    """Use a deterministic shuffled pool by default. Explicit pools keep their supplied order."""
    if refit not in REFITS:
        raise ValueError("unknown refit")
    examples = [list(pair) for pair in examples]
    initial = discover(examples)
    mask = dia34.bits(x for x, _ in examples)
    labels = dia34.bits(x for x, y in examples if y)
    if pool is None:
        pool = list(initial["unseen_predictions"])
        random.Random(seed).shuffle(pool)
    else:
        pool = list(pool)
    identity = dict(version=1, examples=examples, policy=policy, pool=pool)
    prior = []
    if checkpoint is not None and checkpoint.exists():
        state = json.loads(checkpoint.read_text(encoding="utf8"))
        if state.get("identity") != identity or not isinstance(
            state.get("queries"), list
        ):
            raise ValueError("checkpoint belongs to a different session")
        prior = state["queries"]
    if type(budget) is not int or not len(prior) <= budget <= min(12, len(pool)):
        raise ValueError("invalid budget")
    search = lru_cache(maxsize=4)(dia34.committee)
    # Save between answers so a teacher need never repeat completed work.
    # Recompute the policy from the transcript to validate each saved decision.
    for end in range(len(prior) + 1, budget + 1) if checkpoint is not None else ():
        prior, _ = dia34b.session(
            mask, labels, pool, policy, answer, search=search, prior=prior, stop=end
        )
        save(checkpoint, dict(identity=identity, queries=prior))
    history, _ = dia34b.session(
        mask, labels, pool, policy, answer, search=search, prior=prior, stop=budget
    )
    final = discover(examples + [(h["x"], h["y"]) for h in history], refit=refit)
    return dict(
        **(dict(inputs=final["inputs"], refit=refit) if "inputs" in final else {}),
        policy=policy,
        initial=initial["expression"],
        queries=history,
        final=final["expression"],
        mistakes=final["mistakes"],
        observations=final["observations"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("examples", type=Path)
    parser.add_argument("--policy", choices=dia34b.ARMS, default="frozen")
    parser.add_argument("--budget", type=int, default=12)
    parser.add_argument("--seed", type=int, default=34)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--refit", choices=REFITS, default="current")
    args = parser.parse_args()

    def ask(x):
        while True:
            reply = input(f"Output at {x} ({x:08b}) [0/1]? ").strip()
            if reply in ("0", "1"):
                return int(reply)

    print(
        json.dumps(
            interview(
                json.loads(args.examples.read_text(encoding="utf8")),
                ask,
                policy=args.policy,
                refit=args.refit,
                seed=args.seed,
                budget=args.budget,
                checkpoint=args.checkpoint,
            ),
            indent=2,
        )
    )
