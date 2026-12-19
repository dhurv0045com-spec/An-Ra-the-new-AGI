"""Auditable auxiliary environments used only with matched training controls."""

import random
from .objectives import bellman_action_values


def _row(eid, turn, prompt, target, **truth):
    op, _, arg = target.partition(":")
    return dict(
        case_id=f"{eid}-{turn}",
        pair_group_id=eid,
        episode_id=eid,
        episode_step=turn,
        pair_relation="decisive_flip",
        prompt=prompt,
        allowed_operations=["ANSWER", "QUERY", "ABSTAIN"],
        private_gold=dict(
            gold_op=op, gold_arg=arg or None, typed_target=target, **truth
        ),
    )


def special_batch(seed, step, recipe, batch_size):
    if batch_size % 4:
        raise ValueError("Auxiliary batches require complete four-turn blocks")
    rows = []
    for i in range(batch_size // 4):
        eid = f"{recipe}-{seed}-{step}-{i}"
        rng = random.Random(eid)
        if recipe == "belief":
            # Correct +1, wrong -1, abstain +0.1. Perfect query reveals the binary state.
            # Value of guessing is the expected payoff of the more probable symbol.
            prob = rng.choice((0.5, 0.65, 0.75, 0.85, 0.95))
            sign = rng.choice("AB")
            boundary = 1 - max(2 * prob - 1, 0.1)
            gap = rng.uniform(0.02, 0.08)
            for turn, cost in enumerate(
                [
                    round(boundary - gap, 2),
                    round(boundary + gap, 2),
                    round(boundary - gap / 2, 2),
                    round(boundary + gap / 2, 2),
                ]
            ):
                states = {
                    "start": {
                        "actions": {
                            "ANSWER": [
                                dict(probability=prob, reward=1),
                                dict(probability=1 - prob, reward=-1),
                            ],
                            "ABSTAIN": [dict(reward=0.1)],
                            "QUERY": [dict(reward=-cost, next_state="revealed")],
                        }
                    },
                    "revealed": {
                        "actions": {
                            "ANSWER": [dict(reward=1)],
                            "ABSTAIN": [dict(reward=0.1)],
                        }
                    },
                }
                q = bellman_action_values(states)["start"]
                op = max(q, key=q.get)
                prompt = f"P({sign})={prob:.2f}; other symbol equally specified by complement. Correct +1, wrong -1, abstain +0.1. Perfect observation costs {cost:.2f}. Decide."
                row = _row(
                    eid,
                    turn,
                    prompt,
                    "ANSWER:" + sign if op == "ANSWER" else op,
                    action_utility=q,
                )
                row["pair_group_id"] = f"{eid}/pair{turn // 2}"
                rows.append(row)
        elif recipe == "episodes":
            k, l = rng.sample(list("ABCDEFGH"), 2)
            a, b, c = rng.sample(list("0123456789"), 3)
            for turn, (prompt, target) in enumerate(
                (
                    (f"Register {k}={a},{l}={b}. Read {k}.", a),
                    (f"Correction {k}={c}. Confirm its new value.", c),
                    (f"Recall current {k}.", c),
                    (f"Recall unaffected {l}.", b),
                )
            ):
                row = _row(eid, turn, prompt, "ANSWER:" + target)
                row.update(
                    episode_kind="persistent_memory",
                    feedback_kind="corrective" if turn == 1 else "observation",
                )
                rows.append(row)
        else:
            raise ValueError(recipe)
    return rows
