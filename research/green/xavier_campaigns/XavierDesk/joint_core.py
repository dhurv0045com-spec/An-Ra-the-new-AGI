"""Model-independent state, training environment and bounded rollout search."""

from collections import deque

from joint_data import ACTIONS, EFFECTS


def effect(state, action):
    # The actual executor contract. Search sees predictions, not this function.
    destination = EFFECTS[action]
    if state >> destination & 1:
        return 9
    if action in (1, 2, 3, 8) and not state & 1:
        return 9
    if action in (4, 5, 6, 7) and state & 3 != 3:
        return 9
    return destination


def transitions(state):
    return [effect(state, a) for a in range(len(ACTIONS))]


def forecast_plan(state, target, predicted, allowed, blocked=(), priority=None):
    todo = deque([(state, [])])
    seen = {state}
    while todo:
        current, path = todo.popleft()
        if current & target == target:
            return path
        order = sorted(
            allowed, key=lambda a: (-priority[current][a] if priority else 0, a)
        )
        for action in order:
            if action in blocked:
                continue
            outcome = predicted[current][action]
            if outcome == 9:
                continue
            nxt = current | (1 << outcome)
            if nxt not in seen:
                seen.add(nxt)
                todo.append((nxt, path + [action]))
    return None


def scope(goals):
    if not goals or any(type(x) is not int or not 0 <= x <= 6 for x in goals):
        raise ValueError("Unknown task")
    allowed = {x + 3 for x in goals}
    if any(x != 6 for x in goals):
        allowed.update([0, 1, 2])
    return sorted(allowed), sum(1 << (x + 2) for x in set(goals))
