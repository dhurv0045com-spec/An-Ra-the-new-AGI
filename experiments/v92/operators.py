"""Terminal-only operator identification and sequential acquisition on finite systems."""

import random

import torch
from torch import nn
from torch.nn import functional as F

ARMS = (
    "free_hidden",
    "free_catalyst",
    "bound_hidden",
    "bound_catalyst",
    "bound_direct",
    "bound_prefix",
    "bound_mispaired",
    "bound_replay",
    "bound_reset",
    "bound_muon",
)
N = 16
# Left-to-right application. G is a permutation. Both T and its rival square to zero.
G = tuple((5 * i + 3) % N for i in range(N))
T = tuple(0 if i < 4 else (i % 3) + 1 for i in range(N))
RIVAL = tuple(0 if i < 4 else ((i + 1) % 3) + 1 for i in range(N))
U = tuple((3 * i + 1) % N for i in range(N))
TABLES = (G, T, U)
PANELS = {
    "primitive": ((1,),),
    "seen_rule_new_order": ((0, 1), (0, 1, 0), (1, 0, 0, 1)),
    "long": ((0, 1, 0, 0, 1, 0), (1, 0, 1, 0, 0, 1, 0, 0)),
    "new_rule": ((2,),),
    "cross_task": ((2, 1), (1, 2), (2, 0, 1), (1, 0, 2)),
}


def oracle(x, word, tables=TABLES):
    for op in word:
        x = tables[op][x]
    return x


def curriculum(arm, phase):
    if phase:
        return ((2, 0), (0, 2), (2, 2), (2, 0, 0))
    probe = (1, 1) if arm.endswith("hidden") else (1, 0)
    if arm == "bound_direct":
        probe = (1,)
    return ((0, 0), (0, 0, 0), (1, 1, 1), probe)


def certificate():
    """Recover G from G³ after inverse G², then T by undoing the final G."""

    def column(word, t=T):
        return tuple(oracle(i, word, (G, t)) for i in range(N))

    square, cube = column((0, 0)), column((0, 0, 0))
    recovered = tuple(cube[square.index(i)] for i in range(N))
    t = tuple(recovered.index(y) for y in column((1, 0)))
    return {
        "hidden_collision": all(
            column(w) == column(w, RIVAL) for w in curriculum("bound_hidden", False)
        ),
        "catalyst_separates": column((1, 0)) != column((1, 0), RIVAL),
        "recovered": t == T and recovered == G,
        "distinct_inputs": sum(x != y for x, y in zip(T, RIVAL)),
    }


class Operator(nn.Module):
    """Compare composing normalized transition tables with unconstrained latent mixing."""

    def __init__(self, bound):
        super().__init__()
        self.tables = nn.Parameter(torch.randn(3 * N, N) * 0.05)
        self.bound = bound

    def forward(self, x, word):
        state = F.one_hot(x, N).float()
        maps = self.tables.view(3, N, N)
        if self.bound:
            maps = maps.softmax(-1)
        trace = []
        for op in word:
            logits = state @ maps[op]
            state = logits if self.bound else logits.softmax(-1)
            trace.append(state.clamp_min(1e-20).log())
        return trace


def build(arm, scale, seed):
    torch.manual_seed(seed)
    return Operator(arm.startswith("bound"))


def batch(arm, seed, step, size, boundary):
    rng = random.Random(1000003 * seed + step)
    phase = step >= boundary
    if phase and arm == "bound_replay" and (step - boundary) % 4 == 3:
        phase = False
    words = curriculum(arm, phase)
    word = words[rng.randrange(len(words))]
    xs = [rng.randrange(N) for _ in range(size)]
    return xs, word


def loss(model, arm, seed, step, batch_size, boundary=1024):
    xs, word = batch(arm, seed, step, batch_size, boundary)
    device = model.tables.device
    trace = model(torch.tensor(xs, device=device), word)

    def ce(k):
        y = torch.tensor([oracle(x, word[:k]) for x in xs], device=device)
        if arm == "bound_mispaired" and k < len(word):
            y = y.roll(1)
        return -trace[k - 1].gather(1, y[:, None]).mean()

    terminal = ce(len(word))
    if arm in ("bound_prefix", "bound_mispaired") and len(word) > 1:
        return terminal + 0.5 * ce(1)
    return terminal


@torch.no_grad()
def evaluate(model, arm, seed):
    metrics, rows = {}, {}
    xs = torch.arange(N, device=model.tables.device)
    for panel, words in PANELS.items():
        outcomes = []
        for word in words:
            predicted = model(xs, word)[-1].argmax(-1).tolist()
            expected = [oracle(i, word) for i in range(N)]
            outcomes.extend(
                int(a == b) for a, b in zip(predicted, expected, strict=True)
            )
            rows["".join(map(str, word))] = predicted
        metrics[panel] = sum(outcomes) / len(outcomes)
    return {"score": metrics["cross_task"], "metrics": metrics, "predictions": rows}


def replay(record):
    """Rescore from independently composed full maps, including every input."""
    rows = record["predictions"]
    if set(rows) != {"".join(map(str, w)) for words in PANELS.values() for w in words}:
        raise ValueError("Operator panel coverage")
    for panel, words in PANELS.items():
        hits = 0
        for word in words:
            table = list(range(N))
            for op in word:
                table = [TABLES[op][v] for v in table]
            pred = rows["".join(map(str, word))]
            hits += sum(a == b for a, b in zip(pred, table, strict=True))
        if hits / (N * len(words)) != record["metrics"][panel]:
            raise ValueError("Operator replay mismatch")
    if record["score"] != record["metrics"]["cross_task"]:
        raise ValueError("Operator endpoint mismatch")
