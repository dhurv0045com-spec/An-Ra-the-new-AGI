"""Hold out three of four responses after online training on ambiguous cues."""

from pathlib import Path
from neural_stream import setup
from neural_memory import NeuralMemory
import torch, random, json, sys
from collections import Counter


def run(net, sense, seed, ambiguous, mode):
    rng = random.Random(seed)
    g = torch.Generator().manual_seed(17 * seed)
    x = torch.randn(16, 8, generator=g)
    if ambiguous:
        x[1::2] = x[::2]
    codes = torch.tensor(rng.sample(range(256), 8))
    truth = (codes[:, None] // torch.tensor([1, 4, 16, 64])) % 4

    def cue(i):
        return sense(
            x[i : i + 1], torch.randn(1, 8, generator=g), torch.randn(1, 8, generator=g)
        )

    m = NeuralMemory.compact(net)
    c = Counter()
    order = list(range(16)) * 6
    rng.shuffle(order)
    for i in order:
        y = truth[i % 8]
        if mode == "active":
            _, a, q = m.resolve(cue(i), y.__getitem__)
        else:
            a, q, _ = m.observe(cue(i), y.__getitem__)
        c["train_queries"] += q
        c[a] += 1
    before = {k: t.clone() for k, t in m.state_dict().items()}
    for i in range(16):
        for _ in range(16):
            z = cue(i)
            y = truth[i % 8]
            seen = []

            def query(j):
                seen.append(j)
                return y[j]

            if mode == "passive":
                pred = m.predict(z)[0]
                if pred[0] < 0:
                    pred = None
            else:
                pred, _, q = m.resolve(z, query, budget=1, learn=False)
                assert len(seen) == q <= 1
            c["test_queries"] += len(seen)
            c["exact"] += int(pred is not None and torch.equal(pred, y))
            c["abstain"] += int(pred is None)
            c["tried"] += 1
            if seen:
                held = [j for j in range(4) if j not in seen]
                c["hidden_correct"] += int(
                    pred is not None and torch.equal(pred[held], y[held])
                )
    assert all(torch.equal(before[k], v) for k, v in m.state_dict().items())
    return dict(seed=seed, ambiguous=ambiguous, mode=mode, counts=dict(c))


if __name__ == "__main__":
    torch.set_num_threads(1)
    rows = []
    for seed in (1301, 1303, 1307, 1319, 1321, 1327, 1361, 1367):
        net, sense = setup(seed)
        for ambiguous in (False, True):
            for mode in ("passive", "test_only", "active"):
                rows.append(run(net, sense, seed, ambiguous, mode))
        print(seed, flush=True)
    Path(sys.argv[1]).write_text(json.dumps(rows, indent=1) + "\n")
