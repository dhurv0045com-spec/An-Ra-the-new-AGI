"""Train a name-blind action ranker from synthetic trajectories, on CUDA."""

import json
import random

import torch

from tool_registry import BASE, Registry
from tool_search import features, rank_net


def build(seed, count):
    rng = random.Random(seed)
    reg = Registry(folder=BASE / "NoTrainingPlugins")
    names = [n for n in reg.tools if n.startswith("arrow.ascii_")]
    alphabet = "abcXYZiMnQrstuv"
    raw = [
        " " * rng.randrange(4)
        + "".join(rng.choices(alphabet + "   ", k=rng.randrange(4, 17)))
        + " " * rng.randrange(4)
        for _ in range(count)
    ]
    # Observe every eligible single action on each synthetic input.
    transitions = [reg.tools[n](raw) for n in names]
    examples = []
    for idx, original in enumerate(raw):
        first = rng.randrange(len(names))
        preferred = transitions[first][idx]
        if preferred == original:
            continue
        goal = preferred
        for _ in range(rng.randrange(3)):
            goal = reg.tools[rng.choice(names)]([goal])[0]
        if goal == original:
            continue
        # Contrast a witnessed first step with distinct, competing first steps.
        neg = set(t[idx] for t in transitions) - {goal, preferred, original}
        if not neg:
            continue
        for n in rng.sample(sorted(neg), min(3, len(neg))):
            examples.append((features(preferred, goal), features(n, goal)))
    return torch.tensor(examples, device="cuda"), names


if __name__ == "__main__":
    dataset, names = build(221, 6500)
    val, _ = build(998, 1000)
    log = {
        "training_tools": names,
        "training_pairs": len(dataset),
        "validation_pairs": len(val),
        "gpu": torch.cuda.get_device_name(),
        "runs": [],
    }
    for seed in (31, 47, 83):
        torch.manual_seed(seed)
        m = rank_net().cuda()
        opt = torch.optim.AdamW(m.parameters(), lr=0.003)

        def accuracy():
            with torch.no_grad():
                z = m(val).squeeze(-1)
                return (z[:, 0] > z[:, 1]).float().mean().item()

        initial = accuracy()
        for i in range(550):
            batch = dataset[torch.randint(len(dataset), (256,), device="cuda")]
            scores = m(batch).squeeze(-1)
            loss = torch.nn.functional.softplus(scores[:, 1] - scores[:, 0]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        record = dict(seed=seed, before=initial, after=accuracy())
        print(record, flush=True)
        log["runs"].append(record)
        if seed == 31:
            torch.save(m.cpu().state_dict(), BASE / "tool_rank.pt")
    (BASE / "discovery_training.json").write_text(json.dumps(log, indent=2))
