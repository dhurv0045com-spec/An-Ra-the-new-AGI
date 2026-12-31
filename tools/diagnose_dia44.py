"""Uncertainty over purchased answers. No changes to the original question trees."""

import argparse
import json
import math
from pathlib import Path

import torch

from experiments import dia44
from tools.run_dia43 import restore
from tools.run_united42 import save


def suspicion(past, predicted, replies):
    """Estimated probabilities of reply errors conditional on public evidence only."""
    disagrees = predicted != replies[..., None]
    log_weight = (
        -2 * past[:, None, :].double() - math.log(9) * disagrees.sum(2).double()
    )
    return (disagrees * log_weight.softmax(-1)[:, :, None, :]).sum(-1)


def evaluate(batch, tree):
    _, table, obs, gold, _ = batch
    n = len(obs)
    rows = torch.arange(n)[:, None, None]
    code = torch.arange(8)
    step = torch.arange(3)
    replies = ((code[:, None] >> (2 - step)) & 1)[None]
    nodes = (1 << step) - 1 + (code[:, None] >> (3 - step))
    idx = torch.tensor(tree["questions"])[:, nodes] + 32
    pred = table[rows, idx]
    old = (table[:, :32] != obs[:, :, None]).sum(1)
    prob = suspicion(old, pred, replies)
    final = torch.tensor(tree["choices"])[:, :, None, None].expand(n, 8, 3, 1)
    flags = {
        "winner": pred.gather(-1, final).squeeze(-1) != replies,
        "half": prob >= 0.5,
        "high": prob >= 0.8,
    }
    # Gold replies are accessed only after every conditional flag is fixed.
    error = gold[rows, idx] != replies
    flips = error.sum(2)
    results = {}
    for rate in dia44.RATES:
        e = rate / 100
        paths = e ** flips.double() * (1 - e) ** (3 - flips.double())
        torch.testing.assert_close(paths.sum(-1), torch.ones(n, dtype=torch.double))
        results[rate] = {}
        for key, flag in flags.items():
            results[rate][key] = [
                round(float((paths[:, :, None] * (flag & state)).sum()), 5)
                for state in (error, ~error)
            ]
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    primary = json.loads(args.metrics.read_text())["blocks"]
    output = {}
    for base in dia44.BASES:
        data = json.loads((args.root / f"{base}.json").read_text())
        batch = restore(base, data)
        arms = json.loads((args.root / f"controls-{base}.json").read_text())["trees"]
        for path in args.root.glob("robust-512-*/trees.json"):
            saved = json.loads(path.read_text())["trees"][str(base)]
            arms.update({k + "/" + path.parent.name: v for k, v in saved.items()})
        block = {}
        for name, tree in arms.items():
            block[name] = evaluate(batch, tree)
            for rate, scores in block[name].items():
                old = primary[str(base)]["arms"][name][str(rate)]
                if scores["winner"] != [old["caught"], old["false"]]:
                    raise ValueError(f"cold disagreement {name} {rate}")
        if set(block) != set(primary[str(base)]["arms"]):
            raise ValueError("missing policy")
        output[base] = block
    save(args.output, {"columns": ["correct_flags", "false_flags"], "blocks": output})


if __name__ == "__main__":
    main()
