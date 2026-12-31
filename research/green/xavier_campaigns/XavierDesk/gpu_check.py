"""Fresh masks, plus worlds never presented during fitting."""

import json
from pathlib import Path

import torch
from torch import nn

from motion import neural_map, weights
from motion_env import GAINS, KINDS, make, unseen
from train_motion import batch


@torch.inference_mode()
def main():
    net = nn.Sequential(
        nn.Linear(484, 96), nn.ReLU(), nn.Linear(96, 96), nn.ReLU(), nn.Linear(96, 484)
    )
    net.load_state_dict(
        {k: torch.tensor(v) for k, v in weights().items() if k != "support"}
    )
    net = net.cuda().eval()
    results = dict(
        gpu=torch.cuda.get_device_name(),
        parameters=sum(p.numel() for p in net.parameters()),
        scores={},
    )
    for name, tables in (
        ("seen", [make(k, g) for k in KINDS for g in GAINS]),
        ("new_speed", [make(k, g) for k in KINDS for g in (-3, 3)]),
        ("random", [unseen(i) for i in range(400, 440)]),
    ):
        gen = torch.Generator(device="cuda").manual_seed(9021)
        x, y, known = batch(torch.tensor(tables, device="cuda"), 2048, gen, 6)
        out = net(x).reshape(-1, 44, 11).argmax(-1)
        baseline = net(torch.zeros_like(x)).reshape(-1, 44, 11).argmax(-1)
        stats = {
            "hidden": int((~known).sum()),
            "hits": int(((out == y) & ~known).sum()),
            "blind": int(((baseline == y) & ~known).sum()),
        }
        stats["desktop_matches"] = sum(
            neural_map({i: int(value) for i, value in enumerate(row) if mask[i]})
            == pred
            for row, mask, pred in zip(
                y[:12].tolist(), known[:12].tolist(), out[:12].tolist()
            )
        )
        results["scores"][name] = stats
    print(results)
    Path(__file__).with_name("gpu_results.json").write_text(
        json.dumps(results, indent=2)
    )


if __name__ == "__main__":
    main()
