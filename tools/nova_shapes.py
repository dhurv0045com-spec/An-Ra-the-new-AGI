"""Untrained CPU shape and preservation checks, with no learning or evaluation scores."""

import argparse
from pathlib import Path

import torch

from experiments.nova.model import PRESETS, Nova, batch
from tools.run_united42 import save


@torch.no_grad()
def verify():
    torch.set_num_threads(1)
    torch.manual_seed(62)
    x, y, *_ = batch(311, 2, 2)
    results = {}

    def inspect(name, m):
        m.eval()
        out = m(x, y)
        if not torch.isfinite(out).all() or out.shape != (2, 10):
            raise ValueError("nonfinite or bad shape")
        results[name] = {
            "params": sum(p.numel() for p in m.parameters()),
            "bytes": sum(p.numel() * p.element_size() for p in m.parameters()),
            "shape": list(out.shape),
            "trained": False,
        }
        return out

    parent = Nova(*PRESETS["20m"])
    expected = inspect("20m", parent)
    grown = parent.extend(15, True)
    actual = inspect("grown_50m", grown)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    results["grown_50m"]["max_delta"] = float((actual - expected).abs().max())
    del grown, parent
    inspect("50m", Nova(*PRESETS["50m"]))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = verify()
    save(args.output, result)
    print(result)
