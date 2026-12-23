"""Post-hoc selection on the saved agent, evaluated on new settings."""

import json
import sys
from pathlib import Path

import torch

from .xavier11 import Xavier11, controls
from .xavier11_trial import Instrument


@torch.no_grad()
def run(path):
    torch.set_num_threads(4)
    agent = Xavier11.load(path, "cuda")
    g = torch.Generator().manual_seed(12541)
    instrument = Instrument(12123)
    scores = []
    for w in (4, 8, 12):
        x = controls(2048, w, g)
        prediction, choices = agent.lab.forecast(x)
        assert len(choices) == 1
        truth = instrument.reference(x)
        neural = agent.lab.predict(x).cpu()
        train = [r for r in agent.lab.history if not r[0][:, w:].count_nonzero()]
        a, b = [torch.cat([r[i] for r in train]) for i in (0, 1)]
        baseline = x @ torch.linalg.solve(a.T @ a + 0.5 * torch.eye(16), a.T @ b)
        scores.append(
            {
                **choices[0],
                "n": len(x),
                "neural": float((truth - neural).square().mean()),
                "linear": float((truth - baseline).square().mean()),
                "selected": float((truth - prediction.cpu()).square().mean()),
            }
        )
    return scores


if __name__ == "__main__":
    result = run(sys.argv[1])
    print(result)
    Path(sys.argv[2]).write_text(json.dumps(result, indent=2) + "\n")
