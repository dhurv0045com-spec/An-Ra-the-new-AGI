"""Post-training stress test. One stream, all 16 polarity masks, no phase hints."""

import json
import sys
from pathlib import Path

import torch

from .xavier9 import load_xavier9
from .xavier9_trial import panel


@torch.no_grad()
def evaluate(checkpoint, window, seed):
    m = load_xavier9(checkpoint, "cuda", None)["module"]
    m.calibrator.set_window(window)
    # 173 avoids synchronization with calibration blocks.
    seeds = torch.randperm(16, generator=torch.Generator().manual_seed(seed)).tolist()
    rows = []
    for mask in seeds:
        x, y = panel(9408 + 16 * (seed - 9351) + mask, "unseen_signs", 173)
        x = x.cuda()
        online = m.stream_states(x).cpu()
        rows.append(
            {
                "mask": mask,
                "correct": int((online == y).sum()),
                "last64": int((online[-64:] == y[-64:]).sum()),
            }
        )
    assert int(m.calibrator.seen_count) == 16 * 173
    return rows


if __name__ == "__main__":
    torch.set_num_threads(4)
    results = []
    for seed in (9351, 9352):
        for window in (64, 32, 16):
            rows = evaluate(sys.argv[1], window, seed)
            results.append({"seed": seed, "window": window, "rows": rows})
            print(
                seed,
                window,
                sum(r["correct"] for r in rows),
                sum(r["last64"] for r in rows),
                flush=True,
            )
    Path(sys.argv[2]).write_text(json.dumps(results, indent=2) + "\n")
