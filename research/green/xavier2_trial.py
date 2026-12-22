"""Xavier 2 small local inference and continual-learning experiment."""

import json
import sys
from pathlib import Path

import torch

from .xavier import Xavier
from .xavier2 import Xavier2
from .xavier_pilot import sample


@torch.no_grad()
def run(path, dest, device):
    torch.set_num_threads(4)
    original = Xavier.load(path)
    m = Xavier2.load(path)
    anchors = m.memory.views.clone()
    old = m.memory.predict(anchors)
    assert torch.equal(old, original.memory.predict(anchors))
    x, y = sample(384, torch.Generator().manual_seed(4701))
    before = m.decide(x)

    def score(output):
        return int((output.answer == y).all(1).sum())

    report = {
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "v1": score(original.decide(x)),
        "initial": score(before),
        "test_rows": len(x),
    }
    m.accelerate(device)
    after = m.decide(x)
    report["max_logit_delta"] = float((before.logits - after.logits).abs().max())
    report["changed_states"] = int((before.answer != after.answer).sum())
    data, targets = sample(256, torch.Generator().manual_seed(4702))
    for i, (view, target) in enumerate(zip(data, targets)):
        result = m.step(view, ask=target.tolist().__getitem__, budget=4)
        assert torch.equal(result.rule, target)
        if i in (15, 63, 127, 255):
            assert torch.equal(old, m.memory.predict(anchors))
            assert torch.equal(targets[: i + 1], m.memory.predict(data[: i + 1]))
            report[str(i + 1)] = {
                "exact": score(m.decide(x)),
                "retained": i + 1 + len(old),
                "bytes": m.memory.nbytes(),
                "routes": int(m.memory.bank.cursor[0]),
            }
    if device == "cuda":
        report["peak_allocated"] = torch.cuda.max_memory_allocated()
    m.accelerate("cpu").save(dest)
    restored = Xavier2.load(dest)
    assert torch.equal(restored.memory.predict(data), targets)
    assert torch.equal(restored.memory.predict(anchors), old)
    report["reload"] = True
    return report


if __name__ == "__main__":
    stats = run(sys.argv[1], sys.argv[2], sys.argv[4] if len(sys.argv) > 4 else "cpu")
    print(stats)
    Path(sys.argv[3]).write_text(json.dumps(stats, indent=2) + "\n")
