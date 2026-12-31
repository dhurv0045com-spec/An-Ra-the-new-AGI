"""Train only on equal-length moves actually present in the strict-fit rows."""

import hashlib
import json
import zipfile
from itertools import permutations
from pathlib import Path

import torch
from torch import nn

BASE = Path(__file__).resolve().parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def examples(rows):
    data = []
    fit = 0
    for r in rows:
        a, b, c, d, e, f, x, y = [ord(ch) - 65 for ch in r["prompt"] + r["gold"]]
        if (d - b) % 11 in ((c - a) % 11, (2 * (c - a)) % 11):
            continue
        fit += 1
        for (i, h), (j, other), (k, m) in permutations(((a, b), (c, d), (e, f))):
            if (j - i) % 11 == (x - k) % 11:
                data.append((m, (other - h) % 11, y))
    return fit, torch.tensor(data, device=DEVICE)


def main():
    with zipfile.ZipFile(BASE / "Sample/X16_RULE_EVIDENCE.zip") as z:
        data = z.read("panels.json")
        digest = hashlib.sha256(data).hexdigest()
        assert digest == json.loads(z.read("CHECKSUMS.json"))["panels.json"]
        panels = json.loads(data)
    fit, train = examples(panels["train"])
    x = nn.functional.one_hot(train[:, :2], 11).float().reshape(-1, 22)
    y = train[:, 2]
    results = []
    for seed in (31, 47, 83):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(22, 64), nn.ReLU(), nn.Linear(64, 11)).to(DEVICE)
        opt = torch.optim.AdamW(net.parameters(), lr=0.02)
        for _ in range(160):
            loss = nn.functional.cross_entropy(net(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            export = dict(
                seed=seed,
                panel_sha256=digest,
                weights={k: v.tolist() for k, v in net.state_dict().items()},
            )
            (BASE / f"steps_{seed}.json").write_text(
                json.dumps(export, separators=(",", ":"))
            )
            rec = dict(
                seed=seed,
                device=torch.cuda.get_device_name() if DEVICE == "cuda" else DEVICE,
                strict_rows=fit,
                training_examples=len(y),
                unique_inputs=len(train[:, :2].unique(dim=0)),
                correct=int((net(x).argmax(1) == y).sum()),
                parameters=sum(p.numel() for p in net.parameters()),
            )
            print(rec, flush=True)
            results.append(rec)
    (BASE / "steps_training.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
