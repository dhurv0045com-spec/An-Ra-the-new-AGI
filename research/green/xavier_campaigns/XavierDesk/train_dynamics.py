"""Fit a discrete transition predictor on the archived training prompts only."""

import hashlib
import json
import zipfile
from pathlib import Path

import torch
from torch import nn

BASE = Path(__file__).resolve().parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def tensors(rows):
    return torch.tensor(
        [[ord(c) - 65 for c in r["prompt"] + r["gold"]] for r in rows], device=DEVICE
    )


def features(x, mirror):
    # Each ordered support pair predicts the last symbol in the prompt.
    i, j = torch.triu_indices(3, 3, 1, device=DEVICE)
    i, j = torch.cat([i, j]) * 2, torch.cat([j, i]) * 2
    dx = (x[:, j] - x[:, i]) % 11
    dy = (x[:, j + 1] - x[:, i + 1]) % 11
    dq = (x[:, 6:7] - x[:, i]) % 11
    sign = torch.where((dy > 5) & mirror, -1, 1)
    y0 = x[:, i + 1]
    target = ((x[:, 7:8] - y0) * sign) % 11
    return (dx * 121 + (dy * sign) % 11 * 11 + dq), target, y0, sign


def main():
    with zipfile.ZipFile(BASE / "Sample/X16_RULE_EVIDENCE.zip") as z:
        data = z.read("panels.json")
        assert (
            hashlib.sha256(data).hexdigest()
            == json.loads(z.read("CHECKSUMS.json"))["panels.json"]
        )
        panels = json.loads(data)
    train = tensors(panels["train"])
    grid = torch.cartesian_prod(*([torch.arange(11, device=DEVICE)] * 3))
    hot = nn.functional.one_hot(grid, 11).float().reshape(-1, 33)
    print(DEVICE, torch.cuda.get_device_name() if DEVICE == "cuda" else "", flush=True)
    results = []
    for seed in (31, 47, 83):
        for mirror, strict in ((False, False), (True, True), (True, False)):
            torch.manual_seed(seed)
            fit = train
            if strict:
                # Use only support pairs to exclude slope partners 1 and 2, without reading rule metadata.
                dx = (train[:, 2] - train[:, 0]) % 11
                dy = (train[:, 3] - train[:, 1]) % 11
                fit = train[(dy != dx) & (dy != (2 * dx) % 11)]
            idx, y, _, _ = features(fit, mirror)
            unique = torch.unique(idx.flatten() * 11 + y.flatten())
            inputs = hot[unique // 11]
            targets = unique % 11
            net = nn.Sequential(
                nn.Linear(33, 128),
                nn.ReLU(),
                nn.Linear(128, 128),
                nn.ReLU(),
                nn.Linear(128, 11),
            ).to(DEVICE)
            optimizer = torch.optim.AdamW(net.parameters(), lr=0.01)
            for _ in range(240):
                loss = nn.functional.cross_entropy(net(inputs), targets)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                logits = net(hot)
                rec = dict(
                    seed=seed,
                    strict=strict,
                    fit_count=len(fit),
                    reflection=mirror,
                    train_keys=len(unique),
                    parameters=sum(p.numel() for p in net.parameters()),
                )
                for k, rows in panels.items():
                    x = tensors(rows)
                    ix, _, origin, sg = features(x, mirror)
                    choices = (
                        (torch.arange(11, device=DEVICE) - origin[:, :, None])
                        * sg[:, :, None]
                    ) % 11
                    pred = logits[ix].gather(2, choices).mean(1).argmax(-1)
                    rec[k] = [int((pred == x[:, 7]).sum()), len(rows)]
                print(rec, flush=True)
                results.append(rec)
                if seed == 31 and mirror and not strict:
                    export = dict(
                        seed=seed,
                        panel_sha256=hashlib.sha256(data).hexdigest(),
                        weights={k: v.tolist() for k, v in net.state_dict().items()},
                    )
                    (BASE / "dynamics.json").write_text(
                        json.dumps(export, separators=(",", ":"))
                    )
    (BASE / "training_results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
