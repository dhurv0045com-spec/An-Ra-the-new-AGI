"""Synthetic single requests, symbolic tool outcomes and movement observations. No evaluation prompts in training."""

import json

import torch
from torch.nn.functional import cross_entropy as ce

from joint_core import transitions
from joint_data import BASE, training
from joint_language import training_cache
from joint_net import Joint, bitmatrix
from motion_env import GAINS, KINDS, make
from train_motion import batch


def wanted(y, b):
    # Expert demonstrations from the minimal prerequisites of each single goal.
    raw = y + 3
    need_hash = (y >= 1) & (y <= 4)
    raw = torch.where(need_hash & (b[:, 1] == 0), 1, raw)
    raw = torch.where((y < 6) & (b[:, 0] == 0), 0, raw)
    done = b.gather(1, (y + 2).clamp(max=8)[:, None]).squeeze(1)
    return torch.where((y == 7) | (done == 1), 10, raw)


def run(seed, replay):
    torch.manual_seed(seed)
    x = torch.load(training_cache(), map_location="cuda", weights_only=True)
    center = x.mean(0)
    x = torch.nn.functional.normalize(x - center)
    y = torch.tensor([i for _, i in training()], device="cuda")
    states = bitmatrix()
    truth = torch.tensor([transitions(k) for k in range(512)], device="cuda")
    # Train on single outcomes and simple combinations only.
    simple = (states[:, 2:].sum(1) <= 2) & (states[:, 1] <= states[:, 0])
    # Include counterfactual output indicators to test action gating.
    index = simple.nonzero().flatten()
    tables = torch.tensor([make(k, g) for k in KINDS for g in GAINS], device="cuda")
    generator = torch.Generator(device="cuda").manual_seed(seed + 10)
    model = Joint().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0025)
    records = []
    old = (y < 3) | (y == 7)
    check = batch(tables[:8], 512, torch.Generator(device="cuda").manual_seed(7164), 6)
    for stage in range(2):
        lang = old if not stage else (torch.ones_like(old) if replay else y >= 3)
        examples = lang.nonzero().flatten()
        pool = tables[:8] if not stage else (tables if replay else tables[8:])
        targets = (
            [0, 1, 2, 3, 4, 5]
            if not stage
            else (list(range(10)) if replay else [6, 7, 8, 9])
        )
        for _ in range(430):
            ids = examples[torch.randint(len(examples), (192,), device="cuda")]
            bits = index[torch.randint(len(index), (192,), device="cuda")]
            b = states[bits]
            inputs, labels, _ = batch(pool, 192, generator)
            l1 = ce(model.language(x[ids]), y[ids])
            l2 = ce(
                model.state(b)[:, targets].reshape(-1, 10),
                truth[bits][:, targets].flatten(),
            )
            l3 = ce(model.next_move(inputs).reshape(-1, 11), labels.flatten())
            l4 = ce(model.choose(x[ids], b), wanted(y[ids], b))
            loss = l1 + l2 + 2 * l3 + l4
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            obs, actual, mask = check
            movement = (model.next_move(obs).argmax(-1) == actual)[~mask].float().mean()
            out = model.state(states).argmax(-1)
            words = model.language(x).argmax(-1)
            rec = dict(
                old_phrases=(words[old] == y[old]).float().mean().item(),
                old_motion=movement.item(),
                old_effects=(out[index, :6] == truth[index, :6]).float().mean().item(),
                complex_effects=(out[~simple] == truth[~simple]).float().mean().item(),
                all_phrases=(words == y).float().mean().item(),
            )
            records.append(rec)
            print(seed, replay, stage, rec, flush=True)
    if seed == 31 and replay:
        torch.save(
            {k: v.cpu() for k, v in model.state_dict().items()}, BASE / "joint.pt"
        )
        torch.save(center.cpu(), BASE / "joint_center.pt")
        # Estimate dependencies from single-bit interventions on the simple training states.
        active = set(index.tolist())
        labels = truth.tolist()
        masks = []
        for a in range(10):
            masks.append(
                [
                    any(
                        (s ^ (1 << i)) in active
                        and labels[s][a] != labels[s ^ (1 << i)][a]
                        for s in active
                    )
                    for i in range(9)
                ]
            )
        (BASE / "joint_dependencies.json").write_text(json.dumps(masks))
    return dict(seed=seed, replay=replay, stages=records)


if __name__ == "__main__":
    results = dict(
        gpu=torch.cuda.get_device_name(),
        parameters=sum(p.numel() for p in Joint().parameters()),
        runs=[],
    )
    for seed, replay in [(31, True), (31, False), (47, True), (47, False)]:
        results["runs"].append(run(seed, replay))
        (BASE / "joint_training.json").write_text(json.dumps(results, indent=2))
