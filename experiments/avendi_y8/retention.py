"""Sequential, publicly conditioned observation decoding from a restored Y7 X4 parent."""
import copy

import torch
from torch import nn
from torch.nn import functional as F

ARMS = ("finetune", "replay", "protect", "adapter", "error_replay", "old_rehearsal")
NAMES = ("old", "compatible", "shift_one", "shift_two")


def examples(context, n, rng, device):
    obs = torch.randint(3, (n,), generator=rng)
    cost = torch.rand(n, generator=rng)
    reliability = torch.rand(n, generator=rng) * .3 + .7
    if context == 1:
        cost = cost * .1
    x = torch.cat((F.one_hot(obs, 3), cost[:, None], reliability[:, None]), 1).float()
    tag = F.one_hot(torch.full((n,), context), 4).float()
    y = (obs + max(context - 1, 0)) % 3
    return x.to(device), tag.to(device), y.to(device)


class ContextDecoder(nn.Module):
    def __init__(self, head):
        super().__init__()
        self.base = copy.deepcopy(head)
        self.delta = nn.Sequential(nn.Linear(9, 32), nn.ReLU(), nn.Linear(32, 3))
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)

    def forward(self, x, tag):
        return self.base(x) + self.delta(torch.cat((x, tag), 1))


def run(parent, arm, seed, device, canary=False, output=None):
    """Measure conditional decoding after a tool response. Action selection is outside this fork."""
    if arm not in ARMS:
        raise ValueError(arm)
    torch.manual_seed(seed)
    model = ContextDecoder(parent.answer).to(device)
    initial = {k: v.detach().clone() for k, v in model.named_parameters()}
    generator = torch.Generator().manual_seed(seed + 21087)
    panels = [examples(t, 16 if canary else 256, torch.Generator().manual_seed(seed+710001+t), device)
              for t in range(4)]
    if arm == "adapter":
        model.base.requires_grad_(False)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=.003)
    # Same finite rehearsal bank and presentations cap across recipes. Evaluation is never sampled.
    bank = [examples(t, 64, torch.Generator().manual_seed(seed+8100+t), device) for t in range(4)]
    rows, updates = [], 0

    @torch.no_grad()
    def evaluate(episode):
        for ctx, (x, tags, y) in enumerate(panels):
            pred = model(x, tags).argmax(-1)
            rows.extend(dict(episode=episode, context=ctx, item=i, public=x[i].tolist(),
                             predicted=int(a), expected=int(b)) for i,(a,b) in enumerate(zip(pred.tolist(), y.tolist())))
    evaluate(0)
    initial_accuracy = sum(r["predicted"] == r["expected"] for r in rows if r["context"] == 0)/len(panels[0][0])
    if initial_accuracy < .90 and not canary:
        return {"status":"GATED", "reason":"parent observation decoding below .90", "rows":rows}
    for ep in range(1, 4):
        for step in range(2 if canary else 128):
            ctx = 0 if arm == "old_rehearsal" else ep
            x, tag, y = examples(ctx, 32, generator, device)
            if arm in ("replay", "error_replay"):
                old = step % ep
                bx, bt, by = bank[old]
                ix = torch.randperm(len(by), generator=generator)[:16].to(device)
                if arm == "error_replay":
                    with torch.no_grad():
                        ix = ix[F.cross_entropy(model(bx[ix],bt[ix]), by[ix], reduction="none").topk(8).indices]
                else:
                    ix = ix[:8]
                x[:8], tag[:8], y[:8] = bx[ix], bt[ix], by[ix]
            loss = F.cross_entropy(model(x, tag), y)
            if arm == "protect":
                loss += 10 * sum((p-initial[k]).square().mean() for k,p in model.named_parameters() if k.startswith("base."))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            updates += 1
        evaluate(ep)
    delta = {k: float((v-initial[k]).detach().norm()) for k,v in model.named_parameters()}
    if not any(delta.values()) or (arm == "adapter" and any(v for k,v in delta.items() if k.startswith("base."))):
        raise RuntimeError("parameter update or frozen-parent invariant failed")
    if output is not None:
        torch.save(model.state_dict(), output)
    return {"status":"COMPLETE","arm":arm,"rows":rows,"updates":updates,"delta_norms":delta,
            "trainable_parameters":sum(p.numel() for p in model.parameters() if p.requires_grad),
            "replay_max_training_examples":192 if arm in ("replay","error_replay") else 0,
            "task":"conditional observation decoding","contexts":NAMES}
