"""Learned operation induction, addressed execution and layout controls."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .model import Executor
from .world import make_episode, verify_private


def cases(seed, step, n, length, split="train", slots=4, ambiguous=False):
    result = []
    for i in range(n):
        r = make_episode(f"v95/{seed}/{step}/{i}", length, slots, split=split)
        # Vary demonstration spacing. Adjacent inputs would expose the slope directly.
        for alias, d in enumerate(r["private"]["demonstrations"]):
            gap = 1 + (i + alias + step) % 6
            d[3] = (d[1] + gap) % 7
            d[4] = (d[2] + gap * (d[4] - d[2])) % 7
        if ambiguous:
            # Exactly one underdetermined alias. Its influence can be overwritten.
            d = r["private"]["demonstrations"][i % 3]
            d[3:] = d[1:3]
        result.append(r)
    return result


def inputs(rows, arm, device, view="clean"):
    def T(v):
        return torch.tensor(v, device=device)

    x = T([r["initial"] for r in rows])
    if arm.startswith("demo"):
        p = T([r["private"]["program"] for r in rows])
        d = T([r["private"]["demonstrations"] for r in rows])[:, :, 1:]
        if view == "scramble":
            d = d.roll(1, 1)
        if view == "reverse":
            d = d.roll(2, -1)
        if view == "rename":
            p[:, :, 2] = (p[:, :, 2] + 1) % 3
            d = d.roll(1, 1)
        if arm.startswith("demo_pointer"):
            # Same opcode alias space, with no parsed fields exposed to the learner.
            marker = torch.zeros_like(p[:, :, 0])
            raw = torch.stack(
                (
                    marker,
                    p[:, :, 0] + 5,
                    marker + 1,
                    p[:, :, 1] + 5,
                    marker + 2,
                    p[:, :, 2] + 16,
                    marker + 4,
                ),
                -1,
            )
            if view == "padded":
                raw = torch.cat((marker[:, :, None] + 24, raw), -1)
            return x, raw.flatten(1), d
        return x, p, d
    if arm.startswith("raw"):
        return x, T([r["raw_padded" if view == "padded" else "raw"] for r in rows])
    return x, T([r["parsed"] for r in rows])


class Induction(nn.Module):
    """Form a per-episode bank of learned stochastic operators. No coefficient inputs."""

    def __init__(self, width, arm):
        super().__init__()
        self.arm = arm
        self.emb = nn.Embedding(7, width)
        self.pool = arm == "demo_pool" or arm == "demo_unpaired"
        self.direct = arm == "demo_direct"
        self.pointer = arm.startswith("demo_pointer")
        if self.pointer:
            self.syntax = nn.Embedding(32, width)
            self.parser = nn.GRU(width, width, batch_first=True)
            self.address = nn.Linear(width, 19)
        self.centered = arm.startswith("demo_center") or self.pointer
        self.difference = arm.startswith("demo_kernel") or self.centered
        n = 2 if self.pool or self.centered else 6 if self.difference else 4
        self.infer = nn.Sequential(
            nn.Linear(n * width, width), nn.GELU(), nn.Linear(width, width), nn.GELU()
        )
        self.bank = nn.Linear(width, 49 if not self.direct else width)
        if self.direct:
            self.direct_step = nn.Sequential(
                nn.Linear(width + 7, width), nn.GELU(), nn.Linear(width, 7)
            )
        self.reject = nn.Sequential(
            nn.Linear(width + 7, 32), nn.GELU(), nn.Linear(32, 1)
        )

    def forward(self, x, p, d, intervention=None):
        if self.training and self.arm == "demo_shuffled":
            d = d.roll(1, 0)
        if self.training and self.arm == "demo_unpaired":
            d = torch.cat((d[:, :, :2], d[:, :, 2:].roll(1, 1)), dim=-1)
        origins = d[:, :, :2]
        if self.difference:
            # A pair of observed differences, no modular inverse or solver.
            d = torch.cat((d, (d[:, :, 2:] - d[:, :, :2]) % 7), -1)
        if self.centered:
            d = d[:, :, 4:]
        z = self.emb(d)
        if self.pool:
            h = self.infer(z.flatten(2).reshape(*d.shape[:2], 2, -1)).mean(2)
        else:
            h = self.infer(z.flatten(2))
        bank = self.bank(h)
        if not self.direct:
            bank = bank.reshape(*h.shape[:2], 7, 7).softmax(-1)
        if self.centered:
            # Learn the displacement law once. Translate rows and columns into the observed frame.
            axis = torch.arange(7, device=x.device)
            rows = (axis - origins[:, :, 0, None]) % 7
            cols = (axis - origins[:, :, 1, None]) % 7
            bank = bank.gather(2, rows[:, :, :, None].expand_as(bank)).gather(
                3, cols[:, :, None, :].expand_as(bank)
            )
        state = F.one_hot(x, 7).float()
        idx = torch.arange(x.shape[0], device=x.device)
        trace = []
        if self.pointer:
            # End markers are supplied syntax. Gather learned contextual features only.
            encoded = self.parser(self.syntax(p))[0]
            states = encoded[p == 4].view(x.size(0), -1, encoded.size(-1))
            p = self.address(states)
            if self.arm.endswith("sham"):
                p = p.roll(1, 1)
        for t, ins in enumerate(p.unbind(1)):
            if self.pointer:
                mask = ins[:, : x.size(1)].softmax(-1)[:, :, None]
                read = ins[:, 8 : 8 + x.size(1)].softmax(-1)
                old = (state * read[:, :, None]).sum(1)
                op = (bank * ins[:, 16:].softmax(-1)[:, :, None, None]).sum(1)
            else:
                dst, src, alias = ins.unbind(-1)
                old = state[idx, src]
                op = bank[idx, alias]
                mask = F.one_hot(dst, x.size(1))[:, :, None].float()
            if self.direct:
                y = self.direct_step(torch.cat((op, old), -1)).softmax(-1)
            else:
                y = (old[:, None] @ op).squeeze(1)
            state = state * (1 - mask) + y[:, None] * mask
            if intervention and t == intervention["step"]:
                state = intervention["apply"](state)
            trace.append(state.clamp_min(1e-25).log())
        return (
            trace[-1],
            torch.stack(trace, 1),
            self.reject(torch.cat((h.mean(1), state.mean(1)), -1)).squeeze(-1),
        )


class Reader(nn.Module):
    """A syntax token stream is the sole instruction input. No boundaries from the generator."""

    def __init__(self, width, arm):
        super().__init__()
        self.arm = arm
        self.emb = nn.Embedding(32, width)
        self.encoder = nn.GRU(width, width, batch_first=True)
        self.q = nn.Linear(width, width)
        self.read = nn.Linear(width, 8)
        self.write = nn.Linear(width, 8)
        self.op = nn.Linear(width, 49)

    def forward(self, x, tokens, intervention=None):
        h = self.encoder(self.emb(tokens))[0]
        # All layouts expose one end symbol per instruction. Only count controls unrolling.
        steps = int((tokens[0] == 4).sum())
        pos = torch.arange(tokens.size(1), device=x.device)
        cursor = torch.zeros_like(h[:, 0])
        state = F.one_hot(x, 7).float()
        out = []
        for t in range(steps):
            query = self.q(cursor)
            if self.arm in ("raw_relative", "raw_sham"):
                center = 9 * ((t + 1) % steps if self.arm == "raw_sham" else t) + 8
                weights = (-(pos - center).abs().float() * 3).softmax(0)
                cursor = (h * weights[None, :, None]).sum(1) + 0.1 * query
            else:
                scores = (h * query[:, None]).sum(-1) / math.sqrt(h.size(-1))
                scores = scores - (pos[None] - 9 * t - 8).abs() * 0.3
                cursor = (scores.softmax(-1)[:, :, None] * h).sum(1)
            r = self.read(cursor)[:, : x.shape[1]].softmax(-1)
            w = self.write(cursor)[:, : x.shape[1]].softmax(-1)
            op = self.op(cursor).reshape(-1, 7, 7).softmax(-1)
            y = (r[:, None] @ state) @ op
            state = state * (1 - w[:, :, None]) + w[:, :, None] * y
            if intervention and t == intervention["step"]:
                state = intervention["apply"](state)
            out.append(state.clamp_min(1e-25).log())
        return out[-1], torch.stack(out, 1)


def build(job):
    arm = job["arm"]
    # Match nominal parameter targets using actual active layer shapes.
    target = {"S9": 9_000_000, "S20": 20_000_000, "S50": 50_000_000, "tiny": 4096}[
        job["scale"]
    ]

    def new(w):
        if arm.startswith("demo"):
            return Induction(w, arm)
        if arm.startswith("raw"):
            return Reader(w, arm)
        return Executor(7, w, arm.split("_")[0])

    # Counts are quadratic in width. Solve exactly from three tiny constructions.
    counts = [sum(p.numel() for p in new(w).parameters()) for w in (1, 2, 3)]
    a = (counts[2] - 2 * counts[1] + counts[0]) / 2
    b = counts[1] - counts[0] - 3 * a
    c = counts[0] - a - b
    width = max(4, round((-b + math.sqrt(b * b + 4 * a * (target - c))) / (2 * a)))
    torch.manual_seed(job["seed"])
    return new(width)


def loss(m, j, step):
    arm = j["arm"]
    n = j["batch"]
    length = (
        12 if arm.endswith("_fixed") else (4, 6, 10, 12, 14)[(step + j["seed"]) % 5]
    )
    if j["tiny"]:
        length = 4
    demo = arm.startswith("demo")
    ambiguous = demo and step % 8 == 7
    rows = cases(j["seed"], step, n, length, ambiguous=ambiguous)
    device = next(m.parameters()).device
    output = m(*inputs(rows, arm, device))
    final, trace = output[:2]
    y = torch.tensor([r["trace"] for r in rows], device=device)
    if arm.endswith(("_first", "_random")):
        if arm.endswith("_first"):
            error = (trace.detach().argmax(-1) != y).any(-1)
            at = torch.where(error.any(-1), error.long().argmax(-1), length - 1)
        else:
            at = torch.randint(length, (n,), device=device)
        ix = torch.arange(n, device=device)
        final = trace[ix, at]
        goal = y[ix, at]
    else:
        goal = y[:, -1]
    per = F.cross_entropy(final.transpose(1, 2), goal, reduction="none").mean(1)
    if not demo:
        return per.mean()
    if ambiguous:
        # One unknown rule suffices for ambiguity in most cases. Never supervise hidden states.
        info = [verify_private(r) for r in rows]
        known = torch.tensor([r["identifiable"] for r in info], device=device)
        if arm.endswith(("_first", "_random")):
            per = per * torch.tensor(
                [r["trace_identifiable"] for r in info], device=device
            )
    else:
        known = torch.ones(n, dtype=torch.bool, device=device)
    return (per * known).mean() + F.binary_cross_entropy_with_logits(
        output[2], (~known).float()
    )
