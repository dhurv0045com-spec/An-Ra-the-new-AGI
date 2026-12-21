"""Small recurrent execution baselines. All controls see identical parsed inputs."""

import torch
import torch.nn.functional as F
from torch import nn


class Executor(nn.Module):
    def __init__(self, modulus=5, width=32, kind="hybrid"):
        super().__init__()
        if kind not in {"shared", "registers", "hybrid", "unstructured", "dependency"}:
            raise ValueError(kind)
        self.modulus, self.width, self.kind = modulus, width, kind
        self.value = nn.Embedding(modulus, width)
        self.op = nn.Embedding(modulus, width)
        if kind == "shared":
            self.destination = nn.Embedding(2, width)
        if kind in {"shared", "hybrid", "dependency"}:
            self.update = nn.Sequential(
                nn.Linear(width * 4, width), nn.Tanh(), nn.Linear(width, width)
            )
        if kind in {"registers", "unstructured"}:
            self.global_update = nn.GRUCell(width * 3, width)
        self.readout = nn.Linear(width, modulus)
        if kind == "dependency":
            self.pointer = nn.Sequential(
                nn.Linear(width * 2, width), nn.Tanh(), nn.Linear(width, 1, bias=False)
            )

    def forward(self, initial, program, intervention=None):
        state = self.value(initial.long())
        batch, slots = initial.shape
        arange = torch.arange(batch, device=initial.device)
        trace = []
        for t in range(program.shape[1]):
            dst, src, a, b = program[:, t].long().unbind(-1)
            source = state[arange, src]
            target = state[arange, dst]
            op_a, op_b = self.op(a), self.op(b)
            if self.kind == "unstructured":
                pooled = state.mean(1)
                delta = self.global_update(torch.cat((source, op_a, op_b), -1), pooled)
                state = state + delta.unsqueeze(1)
            else:
                if self.kind == "registers":
                    update = self.global_update(
                        torch.cat((source, op_a, op_b), -1), target
                    )
                elif self.kind == "hybrid":
                    update = self.update(torch.cat((target, source, op_a, op_b), -1))
                if self.kind == "dependency":
                    # Content-derived soft pointer, distinct from the supplied source address.
                    query = source.unsqueeze(1).expand(-1, slots, -1)
                    weights = (
                        self.pointer(torch.cat((state, query), -1))
                        .squeeze(-1)
                        .softmax(-1)
                    )
                    inferred = (state * weights.unsqueeze(-1)).sum(1)
                    update = self.update(torch.cat((target, inferred, op_a, op_b), -1))
                if self.kind == "shared":
                    # Reveal destination but require the shared cell to learn which slots to preserve.
                    state = state + self.destination(F.one_hot(dst, slots))
                    expand = lambda x: x.unsqueeze(1).expand(-1, slots, -1)
                    state = self.update(
                        torch.cat(
                            (state, expand(source), expand(op_a), expand(op_b)), -1
                        )
                    )
                else:
                    mask = F.one_hot(dst, slots).to(state.dtype).unsqueeze(-1)
                    state = state * (1 - mask) + update.unsqueeze(1) * mask
            if intervention is not None and t == intervention.get("step"):
                state = intervention["apply"](state)
            trace.append(self.readout(state))
        final = self.readout(state)
        return final, torch.stack(trace, 1) if trace else final.unsqueeze(1)[:, :0]


def parameter_counts(model):
    return {
        "total": sum(p.numel() for p in model.parameters()),
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }


class RawExecutor(nn.Module):
    """Byte-sequence baseline; no parsed program is supplied to this model."""

    def __init__(self, modulus=7, width=32):
        super().__init__()
        self.value = nn.Embedding(modulus, width)
        self.byte = nn.Embedding(257, width, padding_idx=0)
        self.encoder = nn.GRU(width, width, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(width * 2, width), nn.Tanh(), nn.Linear(width, modulus)
        )
        self.abstain = nn.Linear(width, 2)

    def forward(self, batch, intervention=None):
        tokens = batch["tokens"].long()
        lengths = batch["lengths"].long()
        packed = nn.utils.rnn.pack_padded_sequence(
            self.byte(tokens), lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, hidden = self.encoder(packed)
        context = hidden[-1]
        if intervention is not None:
            context = intervention(context)
        slots = self.value(batch["initial"].long())
        final = self.head(torch.cat((slots, context.unsqueeze(1).expand_as(slots)), -1))
        return {"final": final, "trace": None, "abstention": self.abstain(context)}


class DemoInducer(nn.Module):
    """Learns from symbol pairs and query; no rule ID or hidden hypothesis input."""

    def __init__(self, modulus=7, width=32):
        super().__init__()
        self.symbol = nn.Embedding(modulus, width)
        self.pair = nn.Sequential(
            nn.Linear(width * 2, width), nn.Tanh(), nn.Linear(width, width)
        )
        self.attention = nn.Linear(width * 2, 1)
        self.answer = nn.Sequential(
            nn.Linear(width * 2, width), nn.Tanh(), nn.Linear(width, modulus)
        )
        self.abstain = nn.Linear(width * 2, 2)

    def forward(self, batch, intervention=None):
        demos = batch["demonstrations"].long()
        query = self.symbol(batch["query"].long())
        pair = self.pair(
            torch.cat((self.symbol(demos[..., 0]), self.symbol(demos[..., 1])), -1)
        )
        score = self.attention(
            torch.cat((pair, query.unsqueeze(1).expand_as(pair)), -1)
        ).squeeze(-1)
        if "demo_mask" in batch:
            score = score.masked_fill(
                ~batch["demo_mask"].bool(), torch.finfo(score.dtype).min
            )
        context = (pair * score.softmax(-1).unsqueeze(-1)).sum(1)
        if intervention is not None:
            context = intervention(context)
        features = torch.cat((query, context), -1)
        return {
            "final": self.answer(features),
            "trace": None,
            "abstention": self.abstain(features),
        }


def build(variant, width=32, modulus=7):
    if variant == "raw":
        return RawExecutor(modulus, width)
    if variant == "demo":
        return DemoInducer(modulus, width)
    return Executor(modulus, width, variant)


def collate_raw(cases):
    encoded = [list(case["layout"].encode("utf-8")) for case in cases]
    lengths = torch.tensor([len(x) for x in encoded])
    tokens = torch.zeros(len(encoded), max(lengths).item(), dtype=torch.long)
    for i, row in enumerate(encoded):
        tokens[i, : len(row)] = torch.tensor(row) + 1
    return {
        "initial": torch.tensor([x["initial"] for x in cases]),
        "tokens": tokens,
        "lengths": lengths,
    }


def collate_demo(cases):
    # Symbol labels are parsed as identifiers, never as latent residue mappings.
    n = max(len(x["demonstrations"]) for x in cases)
    demos = torch.zeros(len(cases), n, 2, dtype=torch.long)
    mask = torch.zeros(len(cases), n, dtype=torch.bool)

    def ident(s):
        return int(s[1:]) if isinstance(s, str) else int(s)

    for i, case in enumerate(cases):
        for j, (x, y) in enumerate(case["demonstrations"]):
            demos[i, j] = torch.tensor([ident(x), ident(y)])
            mask[i, j] = True
    return {
        "demonstrations": demos,
        "demo_mask": mask,
        "query": torch.tensor([ident(x["query"]) for x in cases]),
    }


def matched_widths(variants, reference_width=32, modulus=7, maximum_width=256):
    """Choose nearest achievable total sizes; return actual counts and discrepancies."""
    target = parameter_counts(build(variants[0], reference_width, modulus))["total"]
    result = {}
    for variant in variants:
        choices = [
            (abs(parameter_counts(build(variant, w, modulus))["total"] - target), w)
            for w in range(1, maximum_width + 1)
        ]
        _, width = min(choices)
        count = parameter_counts(build(variant, width, modulus))["total"]
        result[variant] = {
            "width": width,
            "parameters": count,
            "target": target,
            "difference": count - target,
        }
    return result
