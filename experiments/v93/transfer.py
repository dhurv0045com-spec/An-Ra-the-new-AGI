"""S20 transfer probe for finite G/T/U operators on the V92 decision core.

Inputs are plain UTF-8 prompts ``x=NN;ops=G,T;answer=``. The learner sees no
tables, latent labels, or solver state; only supervised prompt/answer pairs.
"""

from __future__ import annotations

import random
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from anra_v5.elendril.representation import UTF8
from experiments.x9.donors import _class_ce

N = 16
G = tuple((5 * i + 3) % N for i in range(N))
T = tuple(0 if i < 4 else (i % 3) + 1 for i in range(N))
RIVAL = tuple(0 if i < 4 else ((i + 1) % 3) + 1 for i in range(N))
U = tuple((3 * i + 1) % N for i in range(N))
TABLES = (G, T, U)
ARMS = (
    "catalyst",
    "hidden",
    "direct",
    "prefix",
    "mispaired",
    "histogram",
    "replay",
    "reset",
    "weights_only",
    "donor",
    "donor_sham",
)
PANELS = {
    "primitive": ((1,),),
    "g": ((0,),),
    "a_shared": ((0, 0), (0, 0, 0), (1, 1, 1)),
    "b_fit": ((2, 0), (0, 2), (2, 2), (2, 0, 0)),
    "catalyst": ((1, 0),),
    "u": ((2,),),
    "cross_task": ((2, 1), (1, 2), (2, 0, 1), (1, 0, 2)),
    "long": ((0, 1, 0, 0, 1, 0), (1, 0, 1, 0, 0, 1, 0, 0)),
}


def _apply(x: int, word: tuple[int, ...], tables=TABLES) -> int:
    for op in word:
        x = tables[op][x]
    return x


def _permutation(seed: int) -> tuple[int, ...]:
    rng = random.Random(730019 + seed)
    p = list(range(N))
    rng.shuffle(p)  # canonical state -> displayed state
    return tuple(p)


def _prompt(x: int, word: tuple[int, ...]) -> str:
    return f"x={x:02d};ops={','.join('GTU'[i] for i in word)};answer="


class TransferModel(nn.Module):
    def __init__(self, base: nn.Module):
        super().__init__()
        self.base = base
        width = int(base.core.config.width)
        self.readout = nn.Linear(width, N)
        self.teacher = None  # Optional externally loaded V92 (3,16,16) raw logits.

    def forward(self, prompts: list[str]) -> torch.Tensor:
        device = next(self.parameters()).device
        rows = [UTF8.encode(s) for s in prompts]
        if not rows or max(map(len, rows)) > self.base.core.config.context_length:
            raise ValueError("empty batch or prompt exceeds core context")
        length = max(map(len, rows))
        pad = UTF8.pad_id
        ids = torch.full((len(rows), length), pad, dtype=torch.long, device=device)
        positions = torch.zeros_like(ids)
        segments = torch.full((len(rows), length), -1, dtype=torch.long, device=device)
        for b, row in enumerate(rows):
            n = len(row)
            ids[b, :n] = torch.tensor(row, dtype=torch.long, device=device)
            segments[b, :n] = 0
        from v5_model.core import packed_layout

        positions, mask = packed_layout(segments, torch_module=torch)
        hidden = self.base.core.forward_hidden(ids, positions, mask)
        last = torch.tensor([len(r) - 1 for r in rows], device=device)
        return self.readout(hidden[torch.arange(len(rows), device=device), last])


def wrap(base: nn.Module, seed: int) -> nn.Module:
    """Attach a trainable 16-way terminal readout; caller supplies V92 S20 base."""
    torch.manual_seed(seed + 81001)
    model = TransferModel(base)
    model.register_buffer(
        "state_permutation", torch.tensor(_permutation(seed), dtype=torch.long)
    )
    return model


def _curriculum(arm: str, phase_b: bool):
    if phase_b:
        # Common post-boundary B stream. It deliberately excludes arm-specific
        # prefix/sham labels and uses only the fixed UG/ GU/ UU/ UGG sequences.
        return ((2, 0), (0, 2), (2, 2), (2, 0, 0))
    if arm in ("hidden",):
        return ((0, 0), (0, 0, 0), (1, 1, 1), (1, 1))
    if arm == "direct":
        return ((0, 0), (0, 0, 0), (1, 1, 1), (1,))
    if arm not in ARMS:
        raise ValueError(arm)
    return ((0, 0), (0, 0, 0), (1, 1, 1), (1, 0))


def _sample(arm: str, seed: int, step: int, batch_size: int, boundary: int):
    phase_b = step >= boundary
    # Replay control replaces every fourth B microbatch with an A microbatch.
    if arm == "replay" and phase_b and (step - boundary) % 4 == 3:
        phase_b = False
    rng = random.Random(f"v93:{seed}:{step}")
    words = _curriculum(arm, phase_b)
    word = words[rng.randrange(len(words))]
    xs = [rng.randrange(N) for _ in range(batch_size)]
    return xs, word, phase_b


def _teacher_loss(model, arm, xs, word, perm):
    teach = getattr(model, "teacher", None)
    if teach is None:
        return None
    if tuple(teach.shape) != (3, N, N):
        raise ValueError("model.teacher must be V92 raw logits with shape (3,16,16)")
    probs = teach.detach().softmax(-1)
    # Apply permutation to input and output coordinates. Sham preserves each
    # row's output histogram while cyclically shifting class identities.
    inv = torch.argsort(perm)
    aligned = probs[:, inv, :][:, :, inv]
    if arm == "donor_sham":
        aligned = aligned.roll(1, dims=-1)
    loss = 0.0
    for op in word:
        inp = perm[torch.tensor(xs, device=teach.device)]
        targets = aligned[op, inp]
        loss = loss + F.kl_div(
            model._current_logits.log_softmax(-1), targets, reduction="batchmean"
        )
    return loss / len(word)


def loss(
    model: nn.Module, arm: str, seed: int, step: int, batch_size: int, boundary: int
):
    """One deterministic microbatch loss. B examples are arm-matched by seed/step."""
    if arm not in ARMS or step < 0 or batch_size < 1 or boundary < 1:
        raise ValueError("invalid transfer loss arguments")
    xs, word, phase_b = _sample(arm, seed, step, batch_size, boundary)
    perm = model.state_permutation.tolist()
    labels = [_apply(x, word) for x in xs]
    displayed_x = [perm[x] for x in xs]
    displayed_y = [perm[y] for y in labels]
    prompts = [_prompt(x, word) for x in displayed_x]
    logits = model(prompts)
    ce = _class_ce(logits, torch.tensor(displayed_y, device=logits.device))
    if not phase_b and arm in ("prefix", "mispaired", "histogram"):
        prefix_y = [_apply(x, word[:1]) for x in xs]
        prefix_y = [perm[y] for y in prefix_y]
        if arm == "mispaired":
            prefix_y = prefix_y[1:] + prefix_y[:1]
        elif arm == "histogram":
            # Every input is trained toward the empirical batch label distribution.
            counts = (
                torch.bincount(torch.tensor(prefix_y), minlength=N)
                .to(logits.device)
                .float()
            )
            target_dist = (counts / counts.sum()).expand(len(prefix_y), -1)
            p_logits = model([_prompt(x, word[:1]) for x in displayed_x])
            ce = ce + 0.5 * -(target_dist * p_logits.log_softmax(-1)).sum(-1).mean()
            return ce
        # Aux prefix question has the same prompt format and counts as ordinary examples.
        p_logits = model([_prompt(x, word[:1]) for x in displayed_x])
        ce = ce + 0.5 * _class_ce(
            p_logits, torch.tensor(prefix_y, device=logits.device)
        )
    if not phase_b and arm in ("donor", "donor_sham"):
        # Teacher is an additional soft prefix target, never used on B.
        if model.teacher is None:
            raise ValueError("donor arms require model.teacher with V92 raw logits")
        pre = word[:1]
        model._current_logits = model([_prompt(x, pre) for x in displayed_x])
        donor = _teacher_loss(model, arm, xs, pre, model.state_permutation)
        ce = ce + 0.5 * donor
        del model._current_logits
    return ce


@torch.no_grad()
def evaluate(model: nn.Module, arm: str, seed: int):
    model.eval()
    p = model.state_permutation.tolist()
    rows = {}
    for panel, words in PANELS.items():
        for wi, word in enumerate(words):
            prompts = [_prompt(p[x], word) for x in range(N)]
            raw = model(prompts).argmax(-1).tolist()
            rows[f"{panel}:{wi}"] = {
                "word": list(word),
                "predictions": raw,
                "targets": [p[_apply(x, word)] for x in range(N)],
            }
    return {"seed": int(seed), "arm": arm, "predictions": rows}


def replay(result: dict[str, Any]) -> dict[str, float]:
    """Independently score saved raw predictions; output is flat and numeric."""
    if set(result["predictions"]) != {
        f"{panel}:{i}" for panel, ws in PANELS.items() for i in range(len(ws))
    }:
        raise ValueError("transfer panel coverage mismatch")
    out = {}
    p = _permutation(int(result["seed"]))
    hits = total = 0
    for panel, words in PANELS.items():
        phit = pn = 0
        for i, word in enumerate(words):
            row = result["predictions"][f"{panel}:{i}"]
            pred, target = row["predictions"], row["targets"]
            if len(pred) != N or len(target) != N:
                raise ValueError("raw prediction row must contain 16 states")
            table = list(range(N))
            for symbol in word:
                table = [TABLES[symbol][j] for j in table]
            expected = [p[j] for j in table]
            if any(type(v) is not int or v not in range(N) for v in pred):
                raise ValueError("Invalid state")
            if row.get("word") != list(word) or target != expected:
                raise ValueError("saved labels do not match independently composed map")
            if panel == "primitive":
                distinct = [x for x in range(N) if T[x] != RIVAL[x]]
                out["t_distinct"] = sum(pred[x] == p[T[x]] for x in distinct) / len(
                    distinct
                )
                out["rival_distinct"] = sum(
                    pred[x] == p[RIVAL[x]] for x in distinct
                ) / len(distinct)
            n = sum(int(a == b) for a, b in zip(pred, target, strict=True))
            phit += n
            pn += N
        out[panel] = phit / pn
        hits += phit
        total += pn
    out["overall"] = hits / total
    return out
