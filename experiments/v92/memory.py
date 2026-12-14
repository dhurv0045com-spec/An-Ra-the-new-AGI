"""V9.2 public raw-token memory-update experiment.

Episodes expose only UPDATE/DELETE tokens and a query key.  The prediction is
the key's live value (or ABSENT).  No hidden state, gold answer, or task rule is
provided to the model.
"""

from __future__ import annotations

import random

import torch
from torch import nn

from experiments.x9.donors import _class_ce

ARMS = ("learned", "sham", "dense", "recency", "no_match")
_ARM_ALIASES = set(ARMS)
_OPS, _KEYS, _VALUES = 2, 12, 12
_ABSENT = _VALUES


def _episode(rng: random.Random, length: int, split: str, condition: str = "mixed"):
    """Return public event tokens, query key, and label (only caller sees label)."""
    key_count = 7 if split == "train" else 12
    # Every output symbol receives training signal; heldout key identities and
    # interaction patterns, rather than untrained output rows, test transfer.
    val_count = _VALUES
    q = rng.randrange(7, 12) if condition == "unseen" else rng.randrange(key_count)
    events = []
    live = None
    for _ in range(length):
        if condition == "irrelevant" or (
            condition in ("mixed", "unseen") and rng.random() < 0.55
        ):
            k = rng.choice([x for x in range(key_count) if x != q])
        else:
            k = q
        if condition == "relevant" and k != q:
            k = q
        if rng.random() < 0.16:
            op, value = 1, 0  # DELETE key
            if k == q:
                live = None
        else:
            op, value = 0, rng.randrange(val_count)
            if k == q:
                live = value
        events.append((op, k, value))
    # Ensure all evaluation conditions exercise an actual key event.
    if not any(e[1] == q for e in events):
        op, value = 0, rng.randrange(val_count)
        # In the irrelevant-edit intervention the only relevant write comes
        # first, so a long run of other-key edits must not erase its state.
        events[0 if condition == "irrelevant" else -1] = (op, q, value)
        live = value
    return events, q, _ABSENT if live is None else live


def _batch(seed: int, step: int, batch_size: int, max_len: int, device):
    rng = random.Random(f"v92-public-stream:{seed}:{step}:{batch_size}:{max_len}")
    rows = []
    for _ in range(batch_size):
        length = rng.randint(max(4, max_len - 4), max_len)
        rows.append(_episode(rng, length, "train"))
    x = torch.zeros(batch_size, max_len, 3, dtype=torch.long)
    q = torch.zeros(batch_size, dtype=torch.long)
    y = torch.zeros(batch_size, dtype=torch.long)
    valid = torch.zeros(batch_size, max_len, dtype=torch.bool)
    for i, (events, query, label) in enumerate(rows):
        x[i, : len(events)] = torch.tensor(events)
        valid[i, : len(events)] = True
        q[i], y[i] = query, label
    return x.to(device), q.to(device), valid.to(device), y.to(device)


class MemoryReader(nn.Module):
    """Query-conditioned learned stale-state suppression over raw edits."""

    def __init__(self, arm: str, width: int, max_len: int, seed: int):
        super().__init__()
        self.arm, self.max_len = arm, max_len
        torch.manual_seed(seed)
        self.op = nn.Embedding(_OPS, width)
        self.key = nn.Embedding(_KEYS, width)
        self.value = nn.Embedding(_VALUES, width)
        self.query = nn.Embedding(_KEYS, width)
        self.event = nn.Sequential(nn.Linear(width * 3 + 2, width), nn.Tanh())
        self.score = nn.Sequential(
            nn.Linear(width * 2 + 2, width), nn.Tanh(), nn.Linear(width, 1)
        )
        self.readout = nn.Sequential(
            nn.Linear(width * 2, width), nn.Tanh(), nn.Linear(width, _VALUES + 1)
        )

    def forward(self, events: torch.Tensor, query: torch.Tensor, valid: torch.Tensor):
        b, n, _ = events.shape
        op, key, val = events.unbind(-1)
        qe = self.query(query)
        match = (key == query[:, None]).to(qe.dtype)
        relation_visible = self.arm not in ("dense", "no_match")
        event_match = match if relation_visible else torch.zeros_like(match)
        age = (
            torch.linspace(0, 1, n, device=events.device, dtype=qe.dtype)
            .view(1, n, 1)
            .expand(b, -1, -1)
        )
        # The event/query interaction lets training learn which same-key edits
        # invalidate earlier values, while age permits stale-state suppression.
        raw = torch.cat(
            (self.op(op), self.key(key), self.value(val), event_match[..., None], age),
            dim=-1,
        )
        h = self.event(raw)
        if self.arm == "no_match":
            # Retrained ablation: mute query-key relation in both attention
            # and readout, holding parameterization and exposure constant.
            logits = torch.zeros_like(match)
            qe = torch.zeros_like(qe)
        elif self.arm == "recency":
            # Reference uses a fixed recency prior among matching edits.
            logits = 12.0 * match + 8.0 * age[..., 0]
        elif self.arm == "dense":
            # Learned query-conditioned dense attention; it sees event/key and
            # query embeddings but not an explicit equality/staleness feature.
            scored = torch.cat(
                (
                    h,
                    qe[:, None].expand(-1, n, -1),
                    age,
                    torch.zeros_like(match[..., None]),
                ),
                -1,
            )
            logits = self.score(scored).squeeze(-1)
        else:
            logits = self.score(
                torch.cat((h, qe[:, None].expand(-1, n, -1), age, match[..., None]), -1)
            ).squeeze(-1)
        logits = logits.masked_fill(~valid, -1e4)
        weights = logits.softmax(-1)
        context = (weights[..., None] * h).sum(1)
        return self.readout(torch.cat((context, qe), -1))


def build(arm: str, scale: str, seed: int) -> nn.Module:
    if arm not in _ARM_ALIASES:
        raise ValueError(f"Unknown memory arm {arm!r}; expected one of {ARMS}")
    if scale not in ("S9", "S20", "tiny"):
        raise ValueError("scale must be 'S9', 'S20', or 'tiny'")
    width, length = {"tiny": (24, 9), "S9": (48, 9), "S20": (64, 20)}[scale]
    return MemoryReader(arm, width, length, seed).cpu()


def loss(
    model: nn.Module, arm: str, seed: int, step: int, batch_size: int
) -> torch.Tensor:
    if arm not in _ARM_ALIASES or model.arm != arm:
        raise ValueError("arm must match the model built for this loss")
    if step < 0 or batch_size < 1:
        raise ValueError("step must be nonnegative and batch_size positive")
    device = next(model.parameters()).device
    x, q, valid, y = _batch(seed, step, batch_size, model.max_len, device)
    if arm == "sham":
        # Matched sham: preserve the episode stream and target labels, while
        # independently scrambling the exposed key tokens (the binding rule).
        # This removes usable key-to-edit relations without injecting labels.
        gen = torch.Generator(device=device).manual_seed(seed * 1_000_003 + step)
        x = x.clone()
        x[..., 1] = torch.randint(_KEYS, x[..., 1].shape, generator=gen, device=device)
    pred = model(x, q, valid)
    return _class_ce(pred, y)


def _score_one(model, events, query, label):
    device = next(model.parameters()).device
    x = torch.zeros(1, len(events), 3, dtype=torch.long, device=device)
    valid = torch.ones(1, len(events), dtype=torch.bool, device=device)
    x[0] = torch.tensor(events, device=device)
    with torch.no_grad():
        pred = model(x, torch.tensor([query], device=device), valid)
    choice = int(pred.argmax(-1).item())
    return int(choice == label), float(pred.softmax(-1)[0, label].item()), choice


def evaluate(model: nn.Module, arm: str, seed: int) -> dict:
    if arm not in _ARM_ALIASES or model.arm != arm:
        raise ValueError("arm must match the model built for evaluation")
    rng = random.Random(f"v92-heldout-public:{seed}")
    cases = []
    # Length generalization plus independent key/value symbols and controlled
    # relevant/irrelevant edit mixtures. Each parent is one independent history.
    longer = model.max_len + 12
    specs = [
        ("length", model.max_len, "mixed", 48),
        ("length", longer, "mixed", 48),
        ("unseen_interference", longer, "unseen", 48),
        ("relevant_edits", model.max_len, "relevant", 48),
        ("irrelevant_edits", model.max_len, "irrelevant", 48),
    ]
    for stratum, n, condition, count in specs:
        for i in range(count):
            events, query, label = _episode(rng, n, "heldout", condition)
            ok, confidence, prediction = _score_one(model, events, query, label)
            cases.append(
                {
                    "parent": f"{stratum}-L{n}-{i:03d}",
                    "stratum": stratum,
                    "length": n,
                    "events": [list(e) for e in events],
                    "query": query,
                    "target": label,
                    "prediction": prediction,
                    "correct": ok,
                    "confidence": confidence,
                }
            )
    strata = {}
    for name in ("length", "unseen_interference", "relevant_edits", "irrelevant_edits"):
        subset = [r for r in cases if r["stratum"] == name]
        strata[name] = {
            "n": len(subset),
            "accuracy": sum(r["correct"] for r in subset) / len(subset),
            "per_parent": subset,
        }
    score = sum(v["accuracy"] for v in strata.values()) / len(strata)
    return {
        "score": float(score),
        "arm": arm,
        "seed": seed,
        "strata": strata,
        "n": len(cases),
        "per_parent": cases,
    }
