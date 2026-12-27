"""A recurrent neural choice head for Xavier 14. The tokenizer exposes operands, never results."""

import re

import torch
from torch import nn
from torch.nn import functional as F

from .xavier14 import Xavier14
from .xavier14_online import Online

OPS = ("add", "sub", "mul", "mod", "map", "read", "policy", "byte")
ACTIONS = ("ANSWER:A", "ANSWER:B", "ABSTAIN", "QUERY")
N = 128


def tokenize(text):
    """Normalize scalar assignments and lists. Ignore annotations, task IDs and evaluation controls."""
    slots = {}
    for line in text.splitlines():
        line = re.sub(
            r"^(?:facts:\s*|[-*]\s*(?:given\s+)?)",
            "",
            line.strip(),
            flags=re.IGNORECASE,
        )
        for field in re.split(r";\s*(?=[a-zA-Z_]\w*\s*=)", line):
            m = re.fullmatch(r"([\w ]+?)\s*[:=]\s*(.+)", field.strip().rstrip("."))
            if m:
                key = m[1].lower().replace(" ", "_")
                if key in slots and slots[key] != m[2]:
                    raise ValueError("conflict")
                slots[key] = m[2]
    return slots


class Neural14(nn.Module):
    """Frozen byte representation plus one shared learned transition function."""

    def __init__(self, base):
        super().__init__()
        self.online = Online()
        self.base = base.eval().requires_grad_(False)
        self.project = nn.Linear(base.width, 128)
        self.transition = nn.Sequential(
            nn.Linear(128 + 8 + 32 + 81 + 4, 768),
            nn.SiLU(),
            nn.Linear(768, 768),
            nn.SiLU(),
            nn.Linear(768, 260),
        )
        self.register_buffer("symbols", torch.empty(N, base.width))

    @torch.no_grad()
    def encode_symbols(self):
        # Reuse actual single-token Xavier hidden states. Clear common anisotropy.
        ids = torch.arange(N, device=self.symbols.device)[:, None]
        h = self.base.forward_with_meta(ids)["hidden_states"][-1][:, 0]
        self.symbols.copy_(F.normalize(h - h.mean(0), dim=1) * 8)

    def step(self, h, op, operand=None, demos=None, features=None, mode=0):
        z = self.project(h)
        shape = (*z.shape[:-1],)
        if isinstance(op, int):
            op = torch.full(shape, op, device=z.device)
        if operand is None:
            operand = z.new_zeros((*shape, 32))
        if demos is None:
            demos = z.new_zeros((*shape, 81))
        if features is None:
            features = z.new_zeros((*shape, 4))
        code = torch.cat(
            [z, F.one_hot(op, 8).float() * 6, operand * 6, demos * 4, features * 6], -1
        )
        hidden = self.transition[:-1](code)
        if mode == 1:
            hidden = torch.zeros_like(hidden)
        elif mode == 2:
            a, b = hidden.chunk(2, -1)
            # Orthogonal perturbation of the representation, identical per-pair norm.
            c, s = 0.98, (1 - 0.98**2) ** 0.5
            hidden = torch.cat((a * c - b * s, a * s + b * c), -1)
        return self.transition[-1](hidden)

    def forward(self, tokens):
        # Auxiliary byte prediction trained against the frozen next-byte distribution.
        return self.step(self.base.forward_with_meta(tokens)["hidden_states"][-1], 7)

    def sequence(self, x, ops, mode, limit):
        if not 0 <= x < N or not 1 <= len(ops) <= 32:
            raise ValueError
        state = self.symbols[x : x + 1]
        for op, k in ops[:limit]:
            if not 0 <= k < 32:
                raise ValueError
            arg = state.new_zeros(1, 32)
            arg[0, k] = 1
            logits = self.step(state, op, arg, mode=mode)[:, :N]
            state = logits.softmax(-1) @ self.symbols
        return logits[0], min(len(ops), limit)

    def memory(self, keys, values, start, hops, mode, limit):
        # Attention over all observations at every hop. No pointer chasing in Python.
        vocab = list(dict.fromkeys([*keys, *values, start]))
        if not 1 <= hops <= 32 or not 1 <= len(keys) <= 128:
            raise ValueError
        eye = torch.eye(len(vocab), device=self.symbols.device)
        k = eye[[vocab.index(v) for v in keys]]
        v = eye[[vocab.index(y) for y in values]]
        query = eye[vocab.index(start)]
        age = torch.linspace(-1, 1, len(keys), device=eye.device)
        for _ in range(min(hops, limit)):
            similarity = k @ query
            features = torch.stack(
                [similarity, age, torch.ones_like(age), torch.zeros_like(age)], 1
            )
            scores = self.step(
                self.symbols.new_zeros(len(keys), self.base.width),
                5,
                features=features,
                mode=mode,
            )[:, 0]
            query = scores.softmax(0) @ v
        return dict(zip(vocab, query.tolist(), strict=True)), min(hops, limit)

    def infer(self, f, mode, limit):
        if "ops" in f:
            program = []
            for token in f["ops"].split(","):
                m = re.fullmatch(r"([a-z]+)\s*(\d+)", token.strip())
                if not m or m[1] not in OPS[:4]:
                    raise ValueError
                program.append((OPS.index(m[1]), int(m[2])))
            return self.sequence(int(f["x0"]), program, mode, limit)
        if "edges" in f:
            edges = [
                re.split(r"\s*->\s*(?:next=)?", e.strip())
                for e in f["edges"].split("|")
            ]
            return self.memory(
                *zip(*edges, strict=True), f["start"], int(f["hops"]), mode, limit
            )
        if "stream" in f:
            keys, values = [], []
            for item in f["stream"].split(";"):
                m = re.fullmatch(r"(SET|DEL)\((\w+)(?:,\s*([-\w]+))?\)", item.strip())
                if not m or (m[1] == "SET") != (m[3] is not None):
                    raise ValueError
                keys.append(m[2])
                values.append(m[3] or "TOMBSTONE")
            return self.memory(keys, values, f["query_key"], 1, mode, limit)
        if "prior_a" in f:
            vals = [
                float(f[k])
                for k in ("prior_a", "sensor_reliability", "query_fee_ratio")
            ]
            vals.append(float(f.get("wrong_penalty", 1.5)))
            if not all(0 <= x <= 1 for x in vals[:3]) or not 1 <= vals[3] <= 3:
                raise ValueError
            y = self.step(
                self.symbols.new_zeros(1, self.base.width),
                6,
                features=self.symbols.new_tensor([vals]),
                mode=mode,
            )
            return dict(zip(ACTIONS, y[0, :4].tolist(), strict=True)), 1
        if "demos" in f:
            matrix = self.symbols.new_zeros(1, 81)
            q = int(f["test_x"])
            if not 0 <= q < 9:
                raise ValueError
            for item in f["demos"].split(";"):
                m = re.fullmatch(r"(?:\w+:)?([0-8])->[A-Za-z_]*([0-8])", item.strip())
                if m:
                    matrix[0, 9 * int(m[1]) + int(m[2])] = 1
            # A single observation does not identify a mapping. Preserve the
            # frozen neural prior on insufficient or contradictory evidence.
            counts = matrix.view(9, 9).sum(1)
            if (counts > 1).any() or (counts > 0).sum() < 2:
                raise ValueError("ambiguous examples")
            return self.step(self.symbols[q : q + 1], 4, demos=matrix, mode=mode)[
                0, :9
            ], 1
        expr = re.search(
            r"\b(\w+)\s*([+*%-])\s*(\w+)\b", f.get("query", f.get("question", ""))
        )
        if not expr:
            raise ValueError
        return self.sequence(
            int(f[expr[1]]), [("+-*%".index(expr[2]), int(f[expr[3]]))], mode, limit
        )

    @torch.no_grad()
    def choices(self, prompts, candidates, mode=0, max_k=None, trace=None):
        out = []
        for text, cs in zip(prompts, candidates, strict=True):
            try:
                f = tokenize(text)
                y, depth = self.infer(f, mode, max_k or 32)
                row = {}
                for c in cs:
                    name = c.removeprefix("ANSWER:")
                    if isinstance(y, dict):
                        row[c] = y.get(c, y.get(name, 0.0))
                    else:
                        key = int(re.sub(r"^[A-Za-z_]+", "", name))
                        if not 0 <= key < len(y):
                            raise ValueError
                        row[c] = float(y[key])
            except (KeyError, ValueError, TypeError):
                row = self.base.choices([text], [cs])[0]
                depth = 2
            if trace is not None:
                trace.append(depth)
            out.append(row)
        return out

    def export(self):
        return {
            "format": "neural14.1",
            "base": self.base.export(),
            "extra": {
                k: v for k, v in self.state_dict().items() if not k.startswith("base.")
            },
        }

    @classmethod
    def load(cls, path, device):
        from io import BytesIO

        obj = torch.load(path, map_location="cpu", weights_only=True)
        if obj["format"] != "neural14.1":
            raise ValueError("unexpected format")
        buf = BytesIO()
        torch.save(obj["base"], buf)
        buf.seek(0)
        m = cls(Xavier14.load(buf))
        m.online.restore(obj["extra"])
        expected = {k for k in m.state_dict() if not k.startswith("base.")}
        if set(obj["extra"]) != expected:
            raise ValueError("missing or unexpected neural weights")
        m.load_state_dict({**m.state_dict(), **obj["extra"]})
        return m.to(device).eval()


def hooks(m):
    def data(cases, renderer):
        return [renderer.render(c) for c in cases], [list(c.candidates) for c in cases]

    def ablate(mode, cases, renderer):
        return m.choices(*data(cases, renderer), mode={"mute": 1, "sham": 2}[mode])

    def stopping(cases, renderer):
        args = data(cases, renderer)
        trace = []
        full = m.choices(*args, trace=trace)
        fast = m.choices(*args, max_k=1)
        diff = [
            float(
                (
                    torch.tensor(list(a.values())).softmax(0)
                    - torch.tensor(list(b.values())).softmax(0)
                )
                .abs()
                .mean()
            )
            for a, b in zip(full, fast, strict=True)
        ]
        return {
            "coupling_delta": sum(diff) / len(diff),
            "steps_vary": len(set(trace)) > 1,
            "steps_executed_set": sorted(set(trace)),
        }

    return {
        "module": m,
        "forward_logits_fn": m,
        "score_choices_fn": m.choices,
        "ablate_fn": ablate,
        "stopping_diag_fn": stopping,
    }


def load_bundle(checkpoint_path, device, io_contract):
    return hooks(Neural14.load(checkpoint_path, device))
