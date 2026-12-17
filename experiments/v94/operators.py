"""Autonomous 16-state students. Only supervision and replay access transition truth."""

import random
from functools import lru_cache

import torch
from torch import nn

from anra_v5.elendril.representation import UTF8
from experiments.v92.decision import build as backbone
from experiments.v93.transfer import G, T, TransferModel, U, _permutation, _prompt
from experiments.x9.donors import _class_ce

ARMS = (
    "terminal",
    "terminal_dense",
    "shared",
    "dense",
    "sham",
    "rotated",
    "histogram",
    "final_vector",
    "gru",
    "slots",
    "reverse",
    "staged",
    "shuffled",
    "primitive",
    "whole",
    "mixed",
    "protected",
    "head_fixed",
    "moments",
    "reset",
    "scratch",
    "frozen",
    "random_frozen",
    "direct",
    "hidden",
    "reconstruct",
    "wrong",
    "relabel",
    "exchange",
    "terminal_reverse",
    "terminal_primitive",
    "terminal_whole",
)
A = ("GG", "GGG", "TTT", "TG", "GT", "GGGG")
B = ("UG", "GU", "UU", "UGG", "GGU", "GUG")
PANELS = {
    "a_fit": A,
    "b_fit": B,
    "t": ("T",),
    "u": ("U",),
    "g": ("G",),
    "cross": ("UT", "TU", "UGT", "TGU", "GUT", "TUG"),
    "long": ("GUTGU", "UTGUT", "UGTTGU", "TGGUGU"),
    "repeat": ("UUU", "TT", "GGGGG"),
    "commuting": ("GGGGGGGGGGGGGGGGU", "UGGGGGGGGGGGGGGGG"),
}


def truth(word):
    state = list(range(16))
    for op in word:
        state = [(G, T, U)["GTU".index(op)][x] for x in state]
    return state


@lru_cache(None)
def schedule(seed, arm, boundary, phase):
    # A curriculum changes only the presentation order of an indexed batch multiset.
    words = list(B if phase else A)
    if not phase and arm in ("direct", "hidden"):
        words[3:5] = ["T", "T"] if arm == "direct" else ["TT", "TT"]
    if phase:
        words += ["GU" if arm in ("reverse", "terminal_reverse") else "UG"] * 2
    items = [(i, words[i % len(words)]) for i in range(boundary)]
    random.Random(f"order/{seed}/{phase}").shuffle(items)
    if arm == "shuffled":
        random.Random(f"shuffle/{seed}/{phase}").shuffle(items)
    if arm == "staged":
        items.sort(key=lambda v: len(v[1]))
    return items


def reconstruct(seed):
    # Recover G from observed G^2,G^3 and T from TG. Displayed coordinates only.
    p = _permutation(seed)

    def column(w):
        out = [0] * 16
        for x, y in enumerate(truth(w)):
            out[p[x]] = p[y]
        return out

    gg, ggg, tg = map(column, ("GG", "GGG", "TG"))
    g = [ggg[gg.index(i)] for i in range(16)]
    return [g, [g.index(x) for x in tg]]


class Student(TransferModel):
    def __init__(self, base, arm, seed):
        super().__init__(base)
        self.arm = arm
        width = base.core.config.width
        self.to_map = nn.Linear(width, 256)
        self.maps = nn.ParameterList(
            [nn.Parameter(torch.zeros(16, 16)) for _ in range(3)]
        )
        self.rec = nn.GRUCell(width, 16) if arm == "gru" else None
        self.terminal = arm.startswith("terminal")
        if arm == "slots":
            self.read_gate = nn.Parameter(torch.full((3,), -3.0))
            self.route = nn.Linear(width, 2)
            self.slot_delta = nn.Linear(width, 256, bias=False)
        if arm == "relabel":
            self.symbols = "KLP"
        else:
            self.symbols = "GTU"
        self.register_buffer("state_permutation", torch.tensor(_permutation(seed)))
        if arm in ("reconstruct", "wrong"):
            with torch.no_grad():
                for m, targets in zip(self.maps, reconstruct(seed)):
                    m.copy_(torch.eye(16)[targets].roll(int(arm == "wrong"), -1) * 6)
        if arm in ("frozen", "random_frozen"):
            self.base.requires_grad_(False)

    def contextual(self, strings):
        from v5_model.core import packed_layout

        ids = torch.tensor(
            [UTF8.encode(s) for s in strings], device=self.readout.weight.device
        )
        pos, mask = packed_layout(torch.zeros_like(ids), torch_module=torch)
        return self.base.core.forward_hidden(ids, pos, mask)[:, -1]

    def prepare(self):
        if self.terminal:
            return None
        h = self.contextual(["apply " + op for op in self.symbols])
        if self.rec is not None:
            return h
        logits = self.to_map(h).reshape(3, 16, 16) + torch.stack(list(self.maps))
        if self.arm == "slots":
            routes = self.route(h).softmax(-1)
            delta = self.slot_delta(h).view(3, 16, 16)
            return (logits + delta).softmax(-1) * routes[:, 0, None, None] + (
                logits - delta
            ).softmax(-1) * routes[:, 1, None, None]
        return logits.softmax(-1)

    def initial(self, xs):
        p = self.state_permutation
        return torch.eye(16, device=p.device)[p[xs]]

    def roll(self, state, word, maps, other=None, origin=None):
        if origin is None:
            origin = state
        rows = []
        if other is None:
            other = torch.zeros_like(state)
        bank = torch.stack((state, other), dim=1)
        for letter in word:
            idx = "GTU".index(letter)
            if self.arm == "sham":
                state = origin
            if self.arm == "slots":
                # The write routes two independently learned transformations into a live register.
                # Address the live register explicitly. A learned read gate tests whether
                # the previous register interferes when its content is independently changed.
                gate = self.read_gate[idx].sigmoid()
                read = bank[:, 0] * (1 - gate) + bank[:, 1] * gate
                state = read @ maps[idx]
                bank = torch.stack((state, bank[:, 0]), dim=1)
            elif self.rec is not None:
                state = self.rec(maps[idx].expand(len(state), -1), state).softmax(-1)
            else:
                state = state @ maps[idx]
            rows.append(state)
        return rows

    def trace(self, xs, word, maps=None, full=True):
        if self.terminal:
            p = self.state_permutation.tolist()
            return [
                self(
                    [_prompt(p[x], tuple("GTU".index(c) for c in word[:i])) for x in xs]
                ).softmax(-1)
                for i in (range(1, len(word) + 1) if full else [len(word)])
            ]
        return self.roll(
            self.initial(xs), word, maps if maps is not None else self.prepare()
        )


def build(arm, scale, seed):
    if arm not in ARMS:
        raise ValueError(arm)
    base = backbone("byte_value", scale, seed)
    torch.manual_seed(seed + 71)
    return Student(base, arm, seed)


def loss(model, arm, seed, step, batch_size, boundary):
    phase = step >= boundary
    index, word = schedule(seed, arm, boundary, phase)[step % boundary]
    rng = random.Random(f"states/{seed}/{phase}/{index}")
    xs = list(range(16))
    rng.shuffle(xs)
    xs = xs[:batch_size]
    maps = model.prepare()

    def term(w, dense):
        trace = model.trace(xs, w, maps, full=dense)
        terms = []
        for i, row in enumerate(trace if dense else trace[-1:]):
            last = i == len(trace) - 1 or not dense
            y = model.state_permutation[
                [truth(w if last else w[: i + 1])[x] for x in xs]
            ]
            if not last and arm == "rotated":
                y = y.roll(1)
            log = row.clamp_min(1e-25).log()
            if not last and arm == "histogram":
                terms.append(-log.mean(0)[y].mean())
            elif arm == "final_vector":
                terms.append(
                    (row - torch.eye(16, device=y.device)[y]).square().sum(-1).mean()
                )
            else:
                terms.append(_class_ce(log, y))
        return torch.stack(terms).mean()

    value = term(
        word,
        arm
        not in (
            "terminal",
            "shared",
            "final_vector",
            "direct",
            "hidden",
            "reconstruct",
            "wrong",
        ),
    )
    if arm == "exchange" and len(word) > 1:
        # Causal intervention on the learned state, no labels injected into the forward pass.
        prefix = "GG" if phase else "G"
        transported = model.roll(model.initial(xs), prefix, maps)[-1].roll(1, 0)
        output = model.roll(transported, word[1:], maps)[-1]
        target = model.state_permutation[
            [truth(prefix + word[1:])[x] for x in xs]
        ].roll(1)
        value = value + _class_ce(output.clamp_min(1e-25).log(), target)
    if (
        phase
        and arm
        in ("primitive", "whole", "mixed", "terminal_primitive", "terminal_whole")
        and step % 4 == 0
    ):
        old = (
            ("T", "G")
            if arm.endswith("primitive")
            else A
            if arm.endswith("whole")
            else ("G", "T", *A)
        )
        value = value + term(old[(step // 4) % len(old)], False)
    return value


def labels(word, seed):
    # Independent arithmetic scorer; no use of training maps.
    p = _permutation(seed)
    out = []
    for x in range(16):
        for c in word:
            x = (
                (5 * x + 3) % 16
                if c == "G"
                else (3 * x + 1) % 16
                if c == "U"
                else 0
                if x < 4
                else x % 3 + 1
            )
        out.append(p[x])
    return out


@torch.no_grad()
def evaluate(model, arm, seed, tiny=False):
    model.eval()
    maps = model.prepare()
    xs = list(range(16))
    pred = {}
    traces = {}
    for w in dict.fromkeys(w for group in PANELS.values() for w in group):
        rows = model.trace(xs, w, maps, full=not model.terminal)
        pred[w] = rows[-1].argmax(-1).tolist()
        if not model.terminal:
            traces[w] = [r.argmax(-1).tolist() for r in rows]
    swaps = {}
    if not model.terminal:
        for w in ("UT", "TU", "UGT", "TGU", "GUT", "TUG"):
            start = model.initial(xs)
            s = model.roll(start, w[:1], maps)[0]

            def finish(x, other=None, w=w, start=start):
                if other is None:
                    other = start
                return (
                    model.roll(x, w[1:], maps, other, origin=start)[-1]
                    .argmax(-1)
                    .tolist()
                )

            # Cyclic pairs are evaluated in both directions. Self and inactive memory are nulls.
            changed = s.roll(-1, 0)
            noise = torch.randn(
                s.shape, generator=torch.Generator().manual_seed(seed + len(w))
            ).to(s.device)
            noise = (
                noise
                * (changed - s).norm(dim=1, keepdim=True)
                / noise.norm(dim=1, keepdim=True).clamp_min(1e-9)
            )
            # Same mathematical intermediate state from a distinct history, G^16 = identity.
            same = model.roll(start, "G" * 16 + w[0], maps)[-1]
            corrupt = finish(changed)
            rerun = finish(model.roll(start, w[:1], maps)[0])
            # Redundant computation yields a checksum comparator. It is engineered and charged.
            flag = (changed - s).abs().sum(-1) > 0.5
            r = {
                "same_history": finish(same),
                "swap": corrupt,
                "reverse": finish(s.roll(1, 0)),
                "self": finish(s.clone()),
                "noise": finish(s + noise),
                "restart": rerun,
                "detect": flag.tolist(),
            }
            if arm == "slots":
                r["irrelevant"] = finish(s, start.roll(1, 0))
            swaps[w] = r
    return {"arm": arm, "seed": seed, "pred": pred, "traces": traces, "swaps": swaps}


def replay(r):
    pred = r["pred"]
    seed = r["seed"]
    arm = r["arm"]
    words = {w for group in PANELS.values() for w in group}
    if arm not in ARMS or set(pred) != words:
        raise ValueError("panel")

    def hits(a, b):
        if len(a) != 16 or any(type(x) != int or not 0 <= x < 16 for x in a):
            raise ValueError("state domain")
        return [x == y for x, y in zip(a, b, strict=True)]

    ok = {w: hits(pred[w], labels(w, seed)) for w in pred}
    out = {k: sum(sum(ok[w]) for w in ws) / (16 * len(ws)) for k, ws in PANELS.items()}
    out["distinguish_t"] = sum(ok["T"][4:]) / 12
    out["both_order"] = sum(x and y for x, y in zip(ok["UT"], ok["TU"])) / 16
    out["unchanged"] = sum(hits(pred["UT"], pred["TU"])) / 16
    for w in ("U", *PANELS["cross"]):
        for b in B:
            out[f"{w}_as_{b}"] = sum(hits(pred[w], labels(b, seed))) / 16
    if arm.startswith("terminal"):
        if r["traces"] or r["swaps"]:
            raise ValueError("terminal cannot exchange")
        return out
    if set(r["traces"]) != words or set(r["swaps"]) != set(PANELS["cross"]):
        raise ValueError("state coverage")
    trajectory = []
    for w, t in r["traces"].items():
        if len(t) != len(w) or t[-1] != pred[w]:
            raise ValueError("trace")
        for i, row in enumerate(t):
            trajectory.extend(hits(row, labels(w[: i + 1], seed)))
    out["step_accuracy"] = sum(trajectory) / len(trajectory)
    results = {}
    for w, d in r["swaps"].items():
        gold = labels(w, seed)
        if set(d) != {
            "same_history",
            "swap",
            "reverse",
            "self",
            "noise",
            "restart",
            "detect",
        } | ({"irrelevant"} if arm == "slots" else set()):
            raise ValueError("swap coverage")
        if len(d["detect"]) != 16 or any(type(x) != bool for x in d["detect"]):
            raise ValueError("invalid detector")
        if d["self"] != pred[w] or d["restart"] != pred[w]:
            raise ValueError("unstable replay")
        for name, v in d.items():
            if name == "detect":
                continue
            target = (
                gold[1:] + gold[:1]
                if name == "swap"
                else gold[-1:] + gold[:-1]
                if name == "reverse"
                else gold
            )
            results.setdefault(name, []).extend(hits(v, target))
        for i in range(16):
            if gold[i] != gold[(i + 1) % 16]:
                success = d["swap"][i] == gold[(i + 1) % 16]
                results.setdefault("changed", []).append(success)
                if ok[w][i] and ok[w][(i + 1) % 16]:
                    results.setdefault("conditional", []).append(success)
            for name, restart in (
                ("never", False),
                ("always", True),
                ("random", random.Random(f"{seed}/{w}/{i}").random() < 0.5),
                ("detector", d["detect"][i]),
                ("oracle", d["swap"][i] != gold[i]),
            ):
                results.setdefault("recovery_" + name, []).append(
                    d["restart" if restart else "swap"][i] == gold[i]
                )
                results.setdefault("extra_ops_" + name, []).append(
                    len(w) * int(restart) + int(name == "detector")
                )
    out["eligible_pairs"] = len(results.get("conditional", []))
    out.update({k: sum(v) / len(v) for k, v in results.items()})
    return out
