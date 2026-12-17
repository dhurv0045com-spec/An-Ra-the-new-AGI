"""Dense next-byte exposure. Eight independent 64-target records per lane."""

import hashlib
import random

import torch

from anra_v5.elendril.representation import UTF8
from experiments.x9.models import build_x9_model
from v5_model.core import packed_layout

# 1 byte family, 2 byte initial value, 12 * 4 byte instructions,
# 1 query delimiter and 12 state bytes. Use 6-bit printable state codes.
ALPH = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-_"
FAMILIES = "MBRG"


def example(seed, index, test=False):
    rng = random.Random(f"budget/{seed}/{test}/{index}")
    family = FAMILIES[index % 4]
    while True:
        start = rng.randrange(64)
        ops = [
            (rng.randrange(4), rng.randrange(64), rng.randrange(64)) for _ in range(12)
        ]
        # Split by instruction sequence alone, independent of starting value.
        key = bytes(v for op in ops for v in op)
        if (hashlib.sha256(key).digest()[0] < 32) == test:
            break
    state = start
    memory = {0: start % 63}
    trace = []
    for op, a, b in ops:
        if family == "M":
            state = (state * (2 * a + 1) + b + op) % 61
        elif family == "B":
            state = ((state ^ (a >> op)) + b) % 64
        elif family == "R":
            k = a % 4
            if op == 0:
                memory[k] = b % 63
            if op == 1:
                memory.pop(k, None)
            if op == 2 and memory.get(k, 63) % 4 == b % 4:
                memory.pop(k, None)
            state = memory.get(k, 63)
        else:
            # Walk a freshly parametrized directed edge function.
            state = a if (state >> op) & 1 else b
        trace.append(ALPH[state])
    prompt = (
        family
        + f"{start:02d}"
        + "".join(f"{op}{ALPH[a]}{ALPH[b]}|" for op, a, b in ops)
        + "?"
    )
    return prompt, "".join(trace)


def solve(prompt):
    f = prompt[0]
    x = int(prompt[1:3])
    ram = [x % 63, 63, 63, 63]
    out = ""
    for chunk in prompt[3:-2].split("|"):
        n = int(chunk[0])
        a, b = map(ALPH.index, chunk[1:])
        if f == "M":
            x = (x + 2 * a * x + b + n) % 61
        if f == "B":
            x = ((x ^ (a // (2**n))) + b) & 63
        if f == "R":
            i = a & 3
            if n == 0:
                ram[i] = b % 63
            elif n == 1 or (n == 2 and (ram[i] & 3) == (b & 3)):
                ram[i] = 63
            x = ram[i]
        if f == "G":
            x = (b, a)[(x // (2**n)) % 2]
        out += ALPH[x]
    return out


def build(arm, scale, seed):
    return build_x9_model("X9-Metacog", scale=scale, seed=seed).core


def loss(model, arm, seed, step, batch_size):
    # Flatten independent records into the batch dimension. No padding, no cross-record attention.
    n = batch_size * 8
    seqs = [
        [UTF8.bos_id, *UTF8.encode("".join(example(seed, i)))]
        for i in range(step * n, (step + 1) * n)
    ]
    ids = torch.tensor(seqs, device=next(model.parameters()).device)
    if ids.shape != (n, 65):
        raise ValueError("unexpected record width")
    inp = ids[:, :-1]
    pos, mask = packed_layout(torch.zeros_like(inp), torch_module=torch)
    logp = model(inp, pos, mask).float().log_softmax(-1)
    return -logp.gather(-1, ids[:, 1:, None]).mean()


@torch.inference_mode()
def evaluate(model, arm, seed, tiny=False):
    model.eval()
    rows = []
    for start in range(0, 8 if tiny else 384, 32):
        prompts = [
            example(seed, i, True)[0] for i in range(start, start + (8 if tiny else 32))
        ]
        ids = torch.tensor(
            [[UTF8.bos_id, *UTF8.encode(p)] for p in prompts],
            device=next(model.parameters()).device,
        )
        for _ in range(12):
            pos, mask = packed_layout(torch.zeros_like(ids), torch_module=torch)
            ids = torch.cat(
                [ids, model(ids, pos, mask)[:, -1].argmax(-1, keepdim=True)], 1
            )
        rows.extend(ids[:, -12:].tolist())
    return {"seed": seed, "arm": arm, "tiny": tiny, "rows": rows}


def replay(r):
    if len(r["rows"]) != (8 if r["tiny"] else 384):
        raise ValueError("coverage")
    out = {}
    for i, pred in enumerate(r["rows"]):
        prompt, target = example(r["seed"], i, True)
        if (
            solve(prompt) != target
            or len(pred) != 12
            or any(type(v) != int or not 0 <= v < 260 for v in pred)
        ):
            raise ValueError("invalid record")
        hits = [a == b for a, b in zip(pred, UTF8.encode(target), strict=True)]
        for key, val in (
            ("trace", all(hits)),
            ("final", hits[-1]),
            ("positions", sum(hits) / 12),
        ):
            out.setdefault(prompt[0] + "_" + key, []).append(val)
    return {k: sum(v) / len(v) for k, v in out.items()}
