"""Procedural byte tasks generated separately from Gauntlet cases."""

from random import Random

import torch

FAMILIES = (
    "arithmetic",
    "overwrite",
    "erase",
    "compose",
    "conditional",
    "analogy",
    "evidence",
)


def examples(seed, n, *, transfer=False):
    rng = Random(seed)
    rows = []
    for i in range(n):
        family = FAMILIES[(seed + i) % len(FAMILIES)]
        alphabet = "uvwxyz" if transfer else "abcdef"
        a, b, c, d = rng.sample(alphabet, 4)
        j, k = rng.sample("0123456789", 2)
        flag = rng.choice("01")
        if family == "arithmetic":
            op = rng.choice("+-")
            prompt = f"mod10 {j}{op}{k}="
            answer = str((int(j) + (1 if op == "+" else -1) * int(k)) % 10)
        elif family == "overwrite":
            prompt = f"{a}:{j} {b}:{j} {a}:{k} read {a if flag == '1' else b}="
            answer = k if flag == "1" else j
        elif family == "erase":
            prompt = f"{a}:{j} {b}:{k} del {a} read {a if flag == '1' else b}="
            answer = "?" if flag == "1" else k
        elif family == "compose":
            edges = [a + b, b + c, c + d, d + a]
            rng.shuffle(edges)
            prompt = f"{' '.join(edges)} twice {a}="
            answer = c
        elif family == "conditional":
            prompt = f"if {flag} then {a} else {b}="
            answer = a if flag == "1" else b
        elif family == "analogy":
            prompt = f"{a}>{j} {b}>{k} {a if flag == '1' else b}>"
            answer = j if flag == "1" else k
        else:
            prompt = f"conf .{j} fee .{k} buy="
            answer = "Y" if 10 - int(j) > int(k) else "N"
        rows.append((family, prompt, answer))
    return rows


def encode(rows, device):
    prompts = [[257, *p.rjust(28).encode()] for _, p, _ in rows]
    labels = [ord(a) for _, _, a in rows]
    return torch.tensor(prompts, device=device), torch.tensor(labels, device=device)
