"""Offline Janus Nova demo and JSON interface. Only generated decision tables are executed."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .agent import Agent
from .engine import generate
from .model import Nova


def restore(path):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    model = Nova(*obj["config"])
    model.load_state_dict(obj["model"], strict=True)
    return model.eval()


def solve(model, request):
    x, y, q = request["examples"], request["labels"], request["queries"]
    circuit = generate(model, x, y, request.get("limit", 6))
    p = circuit.run(q)
    return {
        "expressions": [h.source() for h in circuit.heads],
        "predictions": (p >= 0.5).astype(int).tolist(),
        "probabilities": p.tolist(),
        "ask_for_check": (np.minimum(p, 1 - p) > 0.18).tolist(),
        "programs": [h.export() for h in circuit.heads],
    }


def demo(model):
    # Simulated device. Only ask and the initial examples cross into the agent.
    rng = np.random.default_rng(55)
    seen = set()

    def sample(n):
        rows = []
        while len(rows) < n:
            row = tuple(map(int, rng.integers(0, 2, 16)))
            if row not in seen:
                seen.add(row)
                rows.append(row)
        return np.array(rows)

    def device(x):
        return x[:, 1] ^ x[:, 7] ^ x[:, 13]

    def ask(row):
        seen.add(tuple(row))
        return int(device(row[None])[0])

    def audit():
        z = sample(16)
        return z, device(z)

    x = sample(48)
    a = Agent(model)
    receipt = a.discover(x, device(x), ask, audit, 12, 61)
    q = sample(128)
    guess = a.act(q)
    return {
        "task": "unknown binary device",
        "examples": len(x),
        "questions": len(receipt["purchases"]),
        "audit_examples": 16,
        "audit": receipt["audit"],
        "expression": receipt["expression"],
        "correct_on_128_fresh": int((np.array(guess["answer"]) == device(q)).sum()),
        "requests_for_check": sum(guess["check"]),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument(
        "--input", type=Path, help="JSON with binary examples, labels and queries"
    )
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    model = restore(args.checkpoint) if args.checkpoint else None
    data = (
        solve(model, json.loads(args.input.read_text(encoding="utf-8-sig")))
        if args.input
        else demo(model)
    )
    data["mode"] = "neural + symbolic" if model else "symbolic only"
    output = json.dumps(data, indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(output, encoding="utf-8")
    else:
        print(output)


if __name__ == "__main__":
    main()
