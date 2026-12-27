"""Separate generator and judge for frozen Phase I transfer."""

import json
import random
import sys
from pathlib import Path
from time import process_time

import torch

from experiments.dia03.loom import digest
from experiments.janus_unified.mind import adapter, exact
from gauntlet.v4.bundle import load_handoff_bundle
from tools.janus_session import load

SCHEDULES = {"rare": (1, 1, 0, 1), "alternating": (1, 0, 1, 0), "third": (2, 0, 2, 1)}
POLICIES = (
    "full",
    "positive",
    "random",
    "recent",
    "always",
    "single",
    "exact",
    "meridian",
)


def make_cases(seed, order, n):
    rng = random.Random(seed)
    sign = lambda x: [int(bit) * 2 - 1 for bit in f"{x:08b}"]
    cases = []
    for _ in range(n):
        words = [
            sign(v if rng.randrange(2) else 255 - v)
            for v in rng.sample(range(1, 128), 21)
        ]
        rules = [rng.sample(range(8), 8) for _ in range(3)]

        def answer(x, k=0, rules=rules):
            return [x[j] for j in rules[k]]

        old = [
            x + answer(x, k) + [0, 1, 0, 0]
            for x, k in zip(words[:4], order, strict=True)
        ]
        x = words[4]
        candidates = rng.sample(
            [a for a in range(256) if a.bit_count() == x.count(1)], 6
        )
        feedback = [
            x + sign(a) + [0, 0, 1 if sign(a) == answer(x) else -1, 0]
            for a in candidates
        ]
        cases.append(
            (
                old + feedback + [[0] * 20] * 3,
                words[5:13],
                list(map(answer, words[5:13])),
                words[13:],
                list(map(answer, words[13:])),
            )
        )
    return tuple(torch.tensor(t, dtype=torch.float32) for t in zip(*cases, strict=True))


@torch.no_grad()
def score(model, mode, case):
    h, pool, labels, q, gold = case
    h = h.clone()
    if mode == "recent":
        h[:, :4] = 0
    if mode == "positive":
        h[h[:, :, 18] == -1] = 0

    def forward(inputs):
        return exact(h, inputs) if mode == "exact" else model(h, inputs, mode)

    used = torch.zeros(len(h), 8, dtype=torch.bool)
    refined = 0
    rows = torch.arange(len(h))
    for step in range(3):
        p, _, route, _ = forward(pool)
        refined += int(route.sum())
        score = (p * (1 - p)).sum(-1)
        if mode == "random":
            score.zero_()
        idx = score.masked_fill(used, -torch.inf).argmax(-1)
        used[rows, idx] = True
        h[:, 10 + step, :8] = pool[rows, idx]
        h[:, 10 + step, 8:16] = labels[rows, idx]
        h[:, 10 + step, 17] = 1
    p, _, route, _ = forward(q)
    refined += int(route.sum())
    if not (used.sum(1) == 3).all() or not p.isfinite().all():
        raise ValueError("bad prediction or exposure")
    rank = p.argsort(dim=-1, descending=True, stable=True).argsort(-1)
    preserve = rank < (q > 0).sum(-1, keepdim=True)
    return {
        "threshold": int(((p > 0.5) == (gold > 0)).all(-1).sum()),
        "preserve": int((preserve == (gold > 0)).all(-1).sum()),
        "refined": refined,
    }


def run(folder):
    torch.set_num_threads(1)
    report = json.loads(
        Path("Experiment Result/BALAH/JANUS_UNIFIED_B.json").read_bytes()
    )
    counts = {}
    elapsed = dict.fromkeys(POLICIES, 0.0)
    for j, seed in enumerate((307, 311, 313)):
        models = {}
        for arm in ("meridian", "conditioned"):
            name = f"{arm}-{seed}"
            path = folder / name
            expected = next(
                r["weights"] for r in report["records"] if r["name"] == name
            )
            m = (
                load(path / "weights.pt")
                if arm == "conditioned"
                else load_handoff_bundle(path / "handoff.zip", device="cpu").module
            )
            if adapter(m, name).get_parameter_digest() != expected:
                raise ValueError("unregistered checkpoint")
            models[arm] = m.eval()
        counts[str(seed)] = {}
        for panel, order in SCHEDULES.items():
            case = make_cases(80201 + j, order, 128)
            result = {}
            for m in POLICIES:
                start = process_time()
                result[m] = score(
                    models["meridian" if m == "meridian" else "conditioned"], m, case
                )
                elapsed[m] += process_time() - start
            counts[str(seed)][panel] = result
    totals = {
        m: {
            key: [
                sum(panel[m][key] for panel in rows.values())
                for rows in counts.values()
            ]
            for key in ("threshold", "preserve", "refined")
        }
        for m in POLICIES
    }
    checks = {}
    for m in POLICIES[1:]:
        delta = [
            a - b
            for key in ("threshold", "preserve")
            for a, b in zip(totals["full"][key], totals[m][key], strict=True)
        ]
        checks[m] = (
            min(delta) > 0
            if m != "always"
            else min(delta) >= -30
            and sum(totals["full"]["refined"]) < sum(totals[m]["refined"])
        )
    return {
        "checkpoint_digest": digest([r["weights"] for r in report["records"]]),
        "words_per_policy": 9216,
        "counts": counts,
        "totals": totals,
        "passed": checks,
        "cpu_seconds": elapsed,
        "scientifically_complete": False,
    }


if __name__ == "__main__":
    out = run(Path(sys.argv[1]))
    path = Path(sys.argv[2])
    if path.exists():
        old = json.loads(path.read_bytes())
        if any(out[k] != v for k, v in old.items() if k != "cpu_seconds"):
            raise ValueError("transfer replay drift")
    else:
        path.write_bytes((json.dumps(out, indent=2) + "\n").encode())
    print(out["passed"], out["totals"])
