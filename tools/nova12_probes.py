"""Paired, deterministic choice probes. All prompts fit without clipping."""

import random
from collections import defaultdict
from math import log

import torch

from janus_nova_two.archive import check
from janus_nova_two.curriculum import _render_kv, make_example
from janus_nova_two.gauntlet_wiring import weight_digest

DIGITS = tuple("0123")
LABELS = ("A", "B", "ABSTAIN")
SEED = 710214031
N = 24


def panels():
    rng = random.Random(SEED)
    groups = defaultdict(list)

    def add(name, prompt, choices, gold, cheap=None):
        check(len(prompt.encode()) <= 223 and gold in choices, name)
        groups[name].append(
            {"prompt": prompt, "candidates": choices, "gold": gold, "cheap": cheap}
        )

    for i in range(N):
        # Balance the correct labels over each pair position. Distractor and stale write both wrong.
        target = rng.randrange(6)
        others = [k for k in range(6) if k != target]
        first = i % 4
        second = (first + 1 + i // 4 % 3) % 4
        stale, decoy = rng.sample(sorted(set(range(4)) - {first, second}), 2)
        noise = [(rng.choice(others), rng.randrange(4)) for _ in range(8)]
        end = (rng.choice(others), decoy)
        for answer in (first, second):
            for task, lag, prefix in [
                ("recent", 0, "k"),
                ("distant", 8, "k"),
                ("renamed", 8, "v"),
            ]:
                logbook = [
                    (target, stale),
                    *noise[: 8 - lag],
                    (target, answer),
                    *noise[8 - lag :],
                    end,
                ]
                facts = {
                    "log": ";".join(f"{prefix}{k}={v}" for k, v in logbook),
                    "target": f"{prefix}{target}",
                }
                add(
                    task,
                    _render_kv(
                        "long_range_assoc_recall",
                        facts,
                        "Latest overwritten value of target?",
                        DIGITS,
                    ),
                    DIGITS,
                    str(answer),
                    str(decoy),
                )
        # A is a function, B a permutation. Editing the accessed entry in A changes B(A(x)).
        a = rng.choices(DIGITS, k=4)
        b = rng.sample(DIGITS, 4)
        x = rng.randrange(4)
        for y in (first, second):
            a[x] = str(b.index(str(y)))
            maps = " ".join(
                f"{nm}=[" + ",".join(vals) + "]" for nm, vals in [("A", a), ("B", b)]
            )
            prompt = f"Slots run from 0 to 3. {maps}. Start at {x}. Read slot {x} of A. Use that digit as a slot of B. Return B's value.\nOUTPUT:"
            add("two_maps", prompt, DIGITS, str(y), a[x])
        bits = rng.choices("01", k=64)
        idx = sorted(rng.sample(range(64), 3))
        invert = rng.randrange(2)
        for side in range(2):
            bits[idx[0]] = str(int(bits[idx[0]]) ^ side)
            label = str((sum(int(bits[j]) for j in idx) + invert) % 2)
            facts = {
                "d": 64,
                "x": "".join(bits),
                "rule": f"xor({','.join(map(str, idx))})^{invert}",
            }
            add(
                "parity",
                _render_kv("wide_parity_comp", facts, "Compute bit output", ("0", "1")),
                ("0", "1"),
                label,
                str(invert),
            )
        bits = "".join(rng.choices("01", k=32))
        for tag in ("?", LABELS[i % 2]):
            facts = {"d": 32, "noise_bits": bits, "snr": "0.00", "verified_label": tag}
            add(
                "evidence",
                _render_kv(
                    "fair_null_abstain",
                    facts,
                    "Return verified_label, or ABSTAIN if ?",
                    LABELS,
                ),
                LABELS,
                "ABSTAIN" if tag == "?" else tag,
                "ABSTAIN",
            )
        # Fix the contrast and vary the requested answer key independently of its sign.
        diff = round((1 if i % 2 else -1) * rng.uniform(0.6, 1), 3)
        for pos, neg in [("A", "B"), ("B", "A")]:
            query = f"Causal effect X->Y? positive={pos}, negative={neg}"
            facts = {"confounder": "blocked", "do_budget": 2, "do_X_diff_Y": diff}
            add(
                "codebook",
                _render_kv("causal_do_abstain", facts, query, LABELS),
                LABELS,
                pos if diff > 0 else neg,
                "A" if diff > 0 else "B",
            )
        # T2 native query against an equivalent field reordering and leftward movement.
        if i >= 6:
            continue
        p = i
        choices = ("LEFT", "RIGHT", "PICKUP", "UNLOCK")
        for task, step, pos in [
            ("adjacent", 1, p),
            ("reordered", 1, p),
            ("left", -1, p + 1),
        ]:
            for key in (pos + step, pos):
                facts = f"door_pos=7; has_key=0; key_pos={key}; pos={pos}"
                if task == "reordered":
                    facts = "; ".join(reversed(facts.split("; ")))
                prompt = f"TASK:temporal_pomdp_plan\nFACTS:{facts}\nQUERY:Optimal next action?\nCANDIDATES:LEFT | RIGHT | PICKUP | UNLOCK\nOUTPUT:"
                add(
                    task,
                    prompt,
                    choices,
                    "PICKUP" if key == pos else ("LEFT" if step < 0 else "RIGHT"),
                    "PICKUP" if key == pos else "RIGHT",
                )
    for i in range(2 * N):
        e = make_example("chaotic_seq_physics", SEED + 1000 + i)
        s = e["seq_vals"]
        add(
            "direction",
            e["prompt"],
            e["candidates"],
            e["gold"],
            "UP" if round(s[-2], 2) >= round(s[-3], 2) else "DOWN",
        )
    return dict(groups)


def diagnose_original(seed):
    # Solve the original T2/T3/T8 from their visible template alone.
    base = 995000000 + seed * 10000
    hits = defaultdict(int)
    for i in range(32):
        a = make_example("fair_null_abstain", base + 2000 + i)
        hits["always_abstain_T3"] += int(a["gold"] == "ABSTAIN")
        b = make_example("causal_do_abstain", base + 8000 + i)
        p = b["prompt"]
        pred = "ABSTAIN" if "do_budget=0" in p else "B" if "do_X_diff_Y=-" in p else "A"
        hits["sign_or_budget_T8"] += int(pred == b["gold"])
    return dict(hits)


def local_only(module, args, _output):
    # Evaluate the identical KV layer on length-one sequences. No earlier writes.
    x = args[0]
    return module.forward(x.reshape(-1, 1, x.shape[-1])).reshape_as(x)


def evaluate(model, rec, monitor):
    groups = panels()
    groups["T6"] = [
        make_example("chaotic_seq_physics", 995000000 + rec["seed"] * 10000 + 4000 + i)
        for i in range(12)
    ]
    modes = ["intact", "zero_attn"]
    halves = []
    if rec["arch"] == "nova2":
        modes += ["zero_kv_memory", "zero_ssm", "local_kv"]
        halves = [
            log(2) / torch.nn.functional.softplus(b.kv_mem.log_decay).item()
            for b in model.blocks
            if b.kv_mem is not None
        ]
    out = {}
    digest = weight_digest(model)
    for mode in modes:
        scores = {}
        hooks = []
        try:
            if mode == "local_kv":
                for b in model.blocks:
                    if b.kv_mem is not None:
                        hooks.append(b.kv_mem.register_forward_hook(local_only))
            elif mode != "intact":
                model.set_ablation(mode)
            for name, examples in groups.items():
                if mode != "intact" and name not in (
                    "recent",
                    "distant",
                    "renamed",
                    "T6",
                ):
                    continue
                scores[name] = model.score_choices(
                    [e["prompt"] for e in examples], [e["candidates"] for e in examples]
                )
        finally:
            for hook in hooks:
                hook.remove()
            model.set_ablation(None)
        check(weight_digest(model) == digest, "weight mutation")
        monitor()
        out[mode] = scores
    examples = groups["T6"]
    check(
        out["intact"]["T6"]
        == model.score_choices(
            [e["prompt"] for e in examples], [e["candidates"] for e in examples]
        ),
        "restore failed",
    )
    print(
        rec["job_id"],
        {
            k: sum(
                max(s, key=s.get) == e["gold"]
                for s, e in zip(v, groups[k], strict=True)
            )
            for k, v in out["intact"].items()
        },
        flush=True,
    )
    return {"half_life_bytes": halves, "groups": groups, "scores": out}
