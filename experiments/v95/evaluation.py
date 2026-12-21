"""Program scorebook. Recompute semantic targets from raw syntax without the training interpreter."""

from collections import Counter

import torch

from .program import cases, inputs
from .world import decode_raw, verify_private


def gold(row, edited=False):
    s = row["initial"].copy()
    ops = decode_raw(row["raw"], len(s))
    if ops != decode_raw(row["raw_padded"], len(s), True):
        raise ValueError("layout")
    if edited:
        ops[-1][-1] = (ops[-1][-1] + 1) % 7
    path = []
    for dst, src, a, b in ops:
        s[dst] = sum([s[src]] * a + [b]) % 7
        path.append(s.copy())
    expected = row["intervention"] if edited else row
    if path != expected["trace"] or ops != expected["program"]:
        raise ValueError("independent interpreter")
    return path


def panels(j):
    arm = j["arm"]
    for t in (4, 8) if j["tiny"] else (4, 8, 12, 16, 24, 32):
        yield "test_" + str(t), t, 4, "clean"
    yield "known_8", 8, 4, "clean"
    yield "slots_8", 8, 6, "clean"
    yield "corrupt", 8, 4, "corrupt"
    yield "repair", 8, 4, "repair"
    if arm.startswith("demo"):
        if arm.startswith("demo_pointer"):
            yield "padded", 8, 4, "padded"
        for v in ("reverse", "rename", "scramble", "ambiguous"):
            yield v, 8, 4, v
    else:
        yield "edit", 8, 4, "edit"
        if arm.startswith("raw"):
            yield "padded", 8, 4, "padded"


def rows_for(j, label, t, slots, view):
    # Seed independent of fit and architecture. New worlds for each wave.
    return cases(
        "public-" + j["volume"],
        t,
        4 if j["tiny"] else 96,
        t,
        "train" if label.startswith("known") else "test",
        slots,
        view == "ambiguous",
    )


def score(rows, view, predictions):
    counts = Counter(
        n=len(rows),
        exact=0,
        trace=0,
        correct_abstentions=0,
        unanswerable=0,
        abstained=0,
    )
    errors = []
    first = Counter()
    for i, (r, (path, reject)) in enumerate(zip(rows, predictions, strict=True)):
        target = gold(r, view == "edit")
        if len(path) != len(target) or any(
            len(a) != len(b) or any(type(x) != int or not 0 <= x < 7 for x in a)
            for a, b in zip(path, target, strict=True)
        ):
            raise ValueError("invalid prediction")
        if type(reject) != bool:
            raise ValueError("reject schema")
        info = verify_private(r) if view == "ambiguous" else None
        known = info is None or info["identifiable"]
        counts["unanswerable"] += int(not known)
        counts["correct_abstentions"] += int(not known and reject)
        counts["abstained"] += int(reject)
        if not known:
            continue
        counts["constant_vector_zero"] += int(all(v == 0 for v in target[-1]))
        counts["copy_initial"] += int(r["initial"] == target[-1])
        counts["exact"] += int(path[-1] == target[-1] and not reject)
        if info and not info["trace_identifiable"]:
            continue
        counts["trace_eligible"] += 1
        counts["trace"] += int(path == target and not reject)
        for k, (a, b) in enumerate(zip(path, target, strict=True)):
            if a != b:
                first[str(k + 1)] += 1
                if len(errors) < 3:
                    errors.append(
                        {"index": i, "step": k + 1, "expected": b, "predicted": a}
                    )
                break
    if view == "ambiguous":
        counts["false_abstentions"] = (
            counts["abstained"] - counts["correct_abstentions"]
        )
    return {**counts, "first_errors": dict(first), "examples": errors}


@torch.no_grad()
def evaluate(model, j):
    model.eval()
    device = next(model.parameters()).device
    arm = j["arm"]
    output = {}
    for label, t, slots, view in panels(j):
        rows = rows_for(j, label, t, slots, view)
        preds = []
        for start in range(0, len(rows), 16):
            batch = rows[start : start + 16]
            args = inputs(batch, arm, device, view)
            if view == "edit":
                if arm.startswith("raw"):
                    args[1][:, -2] = 5 + slots + (args[1][:, -2] - 5 - slots + 1) % 7
                else:
                    args[1][:, -1, 3] = (args[1][:, -1, 3] + 1) % 7
            intervention = (
                {"step": t // 2 - 1, "apply": lambda state: state.roll(1, 1)}
                if view == "corrupt"
                else None
            )
            if view == "repair":
                # Diagnostic only. Replace the register contents, leave the parser untouched.
                at = t // 2 - 1
                values = torch.tensor([gold(r)[at] for r in batch], device=device)
                replacement = (
                    model.value(values)
                    if hasattr(model, "value")
                    else torch.nn.functional.one_hot(values, 7).float()
                )
                intervention = {
                    "step": at,
                    "apply": lambda state, fixed=replacement: fixed.to(state),
                }
            out = model(*args, intervention=intervention)
            if not all(torch.isfinite(z).all() for z in out):
                raise ValueError("invalid logits")
            paths = out[1].argmax(-1).tolist()
            abstain = (out[2] > 0).tolist() if len(out) == 3 else [False] * len(batch)
            preds.extend([[p, a] for p, a in zip(paths, abstain, strict=True)])
        output[label] = {**score(rows, view, preds), "predictions": preds}
    return {"panels": output}


def replay(j, result):
    if set(result["panels"]) != {k for k, *_ in panels(j)}:
        raise ValueError("coverage")
    for label, t, slots, view in panels(j):
        r = result["panels"][label]
        summary = score(rows_for(j, label, t, slots, view), view, r["predictions"])
        if summary != {k: v for k, v in r.items() if k != "predictions"}:
            raise ValueError(label)
