"""Read-only V9.4 BILLION checkpoint diagnostics. See the report for scope."""

import hashlib
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import torch

from experiments.v94 import data_budget as db
from gauntlet.v4.io_contract import (
    IOContract,
    LiveModelAdapter,
    compute_module_parameter_digest,
)
from gauntlet.v4.runner import run_single_tester, run_stage1_checkpoint


def logits(m, x):
    pos, mask = db.packed_layout(torch.zeros_like(x), torch_module=torch)
    return m(x, pos, mask)


def encode(s):
    return [db.UTF8.bos_id, *db.UTF8.encode(s)]


def gauntlet(m, key, parity=False, extend=False):
    # Forced choice by mean conditional log probability per candidate byte.
    cache = {}

    def score(prompts, choices):
        cache.clear()
        pairs = [
            (p, c)
            for p, cs in zip(prompts, choices, strict=True)
            for c in cs
            if (p, c) not in cache
        ]
        for start in range(0, len(pairs), 8):
            subset = pairs[start : start + 8]
            ids = [torch.tensor(encode(p + c)) for p, c in subset]
            x = torch.nn.utils.rnn.pad_sequence(
                ids, batch_first=True, padding_value=db.UTF8.pad_id
            )
            lp = (
                logits(m, x[:, :-1])
                .log_softmax(-1)
                .gather(-1, x[:, 1:, None])
                .squeeze(-1)
            )
            for (p, c), seq, row in zip(subset, ids, lp, strict=True):
                cache[p, c] = float(row[len(db.UTF8.encode(p)) : len(seq) - 1].mean())
        return [
            {c: cache[p, c] for c in cs} for p, cs in zip(prompts, choices, strict=True)
        ]

    adapter = LiveModelAdapter(
        model_id=key,
        architecture_id="V94-S50",
        module=m,
        device="cpu",
        io_contract=IOContract(kind="choice_scorer"),
        score_choices_fn=score,
        batch_size=8,
    )
    if extend:
        from tools.v94_judge import audit

        return audit(m, adapter)
    if parity:
        from gauntlet.v4.testers import build_compositional_tasks

        cases = build_compositional_tasks()[:4]
        serial = [adapter.predict_batch([c])[0] for c in cases]
        batch = adapter.predict_batch(cases)
        return {"serial": serial, "batch": batch}
    h = run_single_tester("H01", adapter=adapter).to_dict()
    print(key, "H01", str(h)[:370], flush=True)
    if h["status"] != "PASS":
        raise ValueError(h)
    return {"handshake": h, "stage1": run_stage1_checkpoint(adapter)}


def native(m, r, diagnostic=False):
    # Parallel causal scoring along a specified path. Greedy trace exact iff all gold-path argmaxes agree.
    def predict(prompts, paths):
        result = []
        for i in range(0, len(prompts), 24):
            x = torch.tensor(
                [
                    encode(p) + list(t[:-1])
                    for p, t in zip(prompts[i : i + 24], paths[i : i + 24], strict=True)
                ]
            )
            result.extend(logits(m, x)[:, -len(paths[0]) :].argmax(-1).tolist())
        return result

    if diagnostic:
        cases = [db.example(940019, i, True) for i in range(96)]
        base = [p for p, _ in cases]
        swap = [p[:35] + base[(i + 4) % 96][35:] for i, p in enumerate(base)]
        scores = {}
        for name, prompts in [
            ("original", base),
            ("swapped", swap),
            ("cut", [p[:35] + "?" for p in base]),
        ]:
            targets = [db.UTF8.encode(t[:8]) for _, t in cases]
            assert all(
                db.solve(p)[:8] == t[:8]
                for p, (_, t) in zip(prompts, cases, strict=True)
            )
            predictions = predict(prompts, targets)
            scores[name] = [
                tuple(x) == y for x, y in zip(predictions, targets, strict=True)
            ]
        base_hits = scores["original"]
        out = {name: sum(hits) for name, hits in scores.items()}
        out["both_intact"] = sum(
            a and b for a, b in zip(base_hits, scores["swapped"], strict=True)
        )
        mod = [db.example(701, i, True) for i in range(0, 384, 4)]
        targets = [db.UTF8.encode(t) for _, t in mod]
        predictions = predict([p for p, _ in mod], targets)
        out["modular_after_forcing_first"] = sum(
            tuple(x[1:]) == y[1:] for x, y in zip(predictions, targets, strict=True)
        )
        return out

    out = {}
    for name in ("registered", "fresh", "short8", "long16", "start_shift"):
        examples = [
            db.example(701 if name == "registered" else 940019, i, True)
            for i in range(384)
        ]
        prompts = [p for p, _ in examples]
        if name == "short8":
            prompts = [p[:35] + "?" for p in prompts]
        if name == "long16":
            prompts = [
                p[:-1] + examples[(i + 4) % 384][0][3:19] + "?"
                for i, p in enumerate(prompts)
            ]
        if name == "start_shift":
            prompts = [p[0] + f"{(int(p[1:3]) + 1) % 64:02d}" + p[3:] for p in prompts]
        gold = [db.UTF8.encode(db.solve(p)) for p in prompts]
        if name in ("registered", "fresh") and gold != [
            db.UTF8.encode(t) for _, t in examples
        ]:
            raise ValueError("Oracle mismatch")
        if name == "registered":
            saved = r["result"]["rows"]
            pred = predict(prompts, saved)
            out["saved_prefix_disagreements"] = sum(
                x != y for x, y in zip(pred, saved, strict=True)
            )
        answers = predict(prompts, gold)
        out[name] = {}
        for f in db.FAMILIES:
            idx = [i for i, p in enumerate(prompts) if p[0] == f]
            hits = [tuple(answers[i]) == tuple(gold[i]) for i in idx]
            out[name][f] = {
                "exact": sum(hits),
                "correct_positions": sum(
                    a == b
                    for i in idx
                    for a, b in zip(answers[i], gold[i], strict=True)
                ),
                "n": len(idx),
            }
            if name == "fresh":
                out.setdefault("fresh_hits", {})[f] = hits
            if name == "start_shift":
                changed = [
                    j
                    for j, i in enumerate(idx)
                    if db.UTF8.encode(examples[i][1]) != gold[i]
                ]
                out[name][f].update(
                    changed=len(changed),
                    both_changed_correct=sum(
                        hits[j] and out["fresh_hits"][f][j] for j in changed
                    ),
                )
    del out["fresh_hits"]
    return out


def main(path, folder, mode):
    if mode not in ("diagnose", "native", "gauntlet", "parity", "extend"):
        raise ValueError(mode)
    torch.set_num_threads(2)
    folder.mkdir(exist_ok=True, parents=True)
    with ZipFile(path) as z:
        index = json.loads(z.read("INDEX.json"))
        if (
            index["source"] != "df5efe94e58f42f071e3af1711cb654f0f635143"
            or index["status"] != "COMPLETE"
        ):
            raise ValueError("Unexpected source or partial archive")
        for key in index["completed"]:
            r = json.loads(z.read("receipts/" + key + ".json"))
            data = z.read("weights/" + key + ".pt")
            if hashlib.sha256(data).hexdigest() != r["weights"]:
                raise ValueError("Weight digest")
            state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
            if state["spec"] != r["spec"]:
                raise ValueError("Spec")
            m = db.build(r["result"]["arm"], "S50", 701).eval()
            m.load_state_dict(state["model"])
            del state, data
            before = compute_module_parameter_digest(m)
            if mode == "extend":
                result = gauntlet(m, key, extend=True)
            else:
                with torch.inference_mode():
                    result = (
                        gauntlet(m, key, mode == "parity")
                        if mode in ("parity", "gauntlet")
                        else native(m, r, mode == "diagnose")
                    )
            if before != compute_module_parameter_digest(m):
                raise ValueError("Weights changed")
            (folder / (key + "-" + mode + ".json")).write_text(
                json.dumps(result, allow_nan=False, indent=2)
            )
            print(key, mode, "done", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
