"""Read-only supplementary frozen V94 layout audit; unsupported layouts are explicit."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import torch

from experiments.v94 import data_budget as db
from gauntlet.v4.io_contract import compute_module_parameter_digest
from tools.v94_final import encode, logits

LENGTHS = (4, 8, 12, 16, 24, 32)


def panel(seed, index, length):
    base = db.example(seed, index, True)[0]
    extra = [db.example(seed + j + 1, index, True)[0][3:-1] for j in range(3)]
    chunks = [base[3:-1][i : i + 4] for i in range(0, 48, 4)]
    chunks += [part[i : i + 4] for part in extra for i in range(0, 48, 4)]
    chunks = chunks[:length]
    prefix = base[:3]
    prompt = prefix + "".join(chunks) + "?"
    replacement = chunks.copy()
    # Changes a later instruction; first state remains the same.
    replacement[-1] = ("0" if chunks[-1][0] != "0" else "1") + chunks[-1][1:]
    causal = chunks.copy()
    # Search for an instruction that changes the first state under this family.
    for b in db.ALPH:
        candidate = chunks[0][:2] + b + "|"
        trial = prefix + candidate + "".join(chunks[1:]) + "?"
        if db.solve(trial)[0] != db.solve(prompt)[0]:
            causal[0] = candidate
            break
    return {
        "base": prompt,
        "suffix_replaced": prefix + "".join(replacement) + "?",
        "first_changed": prefix + "".join(causal) + "?",
    }


def audit_model(model, n=4, seed=940019):
    report = {
        "panels": {},
        "unsupported": {
            "inert_padding": "Native grammar has no verified inert token",
            "relocation": "Native grammar has no relocation construct",
        },
    }
    with torch.inference_mode():
        for length in LENGTHS:
            rows = []
            for i in range(n):
                variants = panel(seed, i, length)
                entry = {}
                for name, prompt in variants.items():
                    gold = db.solve(prompt)
                    x = torch.tensor([encode(prompt) + list(db.UTF8.encode(gold[:-1]))])
                    pred = logits(model, x)[0, -len(gold) :].argmax(-1).tolist()
                    truth = list(db.UTF8.encode(gold))
                    entry[name] = {
                        "trace_exact_teacher_forced": pred == truth,
                        "first_correct": pred[0] == truth[0],
                        "first_gold": gold[0],
                        "first_prediction": pred[0],
                    }
                entry["first_change_is_causal"] = (
                    entry["base"]["first_gold"] != entry["first_changed"]["first_gold"]
                )
                entry["suffix_preserves_first"] = (
                    entry["base"]["first_gold"]
                    == entry["suffix_replaced"]["first_gold"]
                )
                rows.append(entry)
            report["panels"][str(length)] = rows
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cases", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    with ZipFile(args.archive) as z:
        index = json.loads(z.read("INDEX.json"))
        if (
            index["source"] != "df5efe94e58f42f071e3af1711cb654f0f635143"
            or index["status"] != "COMPLETE"
        ):
            raise ValueError("Unexpected source or incomplete archive")
        for key in index["completed"]:
            receipt = json.loads(z.read("receipts/" + key + ".json"))
            data = z.read("weights/" + key + ".pt")
            if hashlib.sha256(data).hexdigest() != receipt["weights"]:
                raise ValueError("weight digest mismatch")
            state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
            if state["spec"] != receipt["spec"]:
                raise ValueError("spec mismatch")
            model = db.build(receipt["result"]["arm"], "S50", 701).eval()
            model.load_state_dict(state["model"])
            digest = compute_module_parameter_digest(model)
            result = audit_model(model, args.cases)
            if digest != compute_module_parameter_digest(model):
                raise ValueError("weights changed")
            (args.output / (key + "-layout.json")).write_text(
                json.dumps(result, indent=2)
            )


if __name__ == "__main__":
    main()
