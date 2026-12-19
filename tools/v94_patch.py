"""Post-hoc V9.4 diagnosis. Run from repository root with python -m tools.v94_patch CORE_FULL.zip."""

import io
import json
import sys
from hashlib import sha256
from zipfile import ZipFile

import torch

from experiments.v94 import operators as op


@torch.inference_mode()
def audit(archive, scale, seed):
    key = f"op-{scale}-dense-{seed}"
    row = json.loads(archive.read(f"receipts/{key}.json"))
    data = archive.read(f"weights/{key}.pt")
    if sha256(data).hexdigest() != row["weights"]:
        raise ValueError(key)
    state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    if state["spec"] != row["spec"]:
        raise ValueError("Source mismatch")
    model = op.build("dense", scale, seed).eval()
    model.load_state_dict(state["model"])
    maps = model.prepare()
    history = next(h["probe"] for h in row["history"] if h["update"] == 768)
    original = row["result"]["pred"]
    xs = list(range(16))
    words = op.PANELS["cross"]

    def predict(w, m):
        return model.trace(xs, w, m)[-1].argmax(-1).tolist()

    if any(predict(w, maps) != values for w, values in original.items()):
        raise ValueError("CPU replication mismatch")
    # Select a candidate using only the single-symbol responses.
    alias = [s for s in "GU" if original["T"] == original[s]]
    if len(alias) != 1:
        raise ValueError("No unique alias")

    def matches(a, b):
        return sum(x == y for x, y in zip(a, b, strict=True))

    out = {
        "T_matches": alias[0],
        "substitution_matches": sum(
            matches(original[w], op.labels(w.replace("T", alias[0]), seed))
            for w in words
        ),
    }

    # Restore recorded A predictions, never labels. Place each in displayed coordinates.
    def restore(m, symbol, shift=0):
        idx = "GTU".index(symbol)
        targets = torch.tensor(history["pred"][symbol]).roll(shift)
        m[idx, model.state_permutation] = torch.eye(16)[targets]

    for name in ["original", "restore_T", "restore_G", "rotate_T", "harden_T"]:
        m = maps.clone()
        if name == "harden_T":
            m[1] = torch.eye(16)[maps[1].argmax(-1)]
        elif name != "original":
            restore(m, name[-1], int(name == "rotate_T"))
        out[name] = {
            panel: sum(
                matches(predict(w, m), op.labels(w, seed)) for w in op.PANELS[panel]
            )
            for panel in ["cross", "long", "b_fit"]
        }
    # Split the final T logits into the contextual path and its per-symbol bias.
    # Unlike restoration, neither ablation accesses the phase A predictions.
    h = model.contextual(["apply " + symbol for symbol in model.symbols])
    shared = model.to_map(h).reshape(3, 16, 16)[1]
    bias = model.maps[1]
    for name, logits in (
        ("bias_only", bias),
        ("shared_only", shared),
        ("hard_bias", bias),
        ("rotate_hard_bias", bias),
    ):
        m = maps.clone()
        m[1] = logits.softmax(-1)
        if name in ("hard_bias", "rotate_hard_bias"):
            m[1] = torch.eye(16)[logits.argmax(-1)]
            if name == "rotate_hard_bias":
                m[1] = m[1].roll(1, 0)
        out[name] = {
            panel: sum(
                matches(predict(w, m), op.labels(w, seed)) for w in op.PANELS[panel]
            )
            for panel in ("t", "cross", "long", "b_fit")
        }
    # Does a uniform policy work without choosing the failed symbol in hindsight?
    local = torch.eye(16)[torch.stack(list(model.maps)).argmax(-1)]
    out["hard_all"] = {
        panel: sum(
            matches(predict(w, local), op.labels(w, seed)) for w in op.PANELS[panel]
        )
        for panel in ("g", "t", "u", "cross", "long", "b_fit", "a_fit")
    }
    return key, out


if __name__ == "__main__":
    torch.set_num_threads(1)
    with ZipFile(sys.argv[1]) as archive:
        print(
            json.dumps(
                dict(
                    audit(archive, s, i)
                    for s in ("S20", "S50")
                    if f"weights/op-{s}-dense-701.pt" in archive.NameToInfo
                    for i in (701, 727, 751)
                ),
                indent=2,
            )
        )
