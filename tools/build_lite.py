import ast
import base64
import hashlib
import json
import lzma
from pathlib import Path

import nbformat

book = nbformat.read("notebooks/BALAH_JANUS_NOVA_T4X2.ipynb", 4)
c = book.cells
end = next(i for i, cell in enumerate(c) if cell.source.startswith("blob="))
chunks = [
    ast.literal_eval(ast.parse(cell.source).body[0].value.args[0]) for cell in c[4:end]
]
data = json.loads(lzma.decompress(base64.b64decode("".join(chunks))))
DROP = {
    "experiments/meridian/symbolic.py",
    "gauntlet/fixtures/defects.py",
    "tools/audit_nova_growth.py",
    "anra_v5/elendril/v8/replay.py",
    "gauntlet/v95/adapters.py",
    "experiments/janus_unified/train.py",
    "experiments/meridian/launch.py",
    "gauntlet/v3/statistics.py",
    "anra_v5/elendril/v71_training.py",
    "anra_v5/elendril/graph_v3.py",
    "anra_v5/elendril/relational.py",
    "anra_v5/elendril/v717_measurement.py",
    "anra_v5/elendril/v8/memory.py",
    "anra_v5/elendril/lab.py",
    "gauntlet/v3/atlas.py",
    "gauntlet/v3/causal.py",
    "gauntlet/v3/adapters.py",
    "anra_v5/elendril/checkpoint_tools.py",
    "tools/pack_nova.py",
    "gauntlet/x8_audit.py",
    "tools/nova_shapes.py",
    "anra_v5/elendril/v715_memory.py",
    "anra_v5/elendril/scoring.py",
    "gauntlet/v95/pipeline.py",
    "anra_v5/elendril/join.py",
    "anra_v5/elendril/v7_protocol.py",
    "anra_v5/elendril/v7_measurement.py",
    "experiments/meridian/review.py",
    "gauntlet/v95/audits.py",
    "anra_v5/elendril/v715_protocol.py",
    "gauntlet/v3/failures.py",
    "anra_v5/elendril/v71_evaluation.py",
    "v5_training/persistent_store.py",
    "anra_v5/elendril/v715_diagnostics.py",
    "anra_v5/elendril/v8/transfer.py",
    "anra_v5/elendril/cognitive_demo.py",
    "anra_v5/elendril/v71_followup.py",
    "tools/revise_nova.py",
    "gauntlet/v3/campaign.py",
    "anra_v5/elendril/action_learning.py",
    "experiments/meridian/late.py",
    "anra_v5/elendril/v8x/protocol.py",
    "anra_v5/elendril/longitudinal.py",
    "gauntlet/v95/schema.py",
    "experiments/echo/campaign.py",
    "anra_v5/elendril/v8/analysis.py",
    "anra_v5/elendril/v71_data.py",
    "anra_v5/elendril/v71_protocol.py",
    "gauntlet/v3/knowledge.py",
    "gauntlet/v95/scoring.py",
    "tools/system_nova.py",
    "anra_v5/elendril/v71_policy.py",
    "gauntlet/v3/profiles.py",
    "gauntlet/v3/custody.py",
    "gauntlet/v3/benchmarks.py",
    "anra_v5/elendril/v8x/analysis.py",
    "experiments/meridian/intake.py",
    "anra_v5/elendril/v7_diagnostics.py",
    "gauntlet/v95/worlds.py",
}


def lean(k, v):
    if k.endswith(".py"):
        if k in DROP:
            return
        a = ast.parse(v)
        for n in ast.walk(a):
            if (
                isinstance(
                    n, (ast.Module, ast.ClassDef, ast.AsyncFunctionDef, ast.FunctionDef)
                )
                and ast.get_docstring(n) is not None
            ):
                n.body = n.body[1:] or [ast.Pass()]
        return ast.unparse(a) + "\n"
    if k.endswith(".pt"):
        return
    if k.startswith("reference/"):
        rows = json.loads(v)
        for r in rows:
            for key in set(r) - {
                "seed",
                "ids",
                "q",
                "truth",
                "x",
                "passive",
                "traces",
                "states",
                "pred",
            }:
                del r[key]
            for t in r["traces"].values():
                for key in set(t) - {"purchases", "validation"}:
                    del t[key]
            for name, s in r["states"].items():
                p = s["programs"][0]
                r["states"][name] = {
                    "programs": [{"wires": p["wires"], "values": p["values"]}]
                }
        return json.dumps(rows, separators=(",", ":"))
    if k.startswith("Experiment Result/") and not k.endswith("NOVA_SYSTEM.json"):
        return
    if k.endswith(".md") and "AGENT" not in k and not k.endswith("EXPERIMENT_DESIGN.md"):
        return
    return v


small = {k: r for k, v in data.items() if (r := lean(k, v)) is not None}


def pack(d):
    return lzma.compress(
        json.dumps(d, ensure_ascii=False, separators=(",", ":")).encode(), preset=6
    )


packed = pack(small)
text = base64.b85encode(packed).decode("ascii")
version = hashlib.sha256(packed).hexdigest()
c[3].source = "VERSION = " + repr(version) + "\n" + c[3].source.split("\n", 1)[1]
c[0].source = (
    c[0]
    .source.replace("leave Internet off", "Internet can be on or off")
    .replace("Janus Nova  /", "Janus Nova Lite  /")
)
c[2].source = c[2].source.replace(
    "pilot receipts and compact weights",
    "and the earlier measurements required for replay",
)
tail = c[end:]
tail[0].source = tail[0].source.replace(
    'b64decode("".join(chunks),validate=True)', 'b85decode("".join(chunks))'
)
tail[1].source = tail[1].source.replace("run the trained 57K demo, ", "")
tail[2].source = "\n".join(
    s for s in tail[2].source.splitlines() if "experiments.nova" not in s
)
tail[
    -2
].source += "\n\nThe final demo uses the compact model trained in this run. The full edition and Lite have separate recovery archives."
tail[
    -1
].source += '\ndemo=STATE/"seed-6401"/"compact"/"weights.pt"\nif demo.exists():\n    run("-m","experiments.nova","--checkpoint",demo)'
cells = []
for i in range(0, len(text), 85000):
    t = text[i : i + 85000]
    s = (
        "chunks.append(\n"
        + "\n".join(repr(t[j : j + 1536]) for j in range(0, len(t), 1536))
        + "\n)"
    )
    cells.append(nbformat.v4.new_code_cell(s, metadata=c[4].metadata))
book.cells = c[:4] + cells + tail
for i, cell in enumerate(book.cells):
    cell.id = f"lite-{i:03}"
nbformat.validate(book)
p = Path("notebooks/BALAH_JANUS_NOVA_LITE.ipynb")
nbformat.write(book, p)
print(len(small), p.stat().st_size, version, flush=True)
assert p.stat().st_size < 1000000
