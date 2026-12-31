"""Reconstruct the exact offline notebook tree in a new directory without executing any cell."""
import argparse
import ast
import base64
import hashlib
import json
import lzma
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))


def prepare(version, destination):
    entry = MANIFEST[version]
    book = ROOT.parents[2] / "notebooks" / entry["notebook"]
    data = book.read_bytes()
    if hashlib.sha256(data).hexdigest() != entry["sha256"] or len(data) != entry["bytes"]:
        raise ValueError(f"Unexpected notebook content for {version}")
    notebook = json.loads(data)
    bundles = []
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        for node in ast.parse("".join(cell["source"])).body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                if node.targets[0].id in ("payload", "encoded"):
                    bundles.append(ast.literal_eval(node.value))
    if len(bundles) != 1:
        raise ValueError("Expected exactly one offline payload")
    files = json.loads(lzma.decompress(base64.b85decode(bundles[0])))
    src = ROOT / version
    runtime = (destination / version / "runtime").resolve()
    if (destination / version).exists():
        raise FileExistsError(f"Choose a fresh output folder for {version}")
    for name, body in files.items():
        path = (runtime / name).resolve()
        if runtime not in path.parents or (path.suffix != ".py" and name != "LICENSE"):
            raise ValueError(name)
        if path.suffix == ".py":
            compile(body, name, "exec")
        source = src / "runtime" / name
        if source.exists() and source.read_text(encoding="utf-8-sig").rstrip() != body.rstrip():
            raise ValueError(f"Notebook and checked-in source disagree for {source}")
    destination.mkdir(exist_ok=True, parents=True)
    shutil.copytree(src, destination / version, ignore=shutil.ignore_patterns("__pycache__"))
    for name, body in files.items():
        path = runtime / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(body.encode("utf-8"))
    if (destination / book.name).exists() and (destination / book.name).read_bytes() != data:
        raise FileExistsError(book.name)
    (destination / book.name).write_bytes(data)
    print(version, len(files), "verified source files in", runtime)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--version", choices=list(MANIFEST))
    args = parser.parse_args()
    for name in ([args.version] if args.version else MANIFEST):
        prepare(name, args.destination.resolve())
