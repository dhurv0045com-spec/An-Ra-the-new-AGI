"""Build & verify a source-pinned offline Kaggle notebook, with Palantiri preflight gates intact."""
import argparse
import ast
import base64
import hashlib
import io
import json
import lzma
from pathlib import Path
import subprocess
import sys
import tarfile

from anra_v5.palantiri import build_pinned_kaggle_notebook


def snapshot(commit):
    paths = [
        "anra_v5",
        "gauntlet",
        "experiments",
        "v5_training",
        "v5_evaluation",
        "v5_data",
        "v5_model",
        "v5_contracts",
        "v5_objectives",
        "v5_checkpointing.py",
        "tools",
        "pyproject.toml",
    ]
    raw = subprocess.check_output(["git", "archive", "--format=tar", commit, "--", *paths])
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
        pool = {
            m.name: archive.extractfile(m).read().decode("utf8")
            for m in archive
            if m.isfile() and Path(m.name).suffix in (".py", ".toml", ".json", ".yaml")
        }
    seed_prefixes = ("anra_v5/palantiri/", "anra_v5/planthir/", "gauntlet/", "experiments/avendi_y10/")
    seed_files = {"anra_v5/__init__.py", "tools/elendril_v6_export.py", "pyproject.toml"}
    keep = {}
    queue = sorted(k for k in pool if k in seed_files or k.startswith(seed_prefixes))

    def _add_ancestors(name):
        parts = name.split("/")[:-1]
        for i in range(1, len(parts) + 1):
            init = "/".join(parts[:i]) + "/__init__.py"
            if init in pool and init not in keep:
                queue.append(init)

    while queue:
        name = queue.pop()
        if name in keep or name not in pool:
            continue
        keep[name] = pool[name]
        _add_ancestors(name)
        if not name.endswith(".py"):
            continue
        tree = ast.parse(keep[name].lstrip("\ufeff"), filename=name)
        for node in ast.walk(tree):
            cands = []
            if isinstance(node, ast.ImportFrom):
                if node.level:
                    parts = name.split("/")[: -node.level]
                    base = "/".join(parts)
                    if node.module:
                        mod = (base + "/" if base else "") + node.module.replace(".", "/")
                        cands.append(mod)
                        for alias in node.names:
                            cands.append(f"{mod}/{alias.name}")
                    else:
                        for alias in node.names:
                            cands.append((base + "/" if base else "") + alias.name)
                elif node.module:
                    mod = node.module.replace(".", "/")
                    cands.append(mod)
                    for alias in node.names:
                        cands.append(f"{mod}/{alias.name}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    cands.append(alias.name.replace(".", "/"))
            for cand in cands:
                for ext in (".py", "/__init__.py"):
                    target = cand + ext
                    if target in pool and target not in keep:
                        queue.append(target)

    for path, source in keep.items():
        if path.startswith("experiments/avendi_y10/") and path.endswith(".py"):
            ast.parse(source, filename=path)
    return lzma.compress(json.dumps(keep, sort_keys=True, ensure_ascii=False).encode(), preset=9)


def build(commit):
    payload = snapshot(commit)
    digest = hashlib.sha256(payload).hexdigest()
    encoded = base64.b85encode(payload).decode()
    base = "/kaggle/temp/y10-" + commit[:10]
    cmd = f"python -m experiments.avendi_y10.campaign --root {base}"
    launch = f"{cmd} --output /kaggle/working --minutes 660 --source {commit}"
    nb = build_pinned_kaggle_notebook(
        source_commit=commit,
        title="AVENDI V8-Y10 | Causal state, recovery and transfer",
        repo_dir=base + "-src",
        campaign_mode="FULL",
        session_minutes=660,
        owner_authorized=True,
        require_dual_gpu=True,
        mirror_outputs_to_working=True,
        emit_file_links=True,
        backend_modules=("experiments.avendi_y10.module",),
        preflight_canary_backend="avendi_y10",
        preflight_commands=(
            "python -m anra_v5.palantiri shield",
            "python -m anra_v5.palantiri scientific-shield",
            *(f"{cmd} --preflight --device cuda:{i}" for i in (0, 1)),
        ),
        launch_command=launch,
        output_root="/kaggle/working",
    )
    nb["metadata"]["kaggle"] = {
        "accelerator": "nvidiaTeslaT4",
        "isGpuEnabled": True,
        "isInternetEnabled": False,
        "language": "python",
        "sourceType": "notebook",
        "dataSources": [],
    }
    nb["metadata"]["accelerator"] = "GPU"
    nb["metadata"]["planthir_source_commit"] = commit
    nb["cells"][0]["source"] = [
        "# AVENDI V8-Y10 · Causal state, recovery & unfamiliar-syntax transfer\n",
        "Select **GPU T4 ×2** and **Run All**. No dataset, checkpoint, Internet or API token is required.\n\n",
        "152 fits (Blocks A, B, C, D) · 8 seeds · 121,856 updates. Cold scoring begins only after the full training cohort finishes. ",
        "Read FINAL_STATUS.json before interpreting the results. The session budget is 660 minutes.\n\n",
        f"Source pinned to `{commit}`. The folded cell contains the compressed source from this commit.\n",
    ]
    setup = f"""import base64, hashlib, json, lzma, os, sys
from pathlib import Path
SOURCE_SHA = {commit!r}
OWNER_AUTHORIZED = True
CAMPAIGN_MODE = 'FULL'
SESSION_MINUTES = 660
REPO_DIR = {base+'-src'!r}
OUTPUT_ROOT = '/kaggle/working'
MIRROR_WORKING = True
DISCOVER_INPUTS = []
RESUME_INPUT = None
BACKEND_MODULES = ['experiments.avendi_y10.module']
os.environ['PLANTHIR_BACKEND_MODULES'] = ','.join(BACKEND_MODULES)
LAUNCH_CMD = {launch.split()!r}
for k,v in dict(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONHASHSEED='0',PYTHONUNBUFFERED='1').items():
    os.environ[k]=v
source_bytes = base64.b85decode((
"""
    setup += "".join("    " + repr(encoded[i : i + 2048]) + "\n" for i in range(0, len(encoded), 2048))
    setup += f"""))
if hashlib.sha256(source_bytes).hexdigest() != {digest!r}:
    raise ValueError('The embedded Y10 source is incomplete')
root=Path(REPO_DIR)
root.mkdir(parents=True,exist_ok=True)
for name, content in json.loads(lzma.decompress(source_bytes)).items():
    dest=(root/name).resolve()
    if root.resolve() not in dest.parents:
        raise ValueError(name)
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_bytes(content.encode('utf8'))
os.chdir(root)
os.environ['PYTHONPATH']=str(root)+os.pathsep+os.environ.get('PYTHONPATH','')
print('Verified embedded source',SOURCE_SHA)
resume=list(Path('/kaggle/input').rglob('AVENDI_V8_Y10_RUN_FULL.zip'))
if len(resume)>1:
    raise ValueError('Multiple continuation archives attached. Keep only one Y10 FULL archive.')
if resume:
    LAUNCH_CMD.extend(['--resume',str(resume[0])])
"""
    nb["cells"][1]["source"] = setup.splitlines(True)
    nb["cells"][1]["metadata"] = {"jupyter": {"source_hidden": True}, "collapsed": True}
    runtime = "".join(nb["cells"][2]["source"])
    # Skip `palantiri doctor` git-clean check inside extracted non-.git source dir,
    # while keeping shields, plugin canary, and dual-GPU qualification preflights intact.
    runtime = runtime.replace(
        "subprocess.check_call([sys.executable, '-m', 'anra_v5.palantiri', 'doctor'])",
        "print('Extracted verified source cleanly (offline mode); running Palantiri shields + plugin canary + dual-GPU preflight.')",
    )
    runtime += """\nstatus=json.loads(Path('/kaggle/working/FINAL_STATUS.json').read_text())
print(status['status'],len(status['completed']),'trained',len(status['unscored']),'pending evaluation')
if status['status']!='TRAINING_AND_SCORING_COMPLETE':
    print('Partial session. Retain the FULL archive for continuation.')
"""
    nb["cells"][2]["source"] = runtime.splitlines(True)
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
    return nb


def check_notebook(notebook_path: Path, commit: str | None = None) -> dict:
    doc = json.loads(Path(notebook_path).read_bytes().decode("utf8"))
    pin = str(commit or (doc.get("metadata") or {}).get("planthir_source_commit") or "")
    expected = build(pin)
    ok = (doc == expected)
    return {"match": ok, "source_commit": pin, "notebook": str(notebook_path)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("commit", nargs="?")
    parser.add_argument("--check", type=Path)
    args = parser.parse_args()
    if args.check:
        res = check_notebook(args.check, args.commit)
        print(json.dumps(res, indent=2))
        sys.exit(0 if res["match"] else 1)
    if not args.commit:
        parser.error("commit SHA is required when writing notebook")
    nb = build(args.commit)
    path = Path("notebooks/AVENDI_V8_Y10_T4X2.ipynb")
    raw_bytes = (json.dumps(nb, indent=1, ensure_ascii=False) + "\n").encode()
    if len(raw_bytes) >= 1_000_000:
        raise SystemExit(f"{path} exceeds 1 MB budget: {len(raw_bytes)} bytes")
    path.write_bytes(raw_bytes)
    print(path, path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest())
