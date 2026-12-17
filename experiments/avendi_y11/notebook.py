"""Build & verify a source-pinned offline Kaggle notebook, with Palantiri preflight gates intact."""

import ast
import base64
import hashlib
import io
import json
import lzma
import subprocess
import tarfile
from pathlib import Path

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
    raw = subprocess.check_output(
        ["git", "archive", "--format=tar", commit, "--", *paths]
    )
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
        pool = {
            m.name: archive.extractfile(m).read().decode("utf8")
            for m in archive
            if m.isfile() and Path(m.name).suffix in (".py", ".toml", ".json", ".yaml")
        }
    seed_prefixes = (
        "anra_v5/palantiri/",
        "anra_v5/planthir/",
        "gauntlet/",
        "experiments/avendi_y11/",
    )
    seed_files = {
        "anra_v5/__init__.py",
        "tools/elendril_v6_export.py",
        "pyproject.toml",
        "anra_v5/palantiri/tpu.py",
    }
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
                        mod = (base + "/" if base else "") + node.module.replace(
                            ".", "/"
                        )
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
        if path.startswith("experiments/avendi_y11/") and path.endswith(".py"):
            ast.parse(source, filename=path)
    return lzma.compress(
        json.dumps(keep, sort_keys=True, ensure_ascii=False).encode(), preset=9
    )


def build(commit):
    payload = snapshot(commit)
    digest = hashlib.sha256(payload).hexdigest()
    encoded = base64.b85encode(payload).decode()
    base = "/kaggle/temp/y11-" + commit[:10]
    launch = [
        "python",
        "-u",
        "-m",
        "experiments.avendi_y11.campaign",
        "--root",
        base,
        "--output",
        "/kaggle/working",
        "--source",
        commit,
        "--minutes",
        "480",
    ]
    nb = build_pinned_kaggle_notebook(
        source_commit=commit,
        title="AVENDI V8-Y11 | Induction study",
        repo_dir=base + "-src",
        campaign_mode="FULL",
        session_minutes=480,
        owner_authorized=True,
        launch_command=launch,
        output_root="/kaggle/working",
    )
    nb["metadata"]["kaggle"] = {
        "accelerator": "tpuV5e8",
        "isTpuEnabled": True,
        "isInternetEnabled": False,
        "language": "python",
        "sourceType": "notebook",
        "dataSources": [],
    }
    nb["metadata"]["accelerator"] = "TPU"
    nb["metadata"]["planthir_source_commit"] = commit
    nb["cells"] = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# AVENDI V8-Y11 · Induction study\n",
                "Select **TPU v5e-8** and **Run All**. Internet access is unnecessary. ",
                "No inputs for a fresh run. Optional continuation uses AVENDI_V8_Y11_FULL.zip.\n\n",
                "Four matched 49.96M decoders - 3,996,647,424 training tokens - 480-minute session budget including export. ",
                "Only SCREEN_COMPLETE with a successful replay is ready for analysis. Independent confirmation remains separate.\n\n",
                f"Source pinned to `{commit}`.\n",
            ],
        },
    ]
    setup = f"""import base64, hashlib, json, lzma, os, sys
from pathlib import Path
SOURCE_SHA = {commit!r}
REPO_DIR = {base + "-src"!r}
LAUNCH_CMD = {launch!r}
LAUNCH_CMD[0] = sys.executable
os.environ.update(OMP_NUM_THREADS='1', PYTHONHASHSEED='0', PYTHONUNBUFFERED='1')
source_bytes = base64.b85decode((
"""
    setup += "".join(
        "    " + repr(encoded[i : i + 2048]) + "\n"
        for i in range(0, len(encoded), 2048)
    )
    setup += f"""))
if hashlib.sha256(source_bytes).hexdigest() != {digest!r}:
    raise ValueError('The embedded Y11 source is incomplete')
root = Path(REPO_DIR)
root.mkdir(parents=True, exist_ok=True)
for name, content in json.loads(lzma.decompress(source_bytes)).items():
    dest = (root / name).resolve()
    if root.resolve() not in dest.parents:
        raise ValueError(name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(content.encode('utf8'))
os.chdir(root)
os.environ['PYTHONPATH'] = str(root) + os.pathsep + os.environ.get('PYTHONPATH', '')
print('Verified embedded source', SOURCE_SHA)
resume = list(Path('/kaggle/input').rglob('AVENDI_V8_Y11_FULL.zip'))
if len(resume) > 1:
    raise ValueError('Multiple Y11 continuation archives attached')
if resume:
    LAUNCH_CMD.extend(['--resume', str(resume[0])])
"""
    nb["cells"].append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {"jupyter": {"source_hidden": True}, "collapsed": True},
            "outputs": [],
            "source": setup.splitlines(True),
        }
    )
    runtime = """import subprocess
subprocess.run(LAUNCH_CMD, check=True)
status = json.loads(Path('/kaggle/working/FINAL_STATUS.json').read_text())
if status['status']=='SCREEN_COMPLETE':
    subprocess.run([sys.executable,'-m','experiments.avendi_y11.verify','/kaggle/working/AVENDI_V8_Y11_EVIDENCE.zip'],check=True)
    print('Verified Y11 predictions. Download AVENDI_V8_Y11_EVIDENCE.zip for analysis.')
else:
    print('Incomplete. Attach AVENDI_V8_Y11_FULL.zip to this same notebook to continue.')
"""
    nb["cells"].append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": runtime.splitlines(True),
        }
    )
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
    return nb
