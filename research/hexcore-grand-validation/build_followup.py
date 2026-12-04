"""Build the offline follow-up notebook from a pinned campaign revision."""
import argparse
import ast
import base64
import hashlib
import io
import json
import lzma
from pathlib import Path
import re
import zipfile

from build_notebook import HERE, build_notebook, code


def build(commit):
    nb = build_notebook(commit)
    bootstrap = "".join(nb["cells"][2]["source"])
    original = base64.b64decode(re.search(r"b64decode\('([^']+)'", bootstrap)[1])
    with zipfile.ZipFile(io.BytesIO(original)) as archive:
        files = {n: archive.read(n) for n in archive.namelist()}
    manifest = json.loads(files.pop("SOURCE_MANIFEST.json"))
    # The follow-up uses the native learners and X6 for sealed graft review.
    # Preserve historical libraries, plus every tools module imported by them.
    prefix = "historical_elendril/tools/"
    tools = {n: data for n,data in files.items() if n.startswith(prefix)}
    used = {n for n in files if not n.startswith(prefix)}
    pending = [n for n in used if n.startswith("historical_elendril/") and n.endswith(".py")]
    while pending:
        path = pending.pop()
        for node in ast.walk(ast.parse(files[path])):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""] + [(node.module or "").strip(".")+"."+a.name for a in node.names]
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                names = [node.value]
            for name in names:
                for candidate in (name, "tools."+name):
                    dep = "historical_elendril/" + candidate.replace(".","/") + ".py"
                    if dep in tools and dep not in used:
                        used.add(dep)
                        pending.append(dep)
    used.add(prefix+"__init__.py")
    raw = io.BytesIO()
    with zipfile.ZipFile(raw,"w") as archive:
        for n in sorted(used.intersection(files)):
            archive.writestr(zipfile.ZipInfo(n),files[n])
        manifest["files"] = {k:v for k,v in manifest["files"].items() if k in used}
        archive.writestr(zipfile.ZipInfo("SOURCE_MANIFEST.json"),json.dumps(manifest,sort_keys=True))
    data = raw.getvalue()
    packed = base64.b85encode(lzma.compress(data,preset=9)).decode()
    bootstrap = (bootstrap[:bootstrap.index("payload =")] + "import lzma\npayload = lzma.decompress(base64.b85decode("
                 + repr(packed) + "))\n" + bootstrap[bootstrap.index("assert hashlib"):])
    bootstrap = bootstrap.replace(hashlib.sha256(original).hexdigest(),hashlib.sha256(data).hexdigest())
    nb["cells"][0]["source"] = ["# Hexcore follow-up experiment\n","Run on GPU. Full mode fits paired mechanism models and collects development learning curves and retention measures, freezes eligible candidates, then trains matched fresh seeds and evaluates them on held-out worlds. An optional previous campaign FULL archive or extracted evidence directory enables a separate review of that earlier cohort. Preserve the output directory to resume development jobs."]
    nb["cells"][1] = code("PROFILE = 'full'\nDEVELOPMENT_MINUTES = 480\nCAMPAIGN_EVIDENCE = None  # verified campaign FULL zip or extracted evidence directory\n")
    nb["cells"][2] = code(bootstrap)
    nb["cells"][3] = code("""import torch
if PROFILE == 'full' and not torch.cuda.is_available():
    raise RuntimeError(
        "No GPU detected (Accelerator is None / CPU-only). "
        "In Kaggle, set Settings -> Accelerator -> GPU T4 x2 (or P100) before running PROFILE='full', "
        "or set PROFILE='quick' for a fast CPU smoke test."
    )
if torch.cuda.is_available():
    gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    print(f"Detected {len(gpus)} GPU(s): {gpus}", flush=True)
out = pathlib.Path('/kaggle/working/hexcore_followup')
args = [sys.executable, '-u', str(campaign/'followup.py'), '--out', str(out), '--profile', PROFILE, '--minutes', str(DEVELOPMENT_MINUTES)]
if CAMPAIGN_EVIDENCE: args.extend(['--evidence', str(CAMPAIGN_EVIDENCE)])
subprocess.run(args, cwd=root, check=True)
""")
    nb["cells"][4] = code("""from IPython.display import FileLink, display
for name in ('mechanisms.json','promotion.json','sealed_review.json','prior_campaign_review.json'):
    if (out/name).exists(): display(FileLink(str(out/name)))
""")
    return nb


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--commit", default="HEAD")
    parser.add_argument("--output", type=Path, default=HERE/"HEXCORE_FOLLOWUP.ipynb")
    args = parser.parse_args()
    args.output.write_bytes(json.dumps(build(args.commit),separators=(",",":")).encode())
