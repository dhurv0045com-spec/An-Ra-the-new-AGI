"""Build a self-contained Kaggle notebook from immutable Git objects (works offline)."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
import zipfile
from register import ELF, HEX

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SUB=HERE.relative_to(ROOT).as_posix()
PLATFORM=("anra_v5/elendril/codec.py","anra_v5/planthir/archives.py","anra_v5/planthir/custody.py",
          "anra_v5/planthir/design.py","anra_v5/planthir/execution.py","v5_training/checkpoint_lock.py","tools/elendril_v6_export.py")
HISTORICAL_ELENDRIL="07a3a189b6fb2a7f119aefe9e5d0c65cb37ce9fd"
HISTORICAL_ROOTS=("experiments/", "anra_v5/", "v5_contracts/", "v5_data/",
                  "v5_evaluation/", "v5_model/", "v5_objectives/", "v5_training/",
                  "v5_tokenizer/", "tokenizer/","tools/")
HISTORICAL_FILES=("v5_checkpointing.py",)

def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT)

def zipped(files):
    output=io.BytesIO()
    with zipfile.ZipFile(output,"w") as archive:
        for name,data in sorted(files.items()):
            info=zipfile.ZipInfo(name,(2026,1,1,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            archive.writestr(info,data)
    return output.getvalue()

def code(source):
    return {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":source.splitlines(keepends=True)}

def add_historical_source_closure(add, commit=HISTORICAL_ELENDRIL):
    """Add the pinned Elendril Python closure needed by the offline historical worker.

    ``add(revision, source_path, destination_path)`` is the same callback used by
    ``build_notebook``. Returning the source paths makes the selected closure
    inspectable by callers and tests without needing network access at runtime.
    """
    paths=git("ls-tree","-r","--name-only",commit).decode().splitlines()
    selected=[]
    for src in paths:
        if not (src.startswith(HISTORICAL_ROOTS) or src in HISTORICAL_FILES):
            continue
        if Path(src).suffix not in (".py", ".json", ".toml"):
            continue
        add(commit,src,src)
        selected.append(src)
    if not selected:
        raise ValueError(f"pinned historical source closure is empty at {commit}")
    return tuple(selected)

def build_notebook(commit):
    commit=git("rev-parse",commit+"^{commit}").decode().strip()
    subprocess.run(["git","merge-base","--is-ancestor",HEX,commit],cwd=ROOT,check=True)
    files={}
    manifest={}
    def add(rev,src,dest):
        data=git("show",rev+":"+src)
        files[dest]=data
        manifest[dest]={"revision":rev,"path":src,"sha256":hashlib.sha256(data).hexdigest(),
                        "git_blob":hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()}
    for src in git("ls-tree","-r","--name-only",commit,"--",SUB).decode().splitlines():
        if Path(src).suffix in (".py",".json",".md") and not src.endswith("build_notebook.py"):
            add(commit,src,src)
    for src in ("anra/core/hexcore_state.py","training/hexcore_muon.py","training/hexcore_curator.py"):
        add(HEX,src,src)
    for src in git("ls-tree","-r","--name-only",HEX,"--","research/xfactor_discovery_007","research/c4_priorities_and_retention").decode().splitlines():
        if src.endswith((".py",".mjs",".json")) and "/checkpoints/" not in src:
            add(HEX,src,src)
    for src in PLATFORM:
        add(ELF,src,src)
    # Keep Elendril's real package initializers separate from the lightweight custody namespace.
    paths = {}
    add_historical_source_closure(lambda revision,src,dest: paths.update({src:dest}))
    raw=git("archive","--format=tar",ELF,*paths)
    with tarfile.open(fileobj=io.BytesIO(raw),mode="r:") as archive:
        for member in archive:
            if member.name in paths and member.isfile():
                data=archive.extractfile(member).read()
                dest="historical_elendril/"+member.name
                files[dest]=data
                manifest[dest]={"revision":ELF,"path":member.name,"sha256":hashlib.sha256(data).hexdigest(),
                                "git_blob":hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()}
    if len([k for k in manifest if k.startswith("historical_elendril/")])!=len(paths):
        raise ValueError("incomplete historical closure")
    # Isolate pinned leaf modules from unrelated namespace initializers in both legacy branches.
    for p in ("anra","anra/core","training","anra_v5","anra_v5/elendril","anra_v5/planthir","v5_training"):
        files[p+"/__init__.py"]=b""
    files["SOURCE_MANIFEST.json"]=json.dumps({"implementation":commit,"hexcore":HEX,"elendril":ELF,"files":manifest},sort_keys=True).encode()
    payload=zipped(files)
    encoded=base64.b64encode(payload).decode()
    sha=hashlib.sha256(payload).hexdigest()
    bootstrap=f"""import base64, hashlib, io, json, os, pathlib, subprocess, sys, zipfile
root = pathlib.Path('/kaggle/working/hexcore_source')
payload = base64.b64decode('{encoded}')
assert hashlib.sha256(payload).hexdigest() == '{sha}'
root.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(io.BytesIO(payload)) as archive:
    for member in archive.infolist():
        dest = (root / member.filename).resolve()
        if root.resolve() not in dest.parents:
            raise ValueError('Invalid packaged path')
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(archive.read(member))
manifest = json.loads((root/'SOURCE_MANIFEST.json').read_text())
assert manifest['implementation'] == '{commit}'
for name,meta in manifest['files'].items():
    data = (root/name).read_bytes()
    assert hashlib.sha256(data).hexdigest() == meta['sha256'], name
    assert hashlib.sha1(('blob '+str(len(data))).encode()+bytes([0])+data).hexdigest() == meta['git_blob'], name
campaign = root/'{SUB}'
os.environ['PYTHONPATH'] = os.pathsep.join([str(campaign),str(root)])
print('Verified',len(manifest['files']),'source objects at',manifest['implementation'])
"""
    cells=[{"cell_type":"markdown","metadata":{},"source":["# Hexcore full adaptive validation campaign\n","Owner-launched dual-T4 session. Review the available account quota before Run All. The job ledger and receipts distinguish scientific evidence, engineering checks and deferred coverage."]},
           code("SESSION_MINUTES = 720  # set to the actual owner-available minutes, maximum 720\nPILOT_ARCHIVE = None  # optional results.zip; automatically discovered under /kaggle/input\nRESUME_ARCHIVE = None  # prior full-campaign FULL.zip with adjacent SHA-256 sidecar\n"),
           code(bootstrap),code("""args = [sys.executable,str(campaign/'full_campaign.py'),'--out','/kaggle/working/hexcore_full_results','--minutes',str(SESSION_MINUTES)]
if PILOT_ARCHIVE is None and not RESUME_ARCHIVE:
    candidates=sorted(pathlib.Path('/kaggle/input').rglob('results.zip'))
    for candidate in candidates:
        if zipfile.is_zipfile(candidate):
            with zipfile.ZipFile(candidate) as result_zip:
                if 'hexcore_results/delivery/HEXCORE_FULL.zip' in result_zip.namelist():
                    PILOT_ARCHIVE = str(candidate)
                    break
    if PILOT_ARCHIVE is None:
        PILOT_ARCHIVE = next((str(p) for p in pathlib.Path('/kaggle/input').rglob('HEXCORE_FULL.zip') if p.stat().st_size==73477215 and hashlib.sha256(p.read_bytes()).hexdigest()=='0db2807617852f1346e27a6fcb1ffc8ca9f837f2167dc348f863c7bebc8028f9'),None)
    print('Importing pilot from', PILOT_ARCHIVE or 'fresh model initializations')
if PILOT_ARCHIVE: args += ['--pilot',str(PILOT_ARCHIVE)]
if RESUME_ARCHIVE: args += ['--resume',str(RESUME_ARCHIVE)]
subprocess.run(args,cwd=root,check=True)
"""),code("""from IPython.display import FileLink, display
for path in sorted(pathlib.Path('/kaggle/working/hexcore_full_results/delivery').glob('*')):
    if path.is_file(): display(FileLink(str(path)))
""")]
    return {"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python"}},"nbformat":4,"nbformat_minor":4}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--commit",default="HEAD")
    p.add_argument("--output",type=Path,default=HERE/"HEXCORE_FULL_CAMPAIGN.ipynb")
    a=p.parse_args()
    a.output.write_text(json.dumps(build_notebook(a.commit),indent=1)+"\n",encoding="utf-8")
