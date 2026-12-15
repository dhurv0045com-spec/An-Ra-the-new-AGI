"""Build a source-pinned offline Kaggle notebook, with no remote checkout or data mounts."""
import argparse
import ast
import base64
import hashlib
import io
import json
import lzma
from pathlib import Path
import subprocess
import tarfile

from anra_v5.palantiri import build_pinned_kaggle_notebook


def snapshot(commit):
    paths=["anra_v5","gauntlet","experiments","v5_training","v5_evaluation","v5_data",
           "v5_model","v5_contracts","v5_objectives","tools","pyproject.toml"]
    raw=subprocess.check_output(["git","archive","--format=tar",commit,"--",*paths])
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
        files={m.name:archive.extractfile(m).read().decode("utf8") for m in archive
               if m.isfile() and Path(m.name).suffix in (".py",".toml",".json",".yaml",".txt",".md",".jsonl")}
    for path, source in files.items():
        if path.startswith("experiments/avendi_y10/") and path.endswith(".py"):
            ast.parse(source, filename=path)
    return lzma.compress(json.dumps(files,sort_keys=True,ensure_ascii=False).encode(),preset=6)


def build(commit):
    payload=snapshot(commit)
    digest=hashlib.sha256(payload).hexdigest()
    encoded=base64.b64encode(payload).decode()
    base="/kaggle/temp/y10-"+commit[:10]
    cmd=f"python -m experiments.avendi_y10.campaign --root {base}"
    launch=f"{cmd} --output /kaggle/working --minutes 660 --source {commit}"
    nb=build_pinned_kaggle_notebook(source_commit=commit,title="AVENDI V8-Y10 | Causal state and recovery",
        repo_dir=base+"-src",campaign_mode="FULL",session_minutes=660,owner_authorized=True,
        require_dual_gpu=True,mirror_outputs_to_working=True,emit_file_links=True,
        preflight_commands=tuple(f"{cmd} --preflight --device cuda:{i}" for i in (0,1)),
        launch_command=launch,output_root="/kaggle/working")
    nb["metadata"]["kaggle"]={"accelerator":"nvidiaTeslaT4","isGpuEnabled":True,
        "isInternetEnabled":False,"language":"python","sourceType":"notebook","dataSources":[]}
    nb["metadata"]["accelerator"]="GPU"
    nb["cells"][0]["source"]=[
        "# AVENDI V8-Y10 · Causal state and recovery\n",
        "Select **GPU T4 ×2** and **Run All**. No dataset, checkpoint, Internet or API token is required.\n\n",
        "128 fits · 8 seeds · 118,784 updates. Cold scoring begins only after the full training cohort finishes. ",
        "Read FINAL_STATUS.json before interpreting the results. The session budget is 660 minutes.\n\n",
        f"Source pinned to `{commit}`. The folded cell contains the compressed source from this commit.\n"]
    setup=f"""import base64, hashlib, json, lzma, os, sys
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
LAUNCH_CMD = {launch.split()!r}
for k,v in dict(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONHASHSEED='0',PYTHONUNBUFFERED='1').items():
    os.environ[k]=v
source_bytes = base64.b64decode((
"""
    setup+="".join("    "+repr(encoded[i:i+512])+"\n" for i in range(0,len(encoded),512))
    setup+=f"""))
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
# Optional continuation. A first launch never reads or requires prior experiments.
resume=list(Path('/kaggle/input').rglob('AVENDI_V8_Y10_RUN_FULL.zip'))
if len(resume)>1:
    raise ValueError('Multiple continuation archives attached. Keep only one Y10 FULL archive.')
if resume:
    LAUNCH_CMD.extend(['--resume',str(resume[0])])
"""
    nb["cells"][1]["source"]=setup.splitlines(True)
    nb["cells"][1]["metadata"]={"jupyter":{"source_hidden":True},"collapsed":True}
    runtime="".join(nb["cells"][2]["source"])
    runtime=runtime.replace("subprocess.check_call([sys.executable, '-m', 'anra_v5.palantiri', 'doctor'])",
                            "print('Profiling 16 arm groups on each GPU. Outputs go to /kaggle/working.')")
    runtime+="""\nstatus=json.loads(Path('/kaggle/working/FINAL_STATUS.json').read_text())
print(status['status'],len(status['completed']),'trained',len(status['unscored']),'pending evaluation')
if status['status']!='TRAINING_AND_SCORING_COMPLETE':
    print('Partial session. Retain the FULL archive for continuation.')
"""
    nb["cells"][2]["source"]=runtime.splitlines(True)
    for cell in nb["cells"]:
        if cell["cell_type"]=="code":
            ast.parse("".join(cell["source"]))
    return nb


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("commit")
    args=parser.parse_args()
    nb=build(args.commit)
    path=Path("notebooks/AVENDI_V8_Y10_T4X2.ipynb")
    path.write_bytes((json.dumps(nb,indent=1,ensure_ascii=False)+"\n").encode())
    print(path,path.stat().st_size,hashlib.sha256(path.read_bytes()).hexdigest())
