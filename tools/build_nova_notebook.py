"""Build the one-file offline Janus Nova scaling notebook from the working tree."""

import base64
import hashlib
import io
import json
import lzma
import subprocess
import textwrap

import nbformat as nb
import torch

from tools.nova_offline import ROOT, files
from tools.train_nova import digest, load


def build(runs):
    payload = files()
    payload.pop("tools/build_nova_notebook.py", None)
    for name, rel in (
        ("demo", "small-561/step-600.pt"),
        ("moments", "expanded/moments-561/step-300.pt"),
    ):
        model = load(runs / rel)
        buf = io.BytesIO()
        torch.save(
            {
                "model": model.state_dict(),
                "config": (
                    model.width,
                    len(model.blocks),
                    model.interaction is not None,
                    len(model.twins),
                ),
                "digest": digest(model),
            },
            buf,
        )
        payload[f"reference/{name}.pt"] = buf.getvalue()
    for path in runs.glob("system-*.json"):
        payload["reference/" + path.name] = path.read_bytes()
    if len(list(runs.glob("system-*.json"))) != 11:
        raise ValueError("incomplete pilot receipts")
    # Store the textual source literally before compression. Encode only the binary weights.
    data = {
        k: base64.b64encode(v).decode() if k.endswith(".pt") else v.decode("utf-8-sig")
        for k, v in payload.items()
    }
    packed = lzma.compress(
        json.dumps(data, sort_keys=True, ensure_ascii=False).encode(), preset=6
    )
    version = hashlib.sha256(packed).hexdigest()
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True, cwd=ROOT
    ).strip()
    book = nb.v4.new_notebook(
        metadata={
            "kernelspec": {
                "name": "python3",
                "display_name": "Python 3",
                "language": "python",
            },
            "language_info": {"name": "python", "version": "3.11"},
            "accelerator": "GPU",
            "kaggle": {
                "accelerator": "nvidiaTeslaT4",
                "isGpuEnabled": True,
                "isInternetEnabled": False,
                "language": "python",
                "sourceType": "notebook",
            },
        }
    )

    def md(value):
        book.cells.append(nb.v4.new_markdown_cell(textwrap.dedent(value).strip()))

    def code(value, hide=False):
        source = textwrap.dedent(value).strip()
        compile(source, "<Nova>", "exec")
        cell = nb.v4.new_code_cell(source)
        if hide:
            cell.metadata.update(
                {"jupyter": {"source_hidden": True}, "tags": ["embedded-source"]}
            )
        book.cells.append(cell)

    md("""
    # Janus Nova  /  The missing switch
    **BALAH · DIA-64 to DIA-68 · 14 fits · 2 seeds · 315 minutes of scheduled work**

    Choose **GPU T4 ×2**, leave Internet off and select **Save Version → Save & Run All**. No input is needed for a fresh run. One GPU also works, with fewer updates per fit. Use a private notebook if you want to keep the source and results private.

    The question is whether larger neural models recover rules that smaller models miss. The most important comparisons separate extra depth, additional evidence features and the cost of asking better questions.

    | Arm | Training path |
    |---|---|
    | parent20 | 19.72M shared parent through the halfway point |
    | continue20 | Continue the parent without changing its architecture |
    | twin50 | Grow the parent with 15 initially cancelling residual pairs |
    | moments20 | Add third-order interaction features only |
    | grown50 | 49.35M expanded from the parent, with interaction features |
    | scratch50 | 49.92M independent initialization |
    | compact | 57,169 parameters on the identical example schedule |

    The clock begins after preflight and speed calibration. A normal fresh run schedules 5 h 15 min plus startup and export. Extra time after the fixed comparisons goes to new noise and width tests. If the session is cut short, the last saved recovery archive is the restart point. The notebook cannot override platform interruptions or quotas.
    """)
    code("""
    # Leave this False for the full study. True runs a tiny CPU wiring rehearsal.
    SMOKE = False
    from pathlib import Path
    import base64, hashlib, json, lzma, os, shutil, subprocess, sys, tempfile, zipfile
    if sys.version_info < (3,11):
        raise RuntimeError("Python 3.11 or newer required.")
    KAGGLE = os.name == "posix" and Path("/kaggle/working").is_dir()
    OUT = Path("/kaggle/working") if KAGGLE else Path.cwd()/"NovaOutput"
    INPUT = Path("/kaggle/input") if KAGGLE else Path.cwd()/"NovaInput"
    OUT.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryFile(dir=OUT):
        pass
    ENV = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PYTHONUTF8="1", PYTHONHASHSEED="0", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
               CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONUNBUFFERED="1")
    if SMOKE:
        ENV["CUDA_VISIBLE_DEVICES"]="-1"
    else:
        subprocess.run([sys.executable,"-c","import torch; print(torch.__version__, [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]); assert torch.cuda.is_available(), 'Enable a GPU accelerator'"],env=ENV,check=True)
    print("CPU rehearsal" if SMOKE else "Full 315-minute schedule", "· output", OUT)
    """)
    md("""
    ### 1 / Embedded software and compact references
    The folded cells carry the Nova model, evaluation tools, pilot receipts and compact weights. The notebook checks their combined digest before writing any code. Leave them unchanged.
    """)
    code(f"VERSION = {version!r}\nBASE_COMMIT = {commit!r}\nchunks = []")
    encoded = base64.b64encode(packed).decode()
    for i in range(0, len(encoded), 90000):
        code(
            "chunks.append(\n"
            + "\n".join(repr(s) for s in textwrap.wrap(encoded[i : i + 90000], 120))
            + "\n)",
            True,
        )
    code("""
    blob=base64.b64decode("".join(chunks),validate=True)
    if hashlib.sha256(blob).hexdigest()!=VERSION:
        raise RuntimeError("Missing or changed notebook cell. Restart and run all cells in order.")
    home=Path(tempfile.gettempdir())/("nova-"+VERSION[:16]+("-smoke" if SMOKE else "-full"))
    SRC=home/"src"
    STATE=home/"state"
    SRC.mkdir(parents=True,exist_ok=True)
    items=json.loads(lzma.decompress(blob))
    for name,data in items.items():
        path=SRC/name
        if not path.resolve().is_relative_to(SRC.resolve()):
            raise ValueError(name)
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(base64.b64decode(data) if name.endswith(".pt") else data.encode("utf8"))
    print("Verified",len(items),"files · source",VERSION[:16],"· BALAH base",BASE_COMMIT[:10])
    def run(*args):
        p=subprocess.Popen([sys.executable,"-u",*map(str,args)],cwd=SRC,env=ENV,
                           stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding="utf8",errors="replace")
        try:
            for line in p.stdout:
                print(line.rstrip(),flush=True)
            if p.wait():
                raise RuntimeError("Worker failed. See the first traceback above. Completed files are retained.")
        finally:
            if p.poll() is None:
                p.terminate()
                p.wait()
    """)
    md("""
    ### 2 / Verify the previous generation
    Re-score all 176 earlier tasks independently, run the trained 57K demo, then check program generation, causal isolation, memory, restarts and the new depth blocks. These results are separate from the large-model scores.
    """)
    code("""
    run("-m","tools.verify_nova","reference","Experiment Result/BALAH/NOVA_SYSTEM.json")
    run("-m","experiments.nova","--checkpoint","reference/demo.pt")
    run("-m","pytest","-q","tests/test_nova.py","--tb=short")
    """)
    md("""
    ### 3 / Automatic recovery
    For a continuation attach your own **NOVA_RESUME.zip** or its expanded contents. A summary alone cannot resume training. An existing session takes priority. Keep only one recovery dataset attached and use the same accelerator type and software for an exact mid-fit resume. No uploaded program is imported.
    """)
    code("""
    sources=[]
    if not STATE.exists() and INPUT.is_dir():
        sources=list(INPUT.rglob("NOVA_RESUME.zip"))
        for inv in INPUT.rglob("INVENTORY.json"):
            if (inv.parent/"plan.json").is_file() and any(inv.parent.glob("seed-*/*/*.pt")):
                sources.append(inv.parent)
    if len(sources)>1:
        raise RuntimeError("Multiple recovery archives. Attach just the one to continue.")
    if sources:
        source=sources[0]
        if source.is_dir():
            unpacked=source
            source=home/"expanded.zip"
            inv=json.loads((unpacked/"INVENTORY.json").read_text())
            with zipfile.ZipFile(source,"w",allowZip64=True) as z:
                for name in [*inv,"INVENTORY.json"]:
                    p=(unpacked/name).resolve()
                    if not p.is_relative_to(unpacked.resolve()) or not p.is_file():
                        raise ValueError("Bad expanded archive")
                    z.write(p,name)
        run("-c","from tools.nova_session import recover,Path; import sys; recover(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],sys.argv[4]=='True')",source,STATE,VERSION,SMOKE)
        print("Recovered the source-matched campaign")
    else:
        print("Continuing existing session" if STATE.exists() else "Fresh start")
    """)
    md("""
    ### 4 / Train, reload and challenge each model
    Each worker owns one GPU. Calibration sets the common step count. Preflight checks run before fitting. The active policy gets 48 initial examples, 12 questions and 12 audit labels. Passive controls get 72 examples. All policies share 64 unseen queries per task. The first evaluation uses 11 families. Extra blocks vary width and noise independently of the primary comparison.

    A training checkpoint is refreshed approximately every eight minutes. The two export archives are updated about every 20 minutes, after the primary comparisons and at the end. Keep the session running through final export.
    """)
    code("""
    run("-m","tools.nova_session",STATE,"--output",OUT,"--source",VERSION,"--commit",BASE_COMMIT,
        *(["--smoke"] if SMOKE else []))
    """)
    md("""
    ### 5 / Results and downloads
    **NOVA_SUMMARY.zip** contains the comparison tables, learning curves, checks and decisions. **NOVA_RESUME.zip** also contains trained weights, model handoffs, raw case receipts and unfinished optimizer states. Download both. A completed screen remains a development result. A passing warm-start check does not mean the larger model learned more.
    """)
    code("""
    try:
        from IPython.display import display, Markdown
    except ImportError:
        display, Markdown = print, str
    def read(name):
        return json.loads((STATE/name).read_text(encoding="utf8"))
    status=read("STATUS.json")
    clock=read("clock.json")
    plan=read("plan.json")
    title="CPU REHEARSAL" if SMOKE else ("SCREEN FINISHED" if clock["complete"] else "PARTIAL")
    display(Markdown(f'**{title}** · {status["finished_fits"]}/{status["required_fits"]} fits · {clock["elapsed"]/60:.1f} scheduled minutes · {plan["steps"]} steps per phase'))
    for seed,r in status["primary"].items():
        lines=["### Seed "+seed,"|Model|Accuracy|Perfect tasks|Brier score|","|---|---:|---:|---:|"]
        for key in ("compact","symbolic","parent20","continue20","twin50","moments20","grown50","scratch50","grown50_random","grown50_direct"):
            row=r["scores"][key]
            lines.append(f'|{key}|{row["pct"]:.2f}%|{row["exact"]}/{r["tasks"]}|{row["brier"]:.4f}|')
        display(Markdown(chr(10).join(lines)))
    print("Pending",status["pending"],"· depth screen",status.get("depth_screen"),"· follow-up blocks",len(read("FOLLOWUP.json")))
    for pair,stats in status.get("growth",{}).items():
        print(pair,[(r["seed"],r["pp"],r["ci"],r["pass"]) for r in stats])
    for name in ("NOVA_SUMMARY.zip","NOVA_RESUME.zip"):
        with zipfile.ZipFile(OUT/name) as z:
            inventory=json.loads(z.read("INVENTORY.json"))
            for key,want in inventory.items():
                with z.open(key) as f:
                    if hashlib.file_digest(f,"sha256").hexdigest()!=want:
                        raise ValueError("Archive verification failed for "+key)
        print(name,round((OUT/name).stat().st_size/1048576,2),"MiB · verified")
    """)
    for i, c in enumerate(book.cells):
        c.id = f"nova-{i:03d}"
    nb.validate(book)
    return book


if __name__ == "__main__":
    path = ROOT / "notebooks/BALAH_JANUS_NOVA_T4X2.ipynb"
    nb.write(build(ROOT.parent / "Nova56-20261230/runs"), path)
    print(path, path.stat().st_size)
