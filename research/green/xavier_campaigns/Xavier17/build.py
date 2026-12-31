"""Rebuild the standalone offline notebook from the readable sources."""
from pathlib import Path
import hashlib,lzma,base64,json,zipfile
import nbformat as nb
root=Path(__file__).resolve().parent
src=root/"runtime"
files={p.relative_to(src).as_posix():p.read_text(encoding="utf-8-sig") for p in sorted(src.rglob("*"))
       if p.is_file() and (p.suffix==".py" or p.name=="LICENSE")}
blob=lzma.compress(json.dumps(files,ensure_ascii=False,separators=(",",":")).encode(),preset=9)
data=base64.b85encode(blob).decode()
sha=hashlib.sha256(blob).hexdigest()
book=nb.v4.new_notebook(metadata=dict(kernelspec=dict(display_name="Python 3",language="python",name="python3"),
    language_info=dict(name="python"),kaggle=dict(accelerator="nvidiaTeslaT4",isInternetEnabled=False,
    language="python",sourceType="notebook",isGpuEnabled=True)))
cells=book.cells
def md(s):cells.append(nb.v4.new_markdown_cell(s.strip()))
def code(s,hide=False):
    cell=nb.v4.new_code_cell(s.strip())
    if hide:cell.metadata.update(dict(jupyter=dict(source_hidden=True),collapsed=True))
    cells.append(cell)
md("""
# Xavier 17   /   Learning under changing evidence

**An offline BALAH and Hexcore experiment** &nbsp; | &nbsp; 20.16M parameters &nbsp; | &nbsp; 3 learning strategies &nbsp; | &nbsp; 2 test cohorts

In Kaggle, choose **GPU T4 x2** and **Run All**. One CUDA GPU also works. No attached datasets, credentials, internet, or pretrained weights are needed. Leave the bundled source cell unchanged.

| Run | Seeds | Updates per strategy and seed | Purpose |
|---|---:|---:|---|
| smoke | 1 | 16 | Exercise all stages, saving and restart checks |
| pilot | 1 | 1,536 | Check learning and identify failure modes |
| full | 3 | 16,384 | Compare nine training runs on matched tests |

Run time depends on the GPU and load. A time limit stops new training after saving progress. To continue across sessions, attach your own previous Kaggle output and set RESUME below to the directory containing PLAN.json and the individual run folders with resume.pt. The compact results ZIP contains evidence only.
""")
code("""
from pathlib import Path
import os, sys, json, subprocess, tempfile
MODE = "full"
HOURS = 10.25
RESUME = None
work = Path("/kaggle/working") if os.name != "nt" and Path("/kaggle/working").is_dir() else Path.cwd()
output = work / ("XAVIER17_" + MODE)
assert MODE in ("full", "pilot", "smoke") and 0 < HOURS < 11
""")
md("""
## 1 &nbsp; Research decisions

* **BALAH Janus United and DIA-32** supply a shared causal transformer with six layers and 512 channels. The native task predicts hidden bit permutations from changing histories with noisy labels. Xavier adds a residual pathway and an eight-candidate scorer. It averages eight cyclic orderings at test time.
* **DIA-13, 24, 25, 34 and the local DIA-44 to 48 work** motivate contradictory evidence, three distinct questions, and a reliability estimate with 0.8 decay. Two teachers swap error rates partway through a stream. The simulator audits past corruptions after each episode. This is privileged feedback available in this experiment.
* **The local DIA-55 failure** motivates a separate coverage test. The generator includes repeated inputs and deeper expression trees. Every failure counts, including a missing answer. Programs with equal outputs across all 256 inputs collapse into a single class.
* **Xavier Desk** motivates learning compositions of string transformations. Two primitives appear only at test time. Their implementations are supplied to the search library. The learner ranks proposals from feedback. This does not establish unconstrained tool invention, conversation or desktop autonomy.

The bundled source includes the MIT license. The next cell checks the compressed source hash and extracts only Python files and the license to a fresh temporary directory.
""")
code('import base64, hashlib, lzma\npayload = (\n'+'\n'.join(repr(data[k:k+3200]) for k in range(0,len(data),3200))+
    '\n)\npacked = base64.b85decode(payload)\nif hashlib.sha256(packed).hexdigest() != "'+sha+'": raise ValueError("Embedded source damaged")\n'+"""
source = Path(tempfile.mkdtemp(prefix="xavier17-")).resolve()
files = json.loads(lzma.decompress(packed))
for name, body in files.items():
    path = (source / name).resolve()
    if source not in path.parents or (path.suffix != ".py" and name != "LICENSE"):
        raise ValueError(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body.encode("utf8"))
print("Verified and extracted", len(files), "files to", source)
del files, packed, payload
""",True)
md("""
## 2 &nbsp; Train and check retention

The first quarter trains native prediction. The second quarter mixes native and logic. The final half compares **focus** on text, **rehearsal** with 50% text and 25% each earlier domain, and **isolated** text training with a separate 99,936-parameter copy of the residual pathway. Isolation explicitly uses the domain bit. Equal update counts mean different text exposure and compute.

The runner checks Palantiri and Gauntlet calibration, preflight, live checkpoints, exact optimizer replay, final model reload and paired results. Numeric checks cover the supplied numeric interface. Review failures and inapplicable tests in the output. All results are exploratory and unsealed.
""")
code("""
command = [sys.executable, "-B", "-u", str(source / "launch.py"), MODE, str(output), str(HOURS)]
if RESUME is not None:
    command.append(str(Path(RESUME).resolve()))
subprocess.run(command, cwd=source, check=True)
""")
md("""
## 3 &nbsp; Compare outcomes

Logic uses 24 noisy starting observations. Text uses one starting example, with a separate four-example comparison. Both receive three more answers. Each full run tests 320 logic and 128 text targets. Native scores measure exact eight-bit predictions. The teachers, targets and question budgets are shared across strategies. Repeated seeds do not create additional independent test cases.
""")
code("""
def read(path):
    return json.loads(path.read_text(encoding="utf8"))

summary = read(output / "SUMMARY.json")
print("Stage 2", summary["stage2"])
print("Review", summary["other_verdicts"])
print("Seed  Strategy    Native 15% before/after    Logic    Lost   Text   Text with 4")
panels = []
for run in summary["runs"]:
    folder = output / f"x17-{run['seed']}-{run['arm']}"
    result = read(folder / "final.json")
    panels.append(result)
    def ratio(row):
        return f"{row['neural']}/{row['n']}"
    print(f"{run['seed']}  {run['arm']:10s}  {run['native_before']['15']:7.2%} -> {run['native']['15']:7.2%}       "
          f"{ratio(run['logic']):8s} {run['lost_logic']:3d}   {ratio(run['text']):8s} {ratio(result['text_four_examples'])}")
print("Paired changes", summary["paired_rehearsal_minus_focus"])
print("Compact evidence", output / "XAVIER17_RESULTS.zip")
print("Weights and resume files", output)
""")
md("""
## 4 &nbsp; Locate the bottleneck

The narrow generator excludes deeper or repeated-input proposals and novel tools. Top 32 measures normal search coverage. Top 8 measures the remaining ceiling after questions. Committee uses evidence costs alone. Random buys three random answers. Fixed uses a constant trust prior. Blind masks syntax features. Bounded limits neural adjustments to one point. The accepted subset requires committee agreement and a score probability of at least 0.8. This threshold has no calibration guarantee.
""")
code("""
for result in panels:
    print(result["cfg"]["name"])
    print("Family         n  Narrow Top32 Top8 Committee Neural Random Fixed Blind Bounded  Correct/accepted")
    for family, g in result["groups"].items():
        keys = ("n","narrow","top32","top8","committee","neural","random","no_history","no_syntax","bounded")
        print(f"{family:12s}", " ".join(f"{g[k]:5d}" for k in keys), f"  {g['verified']}/{g['accepted']}")
    failures = [row for row in result["rows"] if not row["hit"]["neural"]]
    if failures:
        r = failures[0]
        print("Example miss", r["case"], "target", r["target"], "selected", r["chosen"]["neural"],
              "survived top 8", bool(r["top8"]), "questions", r["questions"])
""")
md("""
## 5 &nbsp; Save a verified reference

The isolated branch freezes all common weights. Recover its pre-text base for each seed and check the weights and every stored outcome against the halfway evaluation. This provides a rollback point if adaptation regresses.
""")
code((root/"recover.py").read_text(encoding="utf-8-sig"))
md("""
## 6 &nbsp; Try a transformation

Edit the examples below. The preview takes all four supplied pairs, reranks consistent transformations and checks whether alternative programs disagree on the new strings. This interactive demo bypasses the benchmark question policy. It leaves your files unchanged.

Program letters represent upper, lower, reverse, trim, remove digits, spaces to hyphens, underscores to spaces, dots to underscores, remove hashes and dots to hyphens in the order `u l r t d h s p f x`.
""")
code((root/"demo.py").read_text(encoding="utf-8-sig"))
for i,cell in enumerate(cells):
    cell.id=f"x17-{i:02}"
    if cell.cell_type=="code":compile(cell.source,cell.id,"exec")
nb.validate(book)
out=root.parent/"XAVIER17_BALAH_20M_KAGGLE.ipynb"
out.write_text(json.dumps(book,ensure_ascii=False,separators=(",",":")),encoding="utf8")
assert out.stat().st_size<900000
nb.validate(nb.read(out,as_version=4))
print(out,out.stat().st_size,sha)
with zipfile.ZipFile(root/"XAVIER17_SOURCE.zip","w",zipfile.ZIP_DEFLATED) as z:
    for name,body in files.items():z.writestr("runtime/"+name,body.encode())
    for name in ["build.py","demo.py","README.md","verify.py","audit.py","REPORT.md","recover.py"]:
        if (root/name).exists():z.write(root/name,name)
