"""Build a single importable Kaggle notebook with reviewable source cells."""

import ast
import json
from hashlib import sha256
from pathlib import Path

import nbformat as nb

ROOT = Path(__file__).resolve().parents[1]
FILES = sorted((ROOT / "experiments/meridian").glob("*.py")) + [
    ROOT / "tests/test_meridian.py"
]
FILES.extend(
    ROOT / "experiments/janus_unified" / name
    for name in ("__init__.py", "constraints.py", "lessons.py", "mind.py", "screen.py")
)
sources = {p.relative_to(ROOT).as_posix(): p.read_text(encoding="utf8") for p in FILES}
hashes = {key: sha256(value.encode()).hexdigest() for key, value in sources.items()}
version = sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
book = nb.v4.new_notebook(
    metadata={
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.11"},
        "accelerator": "GPU",
        "kaggle": {
            "accelerator": "nvidiaTeslaT4",
            "isGpuEnabled": True,
            "isInternetEnabled": True,
            "language": "python",
            "sourceType": "notebook",
        },
    }
)


def md(s):
    book.cells.append(nb.v4.new_markdown_cell(s.strip()))


def code(s):
    compile(s.strip(), "<meridian>", "exec")
    book.cells.append(nb.v4.new_code_cell(s.strip()))


md("""
# BALAH  /  Janus United + Meridian
### Janus Unified B + Janus 2 · DIA-03 through DIA-18 · original Echo recovery

**One session, two T4s, ten hours of wall time.** Attach your own **ECHO_RESUME.zip** as a private Kaggle input. An expanded copy is fine. Keep Internet on for two public Git checkouts. Choose **GPU T4 x2** and **Run All**. No API key, source edits or other dataset required.

The intake expects at least 60 completed fits and the two width-192 checkpoints. It requires the original runtime, Tesla T4 and PyTorch 2.11.0+cu130. A mismatch skips Echo recovery and lets the new queue run until minute 585. Duplicate copies are matched by checkpoint and handoff hashes. Conflicting copies are never merged. Do not attach the summary in place of the resume archive.

| When | Work |
|---|---|
| Startup | Verify both pinned revisions, source checksums, hardware, recovery data, platform checks and tests |
| Through minute 390 | Two GPU workers train from a priority queue. One CPU worker runs the original symbolic studies on fresh histories. |
| Around minute 390–400 | Save results and restart archives for the new studies. Early completion releases the GPUs immediately. |
| Remaining time | Return to the untouched original Echo source. Skip completed fits, restore both interrupted fits and train pending jobs. Reserve 20 minutes within Echo for export, then refresh the combined comparison. |

This is a soft deadline. Measured throughput determines how much fits. Check the final counts before calling a screen complete. A two-GPU session may consume up to 20 accelerator-hours.

**Return** MERIDIAN_SUMMARY.zip and Echo/ECHO_SUMMARY.zip. **Keep** MERIDIAN_RESUME.zip and Echo/ECHO_RESUME.zip. To continue a partial new screen, attach both resume archives to a clean session with this same notebook. Use only your own checkpoints.
""")
md("""
## 01  /  What the runs test

| Line | Test and control |
|---|---|
| Janus 2 | A continuous GRU gates long and recent evidence using the number of previous objects. Compare stable, volatile, switches, unseen noise and memory interventions against matched old Echo, local, recent, rate and recurrent fits. |
| DIA-03–05 | Run the original procedure acquisition, alphabet transfer and next-lesson studies. Neural tasks separately test prefix, suffix and transformation induction. |
| DIA-06–08 | Test trust after drift, rearrangements and variable output lengths. Challenge the networks with a held-out five-bit output. |
| DIA-09–11 | Test conflicting rules, a third mapping and rare returns against controls that scramble prior evidence. |
| DIA-12–13 | Buy three sets of guesses on new histories. Compare random, hit and within-group selection. Test trained models on actual DIA-12 transcripts from separate seeds. |
| DIA-14 | Share an exhaustive mapping pass across positive and negative controls. Require a positive paired lower bound over hits alone on both fresh rare blocks before considering replication. |
| DIA-15 | Switch the mapping before the third purchase. Compare full, recent, masked, shuffled and empty histories. |
| DIA-16 | Spend three full demonstrations on uncertain versus random inputs, using equal network calls. Score eight fresh queries per history. |
| DIA-17 | Measure bit Brier loss, confidence error, coverage and wrong accepted answers at a fixed 80% threshold. Joint confidence uses a product of marginal probabilities. |
| DIA-18 | Compare blocked and interleaved training with the same examples and update count. Inspect retention across all eight training families and six challenge panels. |

**Janus United goes first.** Six new jobs compare three seeds of Janus Unified B at 20,061,979 parameters against the 1,731-parameter version. Both train from scratch for 4,096 updates of 64 episodes. They share examples, inference limits and held-out queries. The large model adds six 512-wide contextual blocks over the output positions. Both use the programmed permutation constraints. No Phase I weights or extra dataset are required.

Score exact words on rare, alternating and third-rule returns (3,072 per seed). Check active vs random questions, memory removal, positive-only replies, one pass, always refine, fixed correlation and an exact recent solver. Inspect stable, reset and independent cases separately. Require gains over the small model across all three seeds before considering scale-up. Compare compute separately. Missing partners remain pending.

**42 fits in total.** The six above are interleaved with the original 36 fits. · 12 Janus 2 fits, 6 smaller Meridian controls and 18 large Meridian fits. The first 18 original jobs interleave both model lines across three seeds. The final six extend training from 12,288 to 24,576 updates on new seeds. The schedule may end mid-pair. Use only completed pairs. Compare the two architectures on their own tasks. No combined intelligence score.

**Decision guide** · Treat a Janus gain as promising only if it beats both Echo and continuous recurrence across all three seeds on both switch directions without a material stationary loss. Inspect each direction and width separately. For Meridian, compare against masked feedback on rare histories and inspect the random-rule control for shortcuts. The new neural tests are adaptations. The symbolic programs remain separate. All outcomes are exploratory pending independent confirmation.
""")
md("## 02  /  Start the clock and pin the two source trees")
code("""
import hashlib, json, os, subprocess, sys, time
from pathlib import Path
START = time.monotonic()
os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                  PYTHONHASHSEED="0", CUBLAS_WORKSPACE_CONFIG=":4096:8",
                  PLANTHIR_CAMPAIGN_MODE="FULL", PLANTHIR_SESSION_MINUTES="600",
                  PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
REPO = "https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI.git"
def checkout(sha, tree):
    path = Path("/tmp") / ("balah-" + sha[:12])
    path.mkdir(exist_ok=True)
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=path, text=True, timeout=240).strip()
    if not (path / ".git").exists():
        git("init", "-q")
    git("fetch", "--no-tags", "--depth=1", REPO, sha)
    git("checkout", "-q", "--detach", sha)
    if git("rev-parse","HEAD") != sha or git("rev-parse","HEAD^{tree}") != tree or git("diff", "HEAD", "--name-only"):
        raise RuntimeError("Unverified checkout. Use a clean session.")
    print("Verified", sha, flush=True)
    return path

BASE = checkout("f254dd707d45d18c50b64d139f124408a526fcc8","f7f13007e92a976761b5e5652c3d1c6479b8e7aa")
ECHO = checkout("4252b88dc2a41e433dbf66dbf22ee3d3e4644fb7","099a5ba7fc2a57861243c1e88bf068816e8dc2c3")
SOURCES = {}
""")
md("""## 03  /  Experiment source
Each cell below stores a complete module. No pasted code or manual configuration is required. The final cells verify and run this exact code.""")
for name, body in sources.items():
    assert "'''" not in body
    code(f"# {name}\nSOURCES[{name!r}] = r'''{body}'''")
md("## 04  /  Verify, train, measure and resume")
code(
    f"EXPECTED = {hashes!r}\nVERSION = {version!r}\n"
    + """
actual = {name:hashlib.sha256(body.encode()).hexdigest() for name,body in SOURCES.items()}
if actual != EXPECTED or hashlib.sha256(json.dumps(actual,sort_keys=True).encode()).hexdigest()!=VERSION:
    raise ValueError("Missing or modified source cell. Run all cells from the original notebook.")
for name,body in SOURCES.items():
    compile(body,name,"exec")
    dest=BASE/name
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_bytes(body.encode())
print("Verified Meridian package", VERSION, flush=True)
subprocess.run([sys.executable,"-u","-m","experiments.meridian.launch",str(START),str(ECHO),VERSION],
               cwd=BASE,check=True)
"""
)
md("## 05  /  Results and recovery")
code("""
root = Path("/kaggle/working")
status = json.loads((root/"Meridian/STATUS.json").read_text())
echo_file=root/"Echo/FINAL_STATUS.json"
old=json.loads(echo_file.read_text()) if echo_file.exists() else dict(status="NOT RESUMED - check intake",completed="?",planned=72)
print("Elapsed minutes",round((time.monotonic()-START)/60,1))
print("Echo",old["status"],old["completed"],"/",old["planned"])
print("Meridian",status.get("new_complete"),"/ 42 | Symbolic",status.get("symbolic_files"),"/ 362")
for name,row in status.get("united",{}).items():
    print(name,row["parameters"],"parameters. Exact words out of 3072",row["correct"])
for seed in (307,311,313):
    rows=status.get("united",{})
    a,b=[rows.get(f"united-{w}-{seed}") for w in (512,0)]
    print("United",seed,"large minus small",a["correct"]["full"]-b["correct"]["full"] if a and b else "pending")
print("New jobs pending",status.get("pending"))
print("Three-seed comparisons",status.get("complete_groups",{}))
print("Incomplete comparison groups", status.get("incomplete_groups",{}))
print("Errors",status.get("errors")," | Gauntlet",status.get("coverage"))
for panel,row in status.get("panels",{}).items():
    print(panel,row)
for pair in status.get("pairs",[]):
    if pair["rival"] in ("echo","recurrent"):
        print(pair["fit"],"vs",pair["rival"],"Brier gains",pair["brier_gain"])
    elif "exact_gain" in pair:
        print(pair["fit"],"vs",pair["rival"],"rare exact gain",pair["exact_gain"]["rare"],
              "switch",pair["exact_gain"]["switch"],"active extra correct",pair["active_gain"])
for file in sorted([*root.glob("MERIDIAN*.zip"),*(root/"Echo").glob("ECHO*.zip")]):
    print("KEEP" if "RESUME" in file.name else "RETURN", file, round(file.stat().st_size/1e6,2), "MB")
""")
for i, cell in enumerate(book.cells):
    cell.id = f"meridian-{i:02d}"
nb.validate(book)
target = ROOT / "notebooks/BALAH_JANUS_UNITED_T4X2.ipynb"
nb.write(book, target)
check = nb.read(target, as_version=4)
nb.validate(check)
scope = {"SOURCES": {}}
for cell in check.cells:
    if cell.cell_type == "code" and cell.source.startswith("# "):
        assignment = ast.parse(cell.source).body[0]
        key = ast.literal_eval(assignment.targets[0].slice)
        scope["SOURCES"][key] = ast.literal_eval(assignment.value)
assert scope["SOURCES"] == sources
print(target, version, target.stat().st_size)
