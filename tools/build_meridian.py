"""Build a single importable Kaggle notebook with reviewable source cells."""

import ast
import sys
import subprocess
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
FILES.extend(
    ROOT / "experiments" / (n + ".py")
    for n in (
        "dia19",
        "dia19_campaign",
        "dia19_study",
        "milestone3",
        "milestone3_run",
        "dia24",
        "dia26",
        "janus_unified/train",
    )
)
FILES.extend(
    ROOT / "tests" / ("test_" + n + ".py")
    for n in ("dia19", "milestone3", "dia24", "dia26", "janus_unified")
)
FILES.extend(
    ROOT / "docs/BALAH" / (n + "_PLAN.md")
    for n in (
        "DIA19",
        "DIA19D",
        "MILESTONE3B",
        "MILESTONE3C",
        "DIA25",
        "DIA26",
        "DIA29",
        "DIA30",
        "DIA31_32",
    )
)
FILES.append(ROOT / "tools/janus_session.py")
FILES.append(ROOT / "Experiment Result/BALAH/JANUS_UNIFIED_B.json")
sources = {p.relative_to(ROOT).as_posix(): p.read_text(encoding="utf8") for p in FILES}
# Export the small reference as numeric data, never execute checkpoint code.
python = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(sys.executable)
weights = (
    Path(sys.argv[2])
    if len(sys.argv) > 2
    else ROOT.parent / "J2U-5a3cc6b2-study/conditioned-307/weights.pt"
)
sources["conditioned.json"] = subprocess.check_output(
    [
        str(python),
        "-c",
        "import torch,json,sys; d=torch.load(sys.argv[1],map_location='cpu',weights_only=True); print(json.dumps(dict(d,weights={k:v.tolist() for k,v in d['weights'].items()})))",
        str(weights),
    ],
    text=True,
).strip()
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
# BALAH  /  Janus United + Meridian | Palantiri Level 9
### Janus Unified B + Janus 2 · DIA-03 through DIA-32 · original Echo recovery

**One session, two T4s, 602 minutes of scheduled wall time plus export.** Attach your own **MERIDIAN_RESUME.zip** to restore the interrupted training queue. Add **ECHO_RESUME.zip** for the earlier Echo queue. Both are optional for a fresh Meridian run. A summary cannot restore optimizer state. An expanded copy is fine. Keep Internet on for two public Git checkouts. Choose **GPU T4 x2** and **Run All**. No API key, source edits or other dataset required.

The intake expects at least 60 completed fits and the two width-192 checkpoints. It requires the original runtime, Tesla T4 and PyTorch 2.11.0+cu130. A mismatch skips Echo recovery and lets the new queue run until minute 602. Duplicate copies are matched by checkpoint and handoff hashes. Conflicting copies are never merged. Do not attach the summary in place of the resume archive.

| When | Work |
|---|---|
| Startup | Verify both pinned revisions, source checksums, hardware, recovery data, platform checks and tests |
| Through minute 390 with Echo or 602 without | Two GPU workers train from a priority queue. Separate CPU workers run symbolic studies and the Palantiri transfer queue. |
| With Echo, around minute 390–400 | Save results and restart archives for the new studies. Early completion releases the GPUs immediately. |
| Remaining time | Return to the untouched original Echo source. Skip completed fits, restore both interrupted fits and train pending jobs. Reserve 20 minutes within Echo for export, then refresh the combined comparison. |

This is a soft deadline. Measured throughput determines how much fits. Check the final counts before calling a screen complete. A two-GPU session may consume up to 20 accelerator-hours.

An independent CPU queue runs fresh reliability experiments until minute 602 even if training finishes early. Time starts in the first code cell. Final export follows. The target is wall time. GPU utilization depends on job duration. A host cutoff, failed checks or insufficient storage can interrupt the run. The final cell reports actual elapsed time and pending work.

**Return** MERIDIAN_SUMMARY.zip and Echo/ECHO_SUMMARY.zip. **Keep** MERIDIAN_RESUME.zip and Echo/ECHO_RESUME.zip. To continue a partial new screen, attach both resume archives to a clean session with this same notebook. Use only your own checkpoints.
""")
md("""
## 01  /  What the runs test

The new CPU queue starts with DIA-30 and a fresh replication of DIA-29. Each registered study runs a smoke test, full study and exact replay of each. The historical protocols repeat their original seeds for reproducibility. The transfer studies use the embedded frozen 1,731-parameter Unified B reference, independent of the large GPU fits. See Meridian/late/status.json for completion and each study/report.json for evidence. A replayed result may still fail its hypothesis.

| Study | Matched tests |
|---|---|
| DIA-19 and 19D | Intervention planning, noise, rewiring and matched readers |
| DIA-20 to 23 | Practice, transfer, reversal, evidence overrides and planning |
| DIA-24 and 25 | Unknown corruption, switch rates, selective forgetting and regular vs irregular schedules |
| DIA-26 to 28 | Cautious trust, recovery after inversion and unknown repeating templates |
| DIA-29 | Flexible vs rigid clocks, offset starts and long cycles |
| DIA-30 | Changed cycle lengths with full or missing evidence, compared with DIA-29 and reset |
| DIA-31 | Repeat cycle changes with 10%, 30%, 50% and 70% of demonstrations missing. Each round uses new seeds, smoke tests and exact replay. |
| DIA-32 | Train matched clean and corrupted models across three seeds and two sizes. Grade fixed demonstrations with 0%, 15% and 30% label noise and retain active-query controls. |

The GPU queue has 54 jobs including the original 42. The new 12 jobs test robustness on the 1,731 and 20,061,979 parameter models. A fixed shape for numeric inference is tested before training and at handoff. The old restart is accepted only with a matching job plan and recognized source version. Migrated runs retain their provenance. Use only your own archives.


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

**Original 42 fits.** The six above are interleaved with the original 36 fits. · 12 Janus 2 fits, 6 smaller Meridian controls and 18 large Meridian fits. The first 18 original jobs interleave both model lines across three seeds. The final six extend training from 12,288 to 24,576 updates on new seeds. The schedule may end mid-pair. Use only completed pairs. Compare the two architectures on their own tasks. No combined intelligence score.

**Decision guide** · Treat a Janus gain as promising only if it beats both Echo and continuous recurrence across all three seeds on both switch directions without a material stationary loss. Inspect each direction and width separately. For Meridian, compare against masked feedback on rare histories and inspect the random-rule control for shortcuts. The new neural tests are adaptations. The symbolic programs remain separate. All outcomes are exploratory pending independent confirmation.
""")
md("## 02  /  Start the clock and pin the two source trees")
code("""
import hashlib, json, os, subprocess, sys, time
from pathlib import Path
START = time.monotonic()
os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                  PYTHONHASHSEED="0", CUBLAS_WORKSPACE_CONFIG=":4096:8",
                  PLANTHIR_CAMPAIGN_MODE="FULL", PLANTHIR_SESSION_MINUTES="602",
                  PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
REPO = "https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI.git"
def checkout(sha, tree):
    path = Path("/tmp") / ("balah-" + sha[:12])
    path.mkdir(exist_ok=True)
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=path, text=True, timeout=240).strip()
    if not (path / ".git").exists():
        git("init", "-q")
    for attempt in range(3):
        try:
            git("fetch", "--no-tags", "--depth=1", REPO, sha)
            break
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired):
            if attempt==2: raise
            time.sleep(5*(attempt+1))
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
    if name.endswith(".py"): compile(body,name,"exec")
    dest=BASE/name
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_bytes(body.encode())
# Give Palantiri a stable local source revision including the verified overlay.
def snapshot_git(*args):
    return subprocess.check_output(["git","-c","user.name=Meridian","-c","user.email=local@example.invalid",*args],cwd=BASE,text=True,
        env=dict(os.environ,GIT_AUTHOR_DATE="2026-12-28T00:00:00Z",GIT_COMMITTER_DATE="2026-12-28T00:00:00Z")).strip()
snapshot_git("add","-f","--",*SOURCES.keys())
snapshot_git("commit","-q","-m","Verified Meridian "+VERSION)
os.environ["MERIDIAN_SNAPSHOT"]=snapshot_git("rev-parse","HEAD")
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
print("DIA-19 through 30",status.get("late_studies","missing"))
print("DIA-31 rounds",len(status.get("DIA31",{}).get("rounds",[])), "primary",status.get("DIA31",{}).get("primary_pass"))
print("DIA-32",status.get("DIA32"))
print("Wall time and worker status",json.loads((root/"Meridian/workers.json").read_text()))
print("Elapsed minutes",round((time.monotonic()-START)/60,1))
print("Echo",old["status"],old["completed"],"/",old["planned"])
print("Meridian",status.get("new_complete"),"/ 54 | Symbolic",status.get("symbolic_files"),"/ 362")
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
target = ROOT / "notebooks/BALAH_PALANTIRI_DIA32_T4X2.ipynb"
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
