"""Build from the BALAH repository root. No network used during assembly."""
import base64
import json
from pathlib import Path
import zlib

BASE = "3b5f2fd0d4fc64adc4fd8a31c5cc4ce30cbcbbbc"
files = sorted(Path("experiments/janus").glob("*.py")) + [Path("tests/test_janus.py")]
files += [Path("experiments/janus_joint.py"), Path("tests/test_janus_joint.py")]
content = {p.as_posix(): p.read_text(encoding="utf8") for p in files}
payload = base64.b64encode(zlib.compress(json.dumps(content).encode(), 9)).decode()


def cell(id_, kind, text):
    doc = dict(id=id_, cell_type=kind, metadata={}, source=text.strip().splitlines(True))
    if kind == "code":
        doc.update(execution_count=None, outputs=[])
    return doc


cells = [
    cell("intro", "markdown", """
# Janus · What survives a correction?
CPU only · 32 seeds × four histories × three stages · exploratory.
Choose a CPU runtime and Run all. The first cell fetches the pinned BALAH infrastructure.
The notebook includes the exact learner and tests. Internet is needed for the Git fetch.
To resume on a new runtime, restore the entire janus-output folder beside this notebook.
Use the same Python version. The final cells export both studies and plots the learning curves.
"""),
    cell("setup", "code", """
from pathlib import Path
import base64, json, os, subprocess, sys, zlib
assert sys.version_info >= (3,11)
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
repo = Path.cwd() / "janus-base"
out = Path.cwd() / "janus-output"
base = "BASE_COMMIT"
def git(*args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()
if not repo.exists():
    repo.mkdir()
    git("init", "-q")
if not (repo / ".git").exists():
    raise RuntimeError("Unexpected folder. Use a clean runtime.")
if not (repo / "AGENTS.md").exists():
    git("fetch", "--depth=1", "https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI.git", base)
    git("checkout", "-q", "--detach", base)
assert git("rev-parse", "HEAD") == base and not git("diff", "HEAD", "--name-only")
source = json.loads(zlib.decompress(base64.b64decode("PAYLOAD")))
for name, text in source.items():
    p = repo / name
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists() and p.read_text(encoding="utf8") != text:
        raise RuntimeError(f"Existing source differs: {p}")
    p.write_text(text, encoding="utf8")
print("Prepared", len(source), "files on", base)
""".replace("BASE_COMMIT", BASE).replace("PAYLOAD", payload)),
    cell("screen", "code", """
subprocess.run([sys.executable, "-u", "-m", "experiments.janus.screen", "screen", str(out)],
               cwd=repo, check=True)
"""),
    cell("joint", "code", """
subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_janus_joint.py"], cwd=repo, check=True)
subprocess.run([sys.executable, "-u", "-m", "experiments.janus_joint", str(out)], cwd=repo, check=True)
joint = json.loads((out / "joint/metrics.json").read_text())["state"]["metrics"]
for key, row in sorted(joint.items()):
    if "/all/" in key:
        print(key, {m: round(row[m+"_acc"], 3) for m in ("active","verify","joint","joint_random","joint_flat")})
"""),
    cell("curves", "code", """
import matplotlib.pyplot as plt
metrics = json.loads((out / "metrics.json").read_text())["state"]
fig, axes = plt.subplots(1, 2, figsize=(11,4), sharey=True)
for ax, width in zip(axes, [8,12]):
    for kind in ("reverse", "left", "right", "neither"):
        curve = [metrics[f"{i}/{width}/{kind}/{kind}"]["gain"] for i in (0,1,4)]
        ax.plot([0,6,24], curve, marker="o", label=kind)
    ax.set(title=f"{width} sensors", xlabel="Prior changes presented", xticks=[0,6,24])
    ax.axhline(0,color="black",linewidth=.6)
axes[0].set_ylabel("Brier improvement over fixed prior")
axes[1].legend()
plt.show()
for key, row in sorted(metrics.items()):
    if key.startswith("4/"):
        print(key, "gain", round(row["gain"],4), "SE", round(row["gain_se"],4),
              "verify", round(row["verify_four_acc"],3), "active", round(row["active_four_acc"],3))
print(out / "janus.zip")
if "google.colab" in sys.modules:
    from google.colab import files
    files.download(str(out / "janus.zip"))
    files.download(str(out / "joint.zip"))
""")]
nb = dict(nbformat=4, nbformat_minor=5,
          metadata={"kernelspec": dict(name="python3", display_name="Python 3", language="python")},
          cells=cells)
Path("notebooks/BALAH_JANUS.ipynb").write_text(json.dumps(nb, indent=1)+"\n", encoding="utf8")
