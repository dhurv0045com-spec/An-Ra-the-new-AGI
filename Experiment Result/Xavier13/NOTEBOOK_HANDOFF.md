# Xavier 13 | Notebook agent handoff

Build a small offline Kaggle launcher for the existing Python model. Keep the saved notebook below 900,000 bytes without outputs. Attach **Xavier13-source.tar.xz** as a private dataset. Use the pinned archive for every arm. It includes the Python model, old Python variants, tests, Palantiri and Gauntlet. No pretrained checkpoint is required. Separate native comparison projects live in Git.

## 1. Pin and verify

Use a fresh writable extraction on each kernel start. Require Python with tarfile data filtering, PyTorch CUDA and a GPU. Keep /kaggle/working for durable results. Capture Python, torch, CUDA, driver, GPU, free disk, archive hash, child command, timestamps and return code per run. Save the notebook and environment inventory with its results.

~~~python
import hashlib, json, os, subprocess, sys, tarfile, tempfile
from pathlib import Path

bundle, = Path("/kaggle/input").rglob("Xavier13-source.tar.xz")
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
if sha(bundle) != "df67c834806f45c03151b6f06569be5e3a56a490282e87a81b561f60d945bdc4":
    raise ValueError("Wrong source archive")
root = Path(tempfile.mkdtemp(prefix="x13-"))
with tarfile.open(bundle, "r:xz") as tf:
    tf.extractall(root, filter="data")
manifest = json.loads((root / "X13_MANIFEST.json").read_text())
if len(manifest) != 260 or any(sha(root / k) != h for k,h in manifest.items()):
    raise ValueError("Source integrity failure")
assert (root / "X13_REVISION").read_text().strip() == "f1167fa70728d76d0d9d06018f7c2027fb855a14"
out = Path("/kaggle/working/x13")
out.mkdir(exist_ok=True)

def run(gpu, log, *args):
    env = dict(os.environ, PYTHONPATH=str(root), CUDA_VISIBLE_DEVICES=str(gpu))
    cmd = [sys.executable, "-B", "-u", "-m", *map(str,args)]
    with (out / (log + ".log")).open("a") as f:
        print(cmd, file=f, flush=True)
        subprocess.run(cmd, cwd=root, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
~~~

Use one child per GPU. The child sees cuda:0 after masking. On two T4s run two independent jobs in separate directories, with a distinct log per job. Never split one model across both cards. Allow a single GPU fallback. Avoid collecting verbose output in cells.

## 2. Gate before spending the budget

~~~python
for check in ("doctor", "shield", "scientific-shield"):
    run(0, check, "anra_v5.palantiri", check)
for check in ("selfcheck", "calibrate-v4"):
    run(0, check, "gauntlet", check)
run(0, "tests", "unittest", "tests.test_xavier13")
~~~

Inspect structured results as well as process exits. An offline extraction has no Git history. Use X13_REVISION for provenance and perform repository checks on the pinned checkout where needed. Record unavailable capabilities. Block scientific confirmation on failed or unavailable required checks. Local doctor returned green_signal=true while a capability check reported cuda_production_ready=false and the shields reported FP16 overflow. Keep FP32 and rerun checks on target hardware. Keep the training smoke separate from production approval.

~~~python
trainer = "research.green.xavier13_train"
smoke = [trainer, "--out", out/"smoke", "--seed", 13001, "--steps", 96,
         "--batch", 64, "--every", 32, "--choices"]
run(0, "stop", *smoke, "--stop-after", 32)
assert (out/"smoke"/"resume.pt").is_file()
run(0, "restart", *smoke, "--resume")
~~~

Require 96 steps, 528 instrument observations, widths 4/8/12, finite losses, all parameter tensors receiving a finite nonzero gradient at step one, no adapter errors, successful numeric and choice preflights, equality of saved agent evaluation on reload and successful cold numeric export. Inspect every applicable check, including negative results. Repeat uninterrupted in a fresh directory and compare evaluation and loss to the resumed run under the same hardware. Record any nondeterminism. Passing restart alone does not establish bitwise equivalence.

## 3. Main experiment

~~~python
def train(gpu, seed, design, curriculum="mixed", resume=False):
    key = f"{seed}-{design}-{curriculum}"
    run(gpu, key, trainer, "--out", out/key, "--seed", seed, "--steps", 1536,
        "--batch", 64, "--every", 64, "--choices", "--design", design,
        "--curriculum", curriculum, *(["--resume"] if resume else []))
~~~

Run seeds 13101, 13102 and 13103, each with active, random and matched_interaction designs. Then add active arithmetic controls on the same seeds. Randomize order within seed and balance GPU assignment. Compare within seed. Keep 512 optimizer steps per width, 64 pairs plus 48 validation observations per width, and fixed data budgets. Keep the default optimizer and precision. The training loop generates sensor states, action transitions, byte prompts and measured instrument responses. Simulator labels supervise some objectives. Instrument reference values are reserved for scoring.

Measure complete wall time including evaluation and compression. For an 11-hour cap, reserve at least 45 minutes for export and recovery. Estimate from the first full job on each device and avoid starting work that cannot finish. Prioritize complete paired seed sets. If necessary continue unfinished jobs in a second session with identical inputs. Report missing runs explicitly. No throughput guarantee.

## 4. Required analyses

* Report direct and adaptive correct counts divided by 512 per sensor regime, arithmetic byte hits /512 and each mixed transfer family /64. Alphabet substitution leaves some prompts unchanged. Deduplicate against training and add independently generated structures before claiming out-of-distribution generalization.
* Report per-width final neural and selected MSE, chosen predictors, and per-wave history. Measure old-width loss again after each expansion using a fixed evaluation-only panel. Compare with random and matched designs. Include separate linear and quadratic scores on the same inputs as an extra evaluation. A selector win alone does not demonstrate neural improvement.
* Preserve numeric Stage 0, before/after Stage 1, Stage 2 and cold scores plus both choice preflights and live choice Stage 1. Count unavailable tests separately. Any adapter error invalidates that run. A failed capability is a measured negative. Never train on Gauntlet probes.
* Publish each seed, paired differences and ranges. Three seeds are exploratory. Before independent confirmation freeze the code, splits, metrics, thresholds, comparisons and stopping rule through Palantiri. Keep the sealed panel inaccessible to tuning. Preserve scientifically_complete=false for this runner.

## 5. Separate longitudinal tests for the notebook agent

The trainer does not run these studies. Use a fresh Xavier13Agent.load(path, "cuda") per arm. Follow tests/test_xavier13.py and prior test modules for fixtures. Record every decision before revealing evidence. Include a frozen copy, a disabled-component control and a simple baseline. Keep stream order, evidence budget and memory limit matched.

| Study | Intervention and measurement |
|---|---|
| Reuse and evidence | Mix familiar, ambiguous and new contexts. Reverse source reliability and duplicate correlated false reports. Measure wrong confident transfers, abstentions, evidence cost, accuracy and calibration against always-query and frozen trust. |
| Continual memory | Fill stores, add compatible and conflicting skills, revise and delete facts, consolidate and reload. Track bytes, reclaimed slots, old accuracy after each wave, new acquisition and resurrection of deleted facts. Reject any unauthorized overwrite or resurrection. |
| World repair | Stream noisy transitions with hidden switches and returns without resetting the learner. Compare uncertainty-guided and random exploration by prediction loss, recovery steps, planning reward and old-domain retention. |
| Concepts and reasoning | Hold out compositions, change surface symbols and introduce unseen classes. Score novel versus familiar accuracy, prefix invariance and transfer before and after verified correction. Test contradictory evidence separately. |
| Autonomous experiments | Compare predicted versus observed gains at equal probe counts. Inject harmful readout updates and verify rollback. Distinguish online readout repair from full backbone optimization. |

Report worst old-task drop and new-task gain jointly. A model that refuses every update cannot pass acquisition. Log param_summary(), serialized bytes and peak CUDA allocation separately. The fixed 20M applies to the neural network. Optional learned stores consume additional memory.

## 6. Recovery and delivery

Use resume.pt only for restarting the same training job. Preserve the whole job directory and the exact archive. A new seed, design, curriculum, batch, steps or source digest requires a new run. Copy interrupted jobs from read-only input to writable output before resuming. After a late export error try --resume from the final training checkpoint. Never silently start over.

Require exit zero and readable report.json with expected configuration, step count and checkpoint SHA-256. Check ZIP integrity and retain per-stage scorecards. Save agent.pt for persistent learned state, xavier13.pt for network weights and handoff.zip for numeric evaluation with the source environment. Keep resume.pt for interrupted or reproducibility runs. Agent export does not promise identical in-flight optimizer, queue or stream history. Load only trusted artifacts. Monitor disk before every job. Publish a compact table, raw per-job reports, checksums, logs and failure ledger even for partial runs. Keep model binaries and raw archives outside Git.
