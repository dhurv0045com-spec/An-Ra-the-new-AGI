"""Generate or verify the byte-identical X7 owner notebook for a given source SHA."""

import argparse
import json
import re
from pathlib import Path


def notebook(sha):
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError("An immutable source commit is required")

    def cell(kind, body):
        d = dict(
            cell_type=kind, metadata={}, source=body.strip().splitlines(keepends=True)
        )
        if kind == "code":
            d.update(execution_count=None, outputs=[])
        return d

    cells = [
        cell(
            "markdown",
            """# ELENDRIL V8-X7
Select two T4 GPUs and enable Internet. Attach the X6 FULL ZIP for the four horizon extensions. Attach all previous saved X7 output volumes on later sessions. `RUN_FULL = True` by default: Run All qualifies the environment and launches the registered campaign automatically (set `RUN_FULL = False` for preflight-only checks). Outputs appear under x7-volume. Save the entire volume as a Kaggle notebook version. The analysis ZIP contains reports; the adjacent checkpoint folders are needed to resume.""",
        ),
        cell(
            "code",
            f"""import os, subprocess, sys, tempfile
from pathlib import Path
RUN_FULL = True
SOURCE = '{sha}'
REPO = Path(tempfile.gettempdir()) / 'elendril-x7' / SOURCE
OUT = Path('/kaggle/working/x7-volume')
OUT.mkdir(parents=True, exist_ok=True)
REPO.mkdir(parents=True, exist_ok=True)
def run(*args):
    subprocess.run(args, cwd=REPO, check=True)
if not (REPO/'.git').exists():
    run('git','init','-q')
if subprocess.run(['git','cat-file','-e',SOURCE+'^{{commit}}'],cwd=REPO,capture_output=True).returncode:
    run('git','fetch','--depth=1','https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI.git',SOURCE)
run('git','checkout','--detach',SOURCE)
assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()==SOURCE
run('git','diff','--exit-code',SOURCE)
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONHASHSEED='0',CUBLAS_WORKSPACE_CONFIG=':4096:8')
print('Source verified',SOURCE)""",
        ),
        cell(
            "code",
            """import torch
assert sys.version_info >= (3,11), "This source needs Python 3.11 or later for streaming archive verification."
n_gpus = torch.cuda.device_count()
print(torch.__version__, [torch.cuda.get_device_name(i) for i in range(n_gpus)])
if RUN_FULL and n_gpus == 0:
    raise RuntimeError("No CUDA GPU detected (cuda_device_count=0). In Kaggle Settings -> Accelerator, select 'GPU T4 x2' before running with RUN_FULL=True.")
for cmd in ('doctor','calibrate','shield'):
    run(sys.executable,'-m','anra_v5.palantiri',cmd)
suites = sorted(str(p.relative_to(REPO)) for p in (REPO/'tests').glob('test_x7_*.py'))
run(sys.executable,'-m','pytest','-q',*suites)
run(sys.executable,'-m','experiments.x7.canary')
run(sys.executable,'-m','experiments.x7.acceptance',str(OUT/'CPU_WORKERS.json'))
if n_gpus >= 1:
    run(sys.executable,'-m','experiments.x7.admission',str(OUT))
else:
    run(sys.executable,'-m','experiments.x7.admission',str(OUT),'--allow-cpu-skip')
    print('CPU PREFLIGHT PASSED. GPU admission skipped because cuda_device_count=0. In Kaggle Settings -> Accelerator, select GPU T4 x2 and set RUN_FULL=True to run the campaign.')""",
        ),
        cell(
            "code",
            """if RUN_FULL:
    run(sys.executable,'-m','experiments.x7.campaign','--full','--output',str(OUT),'--minutes','285')
else:
    print('PREFLIGHT ONLY. No research jobs launched. Set RUN_FULL=True to authorize the campaign.')
print('Saved outputs:',OUT)""",
        ),
    ]
    return dict(
        cells=cells,
        metadata=dict(
            kernelspec=dict(display_name="Python 3", language="python", name="python3"),
            language_info=dict(name="python"),
        ),
        nbformat=4,
        nbformat_minor=4,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("sha")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    path = Path("notebooks/ELENDRIL_V8_X7_KAGGLE_T4X2.ipynb")
    data = json.dumps(notebook(args.sha), indent=1) + "\n"
    if args.check:
        if path.read_text(encoding="utf8") != data:
            raise SystemExit("Notebook/source mismatch")
        for c in notebook(args.sha)["cells"]:
            if c["cell_type"] == "code":
                compile("".join(c["source"]), str(path), "exec")
        print("match=true")
    else:
        path.write_text(data, encoding="utf8")
