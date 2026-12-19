"""Replay repository reference suites in a temporary directory."""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _execute(script, cwd):
    p = subprocess.run([sys.executable, "-I", str(script)], cwd=cwd,
                       text=True, capture_output=True, timeout=180)
    if p.returncode:
        raise RuntimeError(f"{script.name} failed ({p.returncode}): {p.stderr[-3000:]} {p.stdout[-1000:]}")
    return p.stdout


def run():
    with tempfile.TemporaryDirectory(prefix="green_replay_") as td:
        temp = Path(td)
        cert = temp / "certificates"
        cert.mkdir()
        for p in (ROOT / "Magneto/certificates").glob("*.py"):
            shutil.copy2(p, cert / p.name)
        _execute(cert / "run_all_magneto_certificates.py", cert)
        c = json.loads((cert / "magneto_certificate_results.json").read_text(encoding="utf-8"))
        engines = {}
        for script, output in [
            ("mck4_reference_engine.py", "mck4_closed_loop_results.json"),
            ("mck4_v2_noisy_engine.py", "mck4_v2_noisy_results.json"),
        ]:
            target = temp / script
            shutil.copy2(ROOT / "Magneto/reference_kernel" / script, target)
            _execute(target, temp)
            engines[script] = json.loads((temp / output).read_text(encoding="utf-8"))
        src = ROOT / "research/avendi_five_problems"
        dest = temp / "avendi"
        dest.mkdir()
        for p in src.glob("p*/*"):
            if p.is_file() and (p.name.endswith("_per_case.jsonl") or
                               p.name.endswith("_arc_probe.jsonl") or
                               p.name.endswith("_summary.json")):
                out = dest / p.parent.name / p.name
                out.parent.mkdir(exist_ok=True)
                shutil.copy2(p, out)
        # The source audit hardcodes /app/applet/... as BASE. Redirect its
        # runtime global to the isolated copy without changing its checks.
        audit = dest / "independent_recompute_audit.py"
        shutil.copy2(src / audit.name, audit)
        wrapper = temp / "run_audit.py"
        wrapper.write_text(
            "import runpy, sys\n"
            "from pathlib import Path\n"
            "ns = runpy.run_path(sys.argv[1], run_name='isolated_audit')\n"
            "ns['main'].__globals__['BASE'] = Path(sys.argv[2])\n"
            "ns['main']()\n", encoding="utf-8")
        p = subprocess.run([sys.executable, "-I", str(wrapper), str(audit), str(dest)],
                           cwd=temp, text=True, capture_output=True, timeout=180)
        if p.returncode:
            raise RuntimeError(f"Avendi audit failed: {p.stderr[-3000:]}")
        a = json.loads((dest / "INDEPENDENT_RECOMPUTE_AUDIT.json").read_text(encoding="utf-8"))
        result = {"certificates": {k: c[k] for k in (
            "suites_passed", "suites_total", "theorems_verified", "theorems_total",
            "all_verified", "sha256_receipt")},
            "engines": engines, "avendi_saved_case_audit": a,
            "limits": ["Reference certificate and engine checks are finite synthetic checks.",
                       "Avendi replays saved per-case metric checks, not original model inference.",
                       "The Avendi hardcoded BASE is redirected to the temporary copy."]}
        json.dumps(result, allow_nan=False)
        return result
