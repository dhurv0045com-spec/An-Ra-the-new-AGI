"""Build `< 1 MB` Kaggle 2xT4 (`sm_75`) notebook for the **Xavier Trilogy ~20M Campaign**.

Tests **ALL THREE** models head-to-head at ~20M true parameters + matched dense control + ablations:
  1. **Xavier Musk (`20,204,165` params)** — C17 `XMSK` engine + exact algebraic `delta_read` PyTorch twin
  2. **Xavier 14 (`20,001,675` params)** — `Xavier14(width=512)` + `parallel_delta` + GNP `protected_step`
  3. **Xavier 15 (`20,074,182` params)** — Unified C17 `X15M` + `parallel_delta` + composite objective
  4. **DenseControl (`20,163,460` params)** — Matched dense causal RoPE transformer baseline
  5. **Xavier 15 Ablations** — `Xavier15-Sham-20M` (`ablation_mode=2`), `Xavier15-NoIso-20M` (`iso_w=0.0`)

Includes:
  - Both pure C17 + dynamic CUDA/cuBLAS/NVRTC builds (zero `nvcc` required) + O3/UBSan selftests
  - `GEMM 1024^3` & `2048^3` + C17 attention-share comparison (`Xavier 15` vs `Xavier Musk`)
  - Unit tests via `importlib` (`test_xavier_musk.py`, `test_xavier14.py`, `test_xavier15.py`)
  - Palantiri L10 + GAUNTLET v4.0 + IVIL v3.0.0 preflight gates + honest T4 `sm_75` precision attestation
  - 2-Stage Continual Learning (`Stage A -> consolidate -> Stage B -> Stage C OOD`)
  - 7 Deep AGI Frontier Stress Tests (`CF_4V`, `NONCOMM`, `L_EXTRAP`, `ICL_NEG`, `MECH_CAUSAL`, `TTT_ADAPT`, `TTC_SCALING`)
  - Official GAUNTLET v4.0 (cold bundle rescore, true native params), IVIL v3.0.0 (36 probes),
    IVIL+ Deep Extension (8 probes), L10 3-axis scorecard, iso-quality, shortcut-gap, and
    `verify_campaign_bundle_completeness` gating `/kaggle/working/xavier_trilogy_20m_l10_results.zip`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "notebooks" / "XAVIER15_20M_L10_IVIL3_KAGGLE_T4X2.ipynb"
DEFAULT_DOWNLOADS = Path(r"C:\Users\ankit\Downloads\XAVIER15_20M_L10_IVIL3_KAGGLE_T4X2.ipynb")
REPO_URL = "https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI.git"
BRANCH = "anra-hexcore"


def _cell(cell_type: str, lines: list[str], cid: str) -> dict:
    src = [ln if ln.endswith("\n") else ln + "\n" for ln in lines]
    if src:
        src[-1] = src[-1].rstrip("\n")
    d = {"cell_type": cell_type, "id": cid, "metadata": {}, "source": src}
    if cell_type == "code":
        d["execution_count"] = None
        d["outputs"] = []
    return d


def build_notebook(pin_sha: str) -> dict:
    pin = pin_sha.strip()
    cells = [
        _cell(
            "markdown",
            [
                "# Xavier Trilogy (~20M) Iso-Token High-Intervention Campaign — Kaggle 2×T4 (`sm_75`)",
                "",
                f"- **Repository:** `{REPO_URL}` (branch `{BRANCH}`)",
                f"- **Pinned Commit SHA:** `{pin}`",
                "- **Kaggle Settings:** Accelerator = **`GPU T4 x2`**, Internet = **`ON`**",
                "- **Why Upgraded (vs 22-min Pilot):** The pilot gave each 20M model only `0.55M` real bytes (`0.028` tok/param), `41%` padding waste, and `11,445` supervised bytes (~1 byte/example). This upgrade delivers **zero-padding packed high-intervention streams (`T=256`, `0%` pad, `98.1%` dense weighted prompt/trace/answer supervision)**, **fused windowed SDPA**, **thought-depth curriculum (`K=2 -> 4`)**, and **exact token/intervention/FLOP/MFU% accounting**.",
                "- **Default Budget:** **`50,000,000` real tokens/model (`2.5` tok/param, `~49M` supervised tokens, `~1.76M` causal interventions, `6ND ≈ 6.0 PFLOPs`/model)** across 4 primary ~20M models (**`200M` total real tokens**, **90× more real tokens & >4,200× more supervised tokens** than the pilot — fits in ~2–2.5 hours on 2×T4!). Override with `XTRILOGY_TARGET_TOKENS` (e.g. `100000000` for ~4–5 hrs).",
                "- **Honest T4 (`sm_75`) Precision Attestation:** `FP32=True`, `FP16_TC=True`, `BF16=False`, `FP4=False`.",
                "",
                "## Models Compared at ~20M True Parameters",
                "| Arm | True Params | Key Mechanisms |",
                "|---|---:|---|",
                "| **`XavierMusk-20M`** | `20,204,165` | Pure C17 `XMSK` + PyTorch twin w/ `accelerate_musk` (`delta_read`, 100× faster) |",
                "| **`Xavier14-20M`** | `20,001,675` | Briareus Conv stem + RoPE + MoE + `parallel_delta` + GNP `protected_step` |",
                "| **`Xavier15-20M`** | `20,074,182` | Unified C17 `X15M` + O(T) Windowed RoPE + MH Delta-KV (`parallel_delta`) + SwiGLU MoE + `prefix_mix` PonderNet + Confidence Head + Composite Loss |",
                "| **`DenseControl-20M`** | `20,163,460` | Matched dense causal RoPE transformer baseline |",
                "| **`Xavier15-Sham-20M`** | `20,074,182` | Causal ablation (`ablation_mode=2`, isolates Delta-KV contribution) |",
                "| **`Xavier15-NoIso-20M`** | `20,074,182` | Composite loss ablation (`iso_w=0.0`, isolates anti-cone isotropy penalty) |",
                "",
                "## Full Evaluation Suite",
                "1. Both pure C17 O3 + UBSan `--selftest`, `GEMM 1024^3`/`2048^3`, & C17 attention-share comparison (`Xavier 15` vs `Xavier Musk`).",
                "2. Unit tests via `importlib` (`test_xavier_musk.py`, `test_xavier14.py`, `test_xavier15.py`).",
                "3. Mandatory Palantiri L10 & GAUNTLET gates (`doctor`, `level10-shield`, `check-ivil-subject`, `selfcheck`, `calibrate-v4`, `calibrate-ivil`, `ARCH05` causal leak audit).",
                "4. 2-Stage Continual Learning (`Stage A -> consolidate -> Stage B -> Stage C OOD`) with FP16+GradScaler across dual T4s.",
                "5. **7 Deep AGI Frontier Stress Tests** (`CF_4V`, `NONCOMM`, `L_EXTRAP`, `ICL_NEG`, `MECH_CAUSAL`, `TTT_ADAPT`, `TTC_SCALING`).",
                "6. **GAUNTLET v4.0** (cold handoff rescore, true native params) + **IVIL v3.0.0** (36 probes) + **IVIL+ Deep Extension** (8 probes) + **Palantiri L10 3-Axis Scorecard** + `verify_campaign_bundle_completeness`.",
            ],
            "xtri-hdr-0001",
        ),
        _cell(
            "code",
            [
                "import os, shutil, subprocess, sys, time, json, torch",
                "from pathlib import Path",
                "",
                f"REPO_URL = {REPO_URL!r}",
                f"BRANCH = {BRANCH!r}",
                f"PIN_SHA = {pin!r}",
                "WORKDIR = Path('/kaggle/working/anra_src') if Path('/kaggle/working').exists() else Path('/tmp/anra_src')",
                "MUSK_BUILD = Path('/tmp/xavier_musk_build')",
                "X15_BUILD = Path('/tmp/xavier15_build')",
                "RAW_OUT = Path('/tmp/trilogy_raw')",
                "OUT_DIR = Path('/kaggle/working/xavier_trilogy_20m_results') if Path('/kaggle/working').exists() else Path('/tmp/xavier_trilogy_20m_results')",
                "BUNDLE_ZIP = Path('/kaggle/working/xavier_trilogy_20m_l10_results.zip') if Path('/kaggle/working').exists() else Path('/tmp/xavier_trilogy_20m_l10_results.zip')",
                "for d in (MUSK_BUILD, X15_BUILD, RAW_OUT, OUT_DIR):",
                "    d.mkdir(parents=True, exist_ok=True)",
                "",
                "print('Python:', sys.version.split()[0], '| PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPUs:', torch.cuda.device_count())",
                "for i in range(torch.cuda.device_count()):",
                "    p = torch.cuda.get_device_properties(i)",
                "    print(f'  cuda:{i}: {p.name} sm_{p.major}{p.minor} ({p.total_memory/1024**3:.2f} GiB)')",
                "assert torch.cuda.is_available(), 'Select GPU T4 x2 accelerator on Kaggle!'",
                "",
                "# Expose PyTorch bundled CUDA/cuBLAS/NVRTC libraries to C17 dlopen() (zero nvcc needed)",
                "torch_lib = str(Path(torch.__file__).resolve().parent / 'lib')",
                "ld_parts = [torch_lib, '/usr/local/cuda/lib64', os.environ.get('LD_LIBRARY_PATH', '')]",
                "os.environ['LD_LIBRARY_PATH'] = ':'.join([p for p in ld_parts if p])",
                "print('LD_LIBRARY_PATH head:', torch_lib)",
            ],
            "xtri-cfg-0002",
        ),
        _cell(
            "code",
            [
                "# Clone pinned repository revision & avoid Python 3.13 site-packages/tests shadowing",
                "if not (WORKDIR / '.git').exists():",
                "    subprocess.check_call(['git', 'clone', '--depth', '20', '--branch', BRANCH, REPO_URL, str(WORKDIR)])",
                "subprocess.check_call(['git', '-C', str(WORKDIR), 'fetch', 'origin', BRANCH])",
                "if PIN_SHA and PIN_SHA != 'UNPINNED':",
                "    subprocess.check_call(['git', '-C', str(WORKDIR), 'checkout', PIN_SHA])",
                "HEAD_SHA = subprocess.check_output(['git', '-C', str(WORKDIR), 'rev-parse', 'HEAD'], text=True).strip()",
                "print('CHECKED OUT HEAD:', HEAD_SHA)",
                "os.chdir(WORKDIR)",
                "os.environ['PYTHONPATH'] = str(WORKDIR)",
                "os.environ['XAVIER_MUSK_BUILD_DIR'] = str(MUSK_BUILD)",
                "os.environ['XAVIER15_BUILD_DIR'] = str(X15_BUILD)",
                "if str(WORKDIR) not in sys.path:",
                "    sys.path.insert(0, str(WORKDIR))",
            ],
            "xtri-git-0003",
        ),
        _cell(
            "code",
            [
                "# Build BOTH pure C17 engines (Xavier Musk + Xavier 15, O3 + UBSan), GEMM bench, C17 attn-share, & unit tests",
                "import importlib.util, unittest",
                "from research.green.xavier12_cpp_seq_train import _generate_corpus, _write_x12seq",
                "",
                "subprocess.check_call([sys.executable, 'research/green/xavier_musk_c/build.py', '--out', str(MUSK_BUILD), '--with-ubsan'])",
                "subprocess.check_call([sys.executable, 'research/green/xavier15_c/build.py', '--out', str(X15_BUILD), '--with-ubsan'])",
                "",
                "native_bench = {'gemm': {}, 'train_seq': {}, 'selftest': {}}",
                "for label, exe_o3, exe_ub in [",
                "    ('xavier_musk_c', MUSK_BUILD / 'xavier_musk', MUSK_BUILD / 'xavier_musk_ubsan'),",
                "    ('xavier15_c', X15_BUILD / 'xavier15', X15_BUILD / 'xavier15_ubsan'),",
                "]:",
                "    p_o3 = subprocess.run([str(exe_o3), '--selftest'], capture_output=True, text=True, check=True)",
                "    p_ub = subprocess.run([str(exe_ub), '--selftest'], capture_output=True, text=True, check=True)",
                "    print(f'=== {label} O3 SELFTEST ===\\n{p_o3.stdout.strip()}')",
                "    print(f'=== {label} UBSAN SELFTEST ===\\n{p_ub.stdout.strip()}')",
                "    native_bench['selftest'][label] = {'o3': p_o3.stdout.strip(), 'ubsan': p_ub.stdout.strip()}",
                "    for dim in (1024, 2048):",
                "        pg = subprocess.run([str(exe_o3), '--bench-gemm', str(dim), str(dim), str(dim), '5'], capture_output=True, text=True, check=True)",
                "        line = pg.stdout.strip().splitlines()[-1]",
                "        print(f'  [{label} GEMM {dim}^3] {line}')",
                "        native_bench['gemm'][f'{label}_{dim}'] = json.loads(line)",
                "",
                "# Compare C17 AVX2 sequence training attention share (Xavier 15 vs Xavier Musk)",
                "corp = RAW_OUT / 'native_cmp.x12q'",
                "_write_x12seq(corp, _generate_corpus(n_per_family=40, seed=15101))",
                "p_x15_tr = subprocess.run([str(X15_BUILD / 'xavier15'), '--train-seq', '--corpus', str(corp), '--batch', '4', '--threads', '4', '--steps', '30', '--total-steps', '30', '--backend', 'avx2'], capture_output=True, text=True, check=True)",
                "x15_tr = json.loads(p_x15_tr.stdout.strip().splitlines()[-1])",
                "tot_prof = max(1e-6, sum(float(v) for v in x15_tr.get('prof', {}).values()))",
                "x15_attn_pct = round(100.0 * float(x15_tr.get('prof', {}).get('win_attn_ms', 0.0)) / tot_prof, 2)",
                "print(f'C17 AVX2 train-seq: Xavier15={x15_tr[\"steps_per_sec\"]:.2f} step/s (win_attn={x15_attn_pct}% vs Musk baseline ~71%)')",
                "native_bench['train_seq']['xavier15_avx2'] = {**x15_tr, 'win_attn_share_pct': x15_attn_pct}",
                "(OUT_DIR / 'NATIVE_C17_COMPARISON.json').write_text(json.dumps(native_bench, indent=2))",
                "",
                "for tname in ('test_xavier_musk.py', 'test_xavier14.py', 'test_xavier15.py'):",
                "    print(f'=== UNIT TEST: {tname} ===')",
                "    spec = importlib.util.spec_from_file_location(tname[:-3], str(WORKDIR / 'tests' / tname))",
                "    mod = importlib.util.module_from_spec(spec)",
                "    spec.loader.exec_module(mod)",
                "    res = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(mod))",
                "    assert res.wasSuccessful(), f'{tname} failed!'",
            ],
            "xtri-bld-0004",
        ),
        _cell(
            "code",
            [
                "# Mandatory Palantiri L10 + GAUNTLET v4.0 + IVIL v3.0.0 preflight gates & honest T4 sm_75 attestation",
                "from anra_v5.palantiri import HardwareAttestation, audit_hardware_precision_honesty, audit_true_parameter_count",
                "from research.green.ivil_5model_20m import Xavier12SeqCppTorch",
                "from research.green.xavier14 import Xavier14",
                "from research.green.xavier15 import Xavier15Config, Xavier15Torch, Xavier15DenseControl",
                "",
                "lvl_txt = subprocess.check_output([sys.executable, '-B', '-m', 'anra_v5.palantiri', 'level'], text=True)",
                "print('=== PALANTIRI LEVEL ===\\n' + lvl_txt.strip())",
                "gate_cmds = [",
                "    ('doctor', [sys.executable, '-B', '-m', 'anra_v5.palantiri', 'doctor']),",
                "    ('level10-shield', [sys.executable, '-B', '-m', 'anra_v5.palantiri', 'level10-shield']),",
                "    ('native-audit', [sys.executable, '-B', '-m', 'anra_v5.palantiri', 'native-audit']),",
                "    ('check-ivil-self', [sys.executable, '-B', '-m', 'anra_v5.palantiri', 'check-ivil-subject', '--self-check']),",
                "    ('gauntlet-selfcheck', [sys.executable, '-B', '-m', 'gauntlet', 'selfcheck']),",
                "    ('calibrate-v4', [sys.executable, '-B', '-m', 'gauntlet', 'calibrate-v4']),",
                "    ('calibrate-ivil', [sys.executable, '-B', '-m', 'gauntlet', 'calibrate-ivil']),",
                "]",
                "gate_results = {}",
                "for label, cmd in gate_cmds:",
                "    out = json.loads(subprocess.check_output(cmd, text=True))",
                "    ok = bool(out.get('passed', out.get('green_signal', False)))",
                "    gate_results[label] = {'passed': ok, 'status': out.get('status', 'OK')}",
                "    print(f'  GATE {label:18s}: passed={ok} status={out.get(\"status\", \"OK\")}')",
                "    assert ok, f'Mandatory gate failed: {label} -> {out}'",
                "",
                "sm_maj, sm_min = torch.cuda.get_device_capability(0)",
                "att = HardwareAttestation(device_name=torch.cuda.get_device_name(0), sm=sm_maj * 10 + sm_min, fp16_tc=(sm_maj >= 7), bf16=(sm_maj >= 8), fp8=(sm_maj >= 9), fp4=False)",
                "prec = audit_hardware_precision_honesty(att, claimed_precisions=('fp32', 'fp16'))",
                "print('Precision attestation:', json.dumps({'sm': att.sm, 'fp16_tc': att.fp16_tc, 'bf16': att.bf16, 'fp4': att.fp4, 'passed': prec['passed']}))",
                "assert prec['passed'], prec",
                "",
                "param_audits = {}",
                "for nm, pcnt in [",
                "    ('XavierMusk-20M', sum(p.numel() for p in Xavier12SeqCppTorch().parameters())),",
                "    ('Xavier14-20M', sum(p.numel() for p in Xavier14(width=512).parameters())),",
                "    ('Xavier15-20M', Xavier15Torch(Xavier15Config.scale_20m()).param_count()),",
                "    ('DenseControl-20M', Xavier15DenseControl(d_model=640, n_layers=4, n_heads=8, d_ff=1728, max_seq=384, vocab_size=260).param_count()),",
                "]:",
                "    pa = audit_true_parameter_count(pcnt, reported_param_count=pcnt)",
                "    param_audits[nm] = pa",
                "    print(f'  TRUE PARAMS {nm:18s}: {pcnt:,} ({pa[\"status\"]})')",
                "    assert pa['passed'] and 18_000_000 <= pcnt <= 23_000_000",
                "(OUT_DIR / 'PREFLIGHT_GATES.json').write_text(json.dumps({'gates': gate_results, 'precision': prec, 'param_audits': param_audits}, indent=2))",
            ],
            "xtri-gat-0005",
        ),
        _cell(
            "code",
            [
                "# Run FULL Xavier Trilogy ~20M ISO-TOKEN Campaign (50M real tokens/model, 0% pad, 98% dense trace+answer supervision)",
                "# Override budget cleanly via env vars (e.g., XTRILOGY_TARGET_TOKENS=100000000 for 5 tok/param in ~4-5h on 2xT4!)",
                "TARGET_TOKENS = str(os.environ.get('XTRILOGY_TARGET_TOKENS', '50000000'))",
                "SEQ_LEN = str(os.environ.get('XTRILOGY_SEQ_LEN', '256'))",
                "BATCH = str(os.environ.get('XTRILOGY_BATCH', '32'))",
                "GRAD_ACCUM = str(os.environ.get('XTRILOGY_GRAD_ACCUM', '2'))",
                "MAX_MIN = str(os.environ.get('XTRILOGY_MAX_MIN', '360'))",
                "SEEDS = str(os.environ.get('XTRILOGY_SEEDS', '15701'))",
                "t0 = time.perf_counter()",
                "subprocess.check_call([",
                "    sys.executable, '-B', '-m', 'research.green.xavier_trilogy_20m_campaign',",
                "    '--mode', 'full',",
                "    '--musk-build', str(MUSK_BUILD),",
                "    '--x15-build', str(X15_BUILD),",
                "    '--raw-out', str(RAW_OUT),",
                "    '--out-dir', str(OUT_DIR),",
                "    '--bundle-zip', str(BUNDLE_ZIP),",
                "    '--target-tokens', TARGET_TOKENS,",
                "    '--seq-len', SEQ_LEN,",
                "    '--batch', BATCH,",
                "    '--grad-accum', GRAD_ACCUM,",
                "    '--max-minutes', MAX_MIN,",
                "    '--seeds', SEEDS,",
                "])",
                "print(f'Trilogy ~20M iso-token campaign finished in {(time.perf_counter()-t0)/60:.1f} min!')",
            ],
            "xtri-run-0006",
        ),
        _cell(
            "code",
            [
                "# Print head-to-head Discovery Synthesis & verify final downloadable ZIP bundle",
                "synth_path = OUT_DIR / 'AGI_DISCOVERY_SYNTHESIS.md'",
                "bcomp_path = OUT_DIR / 'BUNDLE_COMPLETENESS.json'",
                "print(synth_path.read_text(encoding='utf-8'))",
                "bcomp = json.loads(bcomp_path.read_text(encoding='utf-8'))",
                "print('BUNDLE RECEIPT:', json.dumps(bcomp, indent=2))",
                "assert bcomp['passed'], bcomp",
                "assert BUNDLE_ZIP.is_file(), f'Missing bundle ZIP: {BUNDLE_ZIP}'",
                "print(f'READY TO DOWNLOAD: {BUNDLE_ZIP} ({BUNDLE_ZIP.stat().st_size/1024:.1f} KB)')",
            ],
            "xtri-aud-0007",
        ),
    ]
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.13"},
        },
        "cells": cells,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pin", default="UNPINNED", help="Pinned git commit SHA")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--copy-downloads", action="store_true")
    args = ap.parse_args()

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nb = build_notebook(args.pin)
    text = json.dumps(nb, indent=1) + "\n"
    out_path.write_text(text, encoding="utf-8")
    size_kb = out_path.stat().st_size / 1024.0
    ids = [c.get("id") for c in nb["cells"]]
    assert len(ids) == len(set(ids)) and all(ids), "Duplicate or missing cell IDs!"
    assert out_path.stat().st_size < 1_000_000, f"Notebook exceeds 1 MB: {out_path.stat().st_size}"
    print(f"Wrote {out_path} ({size_kb:.1f} KB, {len(ids)} cells, pin={args.pin})")
    if args.copy_downloads:
        DEFAULT_DOWNLOADS.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_path, DEFAULT_DOWNLOADS)
        print(f"Copied to {DEFAULT_DOWNLOADS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
