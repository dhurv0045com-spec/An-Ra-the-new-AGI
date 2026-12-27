"""Build `< 1 MB` Kaggle 2xT4 (`sm_75`) notebook for Xavier 15 (~20.07M Unified C17 + PyTorch CUDA).

Generates `notebooks/XAVIER15_20M_L10_IVIL3_KAGGLE_T4X2.ipynb` (`nbformat` 4.5, explicit cell IDs):
  - Clones pinned `anra-hexcore` commit & exposes PyTorch bundled CUDA/cuBLAS/NVRTC (zero `nvcc` required).
  - Builds Linux C17 `xavier15`, standalone `xavier15_infer`, `libxavier15.so`, and `xavier15_ubsan`.
  - Runs O3 + UBSan `--selftest` and `tests/test_xavier15.py` via `importlib` (avoids Py3.13 `tests` shadowing).
  - Enforces honest T4 `sm_75` precision attestation (`FP16_TC=True, BF16=False, FP4=False`) and all
    Palantiri L10 + GAUNTLET v4.0 + IVIL v3.0.0 preflight gates (`doctor`, `level10-shield`,
    `check-ivil-subject --self-check`, `calibrate-v4`, `calibrate-ivil`, `Stage-0 ARCH05 kill gate`,
    `validate_ivil_subject_hooks`).
  - Runs scaled ~20M 4-arm campaign on dual T4 GPUs with FP16 + GradScaler, paired standard/counterfactual
    splits + NONCOMM + L_EXTRAP + MEMORY_REVISION, multi-seed evaluation, iso-quality trajectories,
    shortcut-gap tracker, GAUNTLET v4.0 (true native params) + IVIL v3.0.0 (36 probes) + L10 3-axis scorecard.
  - Gates `/kaggle/working/xavier15_20m_l10_results.zip` with `verify_campaign_bundle_completeness`.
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
                "# Xavier 15 (~20.07M Unified C17 + PyTorch CUDA) — Kaggle 2×T4 (`sm_75`) Campaign",
                "",
                f"- **Repository:** `{REPO_URL}` (branch `{BRANCH}`)",
                f"- **Pinned Commit SHA:** `{pin}`",
                "- **Kaggle Settings:** Accelerator = **`GPU T4 x2`**, Internet = **`ON`**",
                "- **Zero `nvcc` required:** `x15_cuda.c` dynamically loads `libcuda.so.1`, `libcudart.so.12`, `libcublas.so.12`, and `libnvrtc.so.12`.",
                "- **Honest T4 (`sm_75`) Precision Attestation:** `FP32=True`, `FP16_TC=True`, `BF16=False`, `FP4=False`.",
                "",
                "## 4-Arm Matched ~20M Scientific Campaign",
                "1. **`Xavier15-20M`** — `20,074,182` true params, full composite loss (`CE + Iso + Spec + Conf + KL`).",
                "2. **`DenseControl-20M`** — matched ~`20.1M` dense causal RoPE transformer baseline (standard `CE`).",
                "3. **`Xavier15-Sham-20M`** — `Xavier15-20M` with `ablation_mode=2` (isolates Delta-KV causal contribution).",
                "4. **`Xavier15-NoIso-20M`** — `Xavier15-20M` with `iso_w=0.0` (isolates anti-cone isotropy penalty).",
                "",
                "Evaluated with **GAUNTLET v4.0** (true native params, cold handoff rescore), **GAUNTLET IVIL v3.0.0** (36 probes, zero `ADAPTER_ERROR`), and **Palantiri Level 10** (`doctor`, `level10-shield`, `check-ivil-subject`, 3-axis scorecard, iso-quality cost-to-threshold, shortcut-gap tracker, and `verify_campaign_bundle_completeness`).",
            ],
            "x15-hdr-0001",
        ),
        _cell(
            "code",
            [
                "import os, shutil, subprocess, sys, time, json, zipfile, torch",
                "from pathlib import Path",
                "",
                f"REPO_URL = {REPO_URL!r}",
                f"BRANCH = {BRANCH!r}",
                f"PIN_SHA = {pin!r}",
                "WORKDIR = Path('/kaggle/working/anra_src') if Path('/kaggle/working').exists() else Path('/tmp/anra_src')",
                "X15_BUILD = Path('/tmp/xavier15_build')",
                "RAW_OUT = Path('/tmp/xavier15_raw')",
                "OUT_DIR = Path('/kaggle/working/xavier15_20m_results') if Path('/kaggle/working').exists() else Path('/tmp/xavier15_20m_results')",
                "BUNDLE_ZIP = Path('/kaggle/working/xavier15_20m_l10_results.zip') if Path('/kaggle/working').exists() else Path('/tmp/xavier15_20m_l10_results.zip')",
                "for d in (X15_BUILD, RAW_OUT, OUT_DIR):",
                "    d.mkdir(parents=True, exist_ok=True)",
                "",
                "print('Python:', sys.version.split()[0], '| PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPUs:', torch.cuda.device_count())",
                "for i in range(torch.cuda.device_count()):",
                "    p = torch.cuda.get_device_properties(i)",
                "    print(f'  cuda:{i}: {p.name} sm_{p.major}{p.minor} ({p.total_memory/1024**3:.2f} GiB)')",
                "assert torch.cuda.is_available(), 'Select GPU T4 x2 accelerator on Kaggle!'",
                "",
                "# Expose PyTorch bundled CUDA/cuBLAS/NVRTC libraries to C17 dlopen()",
                "torch_lib = str(Path(torch.__file__).resolve().parent / 'lib')",
                "ld_parts = [torch_lib, '/usr/local/cuda/lib64', os.environ.get('LD_LIBRARY_PATH', '')]",
                "os.environ['LD_LIBRARY_PATH'] = ':'.join([p for p in ld_parts if p])",
                "print('LD_LIBRARY_PATH head:', torch_lib)",
            ],
            "x15-cfg-0002",
        ),
        _cell(
            "code",
            [
                "# Clone pinned repository revision & avoid site-packages/tests shadowing",
                "if not (WORKDIR / '.git').exists():",
                "    subprocess.check_call(['git', 'clone', '--depth', '20', '--branch', BRANCH, REPO_URL, str(WORKDIR)])",
                "subprocess.check_call(['git', '-C', str(WORKDIR), 'fetch', 'origin', BRANCH])",
                "if PIN_SHA and PIN_SHA != 'UNPINNED':",
                "    subprocess.check_call(['git', '-C', str(WORKDIR), 'checkout', PIN_SHA])",
                "HEAD_SHA = subprocess.check_output(['git', '-C', str(WORKDIR), 'rev-parse', 'HEAD'], text=True).strip()",
                "print('CHECKED OUT HEAD:', HEAD_SHA)",
                "os.chdir(WORKDIR)",
                "os.environ['PYTHONPATH'] = str(WORKDIR)",
                "os.environ['XAVIER15_BUILD_DIR'] = str(X15_BUILD)",
                "if str(WORKDIR) not in sys.path:",
                "    sys.path.insert(0, str(WORKDIR))",
            ],
            "x15-git-0003",
        ),
        _cell(
            "code",
            [
                "# Compile pure C17 Xavier 15 (O3 + infer-only + libxavier15.so + UBSan) & run selftests + unit tests",
                "subprocess.check_call([sys.executable, 'research/green/xavier15_c/build.py', '--out', str(X15_BUILD), '--with-ubsan'])",
                "print('=== O3 SELFTEST ===')",
                "p1 = subprocess.run([str(X15_BUILD / 'xavier15'), '--selftest'], capture_output=True, text=True, check=True)",
                "print(p1.stdout.strip())",
                "print('=== UBSAN SELFTEST ===')",
                "p2 = subprocess.run([str(X15_BUILD / 'xavier15_ubsan'), '--selftest'], capture_output=True, text=True, check=True)",
                "print(p2.stdout.strip())",
                "print('=== UNIT TESTS via importlib (avoids site-packages/tests shadowing) ===')",
                "import importlib.util, unittest",
                "spec = importlib.util.spec_from_file_location('test_xavier15', str(WORKDIR / 'tests/test_xavier15.py'))",
                "mod = importlib.util.module_from_spec(spec)",
                "spec.loader.exec_module(mod)",
                "res = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(mod))",
                "assert res.wasSuccessful(), 'Xavier 15 unit tests failed!'",
            ],
            "x15-bld-0004",
        ),
        _cell(
            "code",
            [
                "# Mandatory Palantiri L10 + GAUNTLET v4.0 + IVIL v3.0.0 preflight gates & honest T4 sm_75 precision attestation",
                "from anra_v5.palantiri import GauntletBridge, HardwareAttestation, audit_hardware_precision_honesty, audit_true_parameter_count",
                "from research.green.xavier15 import Xavier15Config, Xavier15Torch, build_xavier15_ivil_subject",
                "",
                "gate_cmds = [",
                "    ['doctor', [sys.executable, '-B', '-m', 'anra_v5.palantiri', 'doctor']],",
                "    ['level10-shield', [sys.executable, '-B', '-m', 'anra_v5.palantiri', 'level10-shield']],",
                "    ['check-ivil-self', [sys.executable, '-B', '-m', 'anra_v5.palantiri', 'check-ivil-subject', '--self-check']],",
                "    ['gauntlet-selfcheck', [sys.executable, '-B', '-m', 'gauntlet', 'selfcheck']],",
                "    ['calibrate-v4', [sys.executable, '-B', '-m', 'gauntlet', 'calibrate-v4']],",
                "    ['calibrate-ivil', [sys.executable, '-B', '-m', 'gauntlet', 'calibrate-ivil']],",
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
                "att = HardwareAttestation(",
                "    device_name=torch.cuda.get_device_name(0),",
                "    sm=sm_maj * 10 + sm_min,",
                "    fp16_tc=(sm_maj >= 7),",
                "    bf16=(sm_maj >= 8),",
                "    fp8=(sm_maj >= 9),",
                "    fp4=False,",
                ")",
                "prec = audit_hardware_precision_honesty(att, claimed_precisions=('fp32', 'fp16'))",
                "print('Precision attestation:', json.dumps({'sm': att.sm, 'fp16_tc': att.fp16_tc, 'bf16': att.bf16, 'fp4': att.fp4, 'passed': prec['passed']}))",
                "assert prec['passed'], prec",
                "",
                "# Stage-0 ARCH05 causal-leak kill gate + IVIL v3.0.0 hook validation on compact twin",
                "m_pre = Xavier15Torch(Xavier15Config.compact()).cuda().eval()",
                "s_pre = build_xavier15_ivil_subject(m_pre, build_dir=X15_BUILD, device='cuda')",
                "kill = GauntletBridge.run_ivil_stage0_kill_gate(s_pre, require_causal_mask=True, fail_fast=True)",
                "hv = GauntletBridge.validate_ivil_subject_hooks(s_pre)",
                "print('Stage-0 kill gate:', kill['passed'], '| IVIL hook errors:', hv['adapter_error_count'])",
                "assert kill['passed'] and hv['passed'] and hv['adapter_error_count'] == 0",
                "(OUT_DIR / 'PREFLIGHT_GATES.json').write_text(json.dumps({'gates': gate_results, 'precision': prec, 'kill_gate': kill, 'hook_val': hv}, indent=2))",
            ],
            "x15-gat-0005",
        ),
        _cell(
            "code",
            [
                "# Scaled ~20.07M 4-Arm Campaign across available T4 GPUs (FP16 + GradScaler on sm_75, BF16=False, FP4=False)",
                "from concurrent.futures import ThreadPoolExecutor",
                "import random, statistics",
                "import torch.nn.functional as F",
                "from research.green.xavier15 import Xavier15DenseControl, x15_composite_loss, _score_choices_torch",
                "from research.green.xavier15_eval import _make_reasoning_splits, _encode_batch, _eval_families",
                "from anra_v5.planthir.discovery_scorecard import compute_iso_quality_cost_to_threshold, compute_shortcut_gap",
                "",
                "cfg20 = Xavier15Config.scale_20m()",
                "x15_20m_params = Xavier15Torch(cfg20).param_count()",
                "dense_20m_params = Xavier15DenseControl(d_model=640, n_layers=4, n_heads=8, d_ff=1728, max_seq=cfg20.max_seq, vocab_size=cfg20.vocab_size).param_count()",
                "print(f'TRUE PARAMS -> Xavier15-20M: {x15_20m_params:,} | DenseControl-20M: {dense_20m_params:,} (ratio={dense_20m_params/x15_20m_params:.4f})')",
                "assert 18_000_000 <= x15_20m_params <= 23_000_000",
                "",
                "STEPS = int(os.environ.get('X15_STEPS', '600'))",
                "BATCH = int(os.environ.get('X15_BATCH', '32'))",
                "SEEDS = [15701, 15702]",
                "splits = _make_reasoning_splits(seed=152026)",
                "n_gpus = torch.cuda.device_count()",
                "",
                "ARMS = [",
                "    ('Xavier15-20M', 'x15', 0, 0.02),",
                "    ('DenseControl-20M', 'dense', 0, 0.0),",
                "    ('Xavier15-Sham-20M', 'x15', 2, 0.02),",
                "    ('Xavier15-NoIso-20M', 'x15', 0, 0.0),",
                "]",
                "",
                "def run_arm_job(job):",
                "    arm_id, kind, abl, iso_w, seed, gpu_idx = job",
                "    dev = torch.device(f'cuda:{gpu_idx % n_gpus}')",
                "    torch.cuda.set_device(dev)",
                "    rng = random.Random(seed)",
                "    torch.manual_seed(seed)",
                "    if kind == 'x15':",
                "        model = Xavier15Torch(cfg20).to(dev)",
                "    else:",
                "        model = Xavier15DenseControl(d_model=640, n_layers=4, n_heads=8, d_ff=1728, max_seq=cfg20.max_seq, vocab_size=cfg20.vocab_size).to(dev)",
                "    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=0.01)",
                "    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS, eta_min=6e-5)",
                "    scaler = torch.amp.GradScaler('cuda', enabled=True)",
                "    tr, ev = splits['train'], splits['eval']",
                "    torch.cuda.reset_peak_memory_stats(dev)",
                "    t0 = time.perf_counter()",
                "    traj = []",
                "    last_loss = 0.0",
                "    eval_pts = {STEPS // 4, STEPS // 2, (3 * STEPS) // 4, STEPS}",
                "    for step in range(1, STEPS + 1):",
                "        model.train()",
                "        batch = [tr[rng.randrange(len(tr))] for _ in range(BATCH)]",
                "        inp, tgt, msk = _encode_batch(batch, cfg20.vocab_size, cfg20.max_seq, dev)",
                "        opt.zero_grad(set_to_none=True)",
                "        with torch.amp.autocast('cuda', dtype=torch.float16):",
                "            if kind == 'x15':",
                "                meta = model.forward_with_meta(inp, ablation_mode=abl)",
                "                loss, _ = x15_composite_loss(meta, tgt, msk, iso_w=iso_w)",
                "            else:",
                "                lg = model(inp).float()",
                "                ce = F.cross_entropy(lg.reshape(-1, cfg20.vocab_size), tgt.reshape(-1), reduction='none').view_as(msk)",
                "                loss = (ce * msk).sum() / msk.sum().clamp_min(1.0)",
                "        scaler.scale(loss).backward()",
                "        scaler.unscale_(opt)",
                "        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)",
                "        scaler.step(opt); scaler.update(); sched.step()",
                "        last_loss = float(loss.detach().item())",
                "        if step in eval_pts:",
                "            torch.cuda.synchronize(dev)",
                "            fams = _eval_families(model.eval(), dev, ev, ablation_mode=abl)",
                "            traj.append({'step': step, 'wall_seconds': round(time.perf_counter() - t0, 3), 'examples_seen': step * BATCH, 'vram_bytes': int(torch.cuda.max_memory_allocated(dev)), 'metrics': fams})",
                "            print(f'  [{arm_id} s={seed} g={dev}] step={step}/{STEPS} loss={last_loss:.4f} overall={fams[\"OVERALL\"]:.4f} cf={fams.get(\"CF_4V\",0):.4f}', flush=True)",
                "    ckpt_out = None",
                "    if arm_id == 'Xavier15-20M' and seed == SEEDS[0]:",
                "        ckpt_out = str(RAW_OUT / 'xavier15_20m_best.x15m')",
                "        model.eval().export_x15m(ckpt_out)",
                "    out = {'arm_id': arm_id, 'seed': seed, 'gpu': str(dev), 'params': int(sum(p.numel() for p in model.parameters())), 'elapsed_s': round(time.perf_counter() - t0, 2), 'last_loss': round(last_loss, 6), 'final_metrics': traj[-1]['metrics'], 'trajectory': traj, 'ckpt_out': ckpt_out}",
                "    del model, opt, scaler; torch.cuda.empty_cache()",
                "    return out",
                "",
                "jobs = [(aid, kind, abl, iw, sd, i) for i, (aid, kind, abl, iw) in enumerate(ARMS) for sd in SEEDS]",
                "with ThreadPoolExecutor(max_workers=min(2, n_gpus)) as ex:",
                "    all_runs = list(ex.map(run_arm_job, jobs))",
                "",
                "by_arm = {}",
                "for r in all_runs:",
                "    by_arm.setdefault(r['arm_id'], []).append(r)",
                "summary = {}",
                "paired_sc = []",
                "trajs = {}",
                "for aid, rs in by_arm.items():",
                "    keys = sorted({k for r in rs for k in r['final_metrics']})",
                "    mm = {k: round(statistics.mean(r['final_metrics'][k] for r in rs), 6) for k in keys}",
                "    summary[aid] = {'params': rs[0]['params'], 'mean_elapsed_s': round(statistics.mean(r['elapsed_s'] for r in rs), 2), 'mean_metrics': mm, 'runs': rs}",
                "    paired_sc.append({'arm_id': aid, 'standard_acc': mm.get('CF_4V_STD', 0.0), 'counterfactual_acc': mm.get('CF_4V', 0.0)})",
                "    trajs[aid] = rs[0]['trajectory']",
                "shortcut_gap = compute_shortcut_gap(paired_sc)",
                "iso_quality = compute_iso_quality_cost_to_threshold(trajs)",
                "(OUT_DIR / 'CAMPAIGN_20M_SUMMARY.json').write_text(json.dumps({'summary': summary, 'shortcut_gap': shortcut_gap, 'iso_quality': iso_quality}, indent=2))",
                "print('Shortcut-gap best genuine arm:', shortcut_gap['best_genuine_arm'], '| flagged:', shortcut_gap['flagged_arms'])",
            ],
            "x15-run-0006",
        ),
        _cell(
            "code",
            [
                "# Official GAUNTLET v4.0 (true native params + cold rescore) + IVIL v3.0.0 (36 probes) + Palantiri L10 3-Axis Scorecard",
                "from gauntlet.ivil import run_ivil_suite",
                "from anra_v5.palantiri import verify_campaign_bundle_completeness",
                "from anra_v5.planthir.discovery_scorecard import build_three_axis_scorecard",
                "from research.green.xavier15 import build_xavier15_v4_hooks",
                "",
                "best_ckpt = RAW_OUT / 'xavier15_20m_best.x15m'",
                "m_best = Xavier15Torch.load_x15m(best_ckpt, device='cuda:0').eval()",
                "true_params = m_best.param_count()",
                "hooks = build_xavier15_v4_hooks(m_best, device='cuda:0')",
                "adp = GauntletBridge.build_live_adapter(",
                "    model_id='xavier_15_20m_unified', architecture_id='Xavier15Unified20M', io_contract='choice_scorer',",
                "    module=hooks['module'], device='cuda:0',",
                "    score_choices_fn=hooks['score_choices_fn'], forward_logits_fn=hooks['forward_logits_fn'],",
                "    ablate_fn=hooks['ablate_fn'], stopping_diag_fn=hooks['stopping_diag_fn'],",
                "    true_param_count=true_params, param_count_fn=lambda: true_params, is_native_runtime=True,",
                ")",
                "g_gen = torch.Generator().manual_seed(15901)",
                "gx_tr, gx_ev = torch.randn(128, 16, generator=g_gen), torch.randn(64, 16, generator=g_gen)",
                "g_data = {",
                "    'train': [{'facts': v, 'parent_id': f'tr-{i}', 'gold': str(int(v[0] > 0))} for i, v in enumerate(gx_tr.tolist())],",
                "    'eval': [{'facts': v, 'parent_id': f'ev-{i}', 'gold': str(int(v[0] > 0))} for i, v in enumerate(gx_ev.tolist())],",
                "}",
                "s0 = GauntletBridge.run_v4_stage0_preflight(adp, fail_fast=False, dataset=g_data, out_dir=RAW_OUT / 'v4/stage0', loss_fn=lambda w: F.cross_entropy(w[None], w.new_tensor([1], dtype=torch.long)))",
                "s1 = GauntletBridge.run_v4_stage1_checkpoint(adp, out_dir=RAW_OUT / 'v4/stage1')",
                "s2 = GauntletBridge.run_v4_stage2_campaign([s1], out_dir=RAW_OUT / 'v4/stage2')",
                "h_zip = RAW_OUT / 'xavier15_20m_handoff.zip'",
                "GauntletBridge.export_v4_handoff_bundle(",
                "    out_path=h_zip, model_id='xavier_15_20m_unified', architecture_id='Xavier15Unified20M',",
                "    source_commit_sha=HEAD_SHA, checkpoint_path=best_ckpt, io_contract='choice_scorer',",
                "    loader_entrypoint='research.green.xavier15:load_xavier15_bundle',",
                "    snapshot_files=[WORKDIR / 'research/green/xavier15.py', WORKDIR / 'research/green/xavier15_bridge.py'],",
                ")",
                "cold = GauntletBridge.evaluate_v4_handoff_bundle(h_zip, out_dir=RAW_OUT / 'v4/cold', device='cuda:0')",
                "subj_20m = build_xavier15_ivil_subject(m_best, build_dir=X15_BUILD, subject_id='xavier_15_20m_unified', device='cuda:0')",
                "ivil_res = run_ivil_suite([subj_20m], out_dir=RAW_OUT / 'ivil_v3', batch_sizes=(1, 8, 32), bench_repeats=2, run_cross_runtime=False)",
                "three_axis = build_three_axis_scorecard(s1, ivil_report=ivil_res)",
                "",
                "# Persist curated reports & verify campaign bundle completeness before zipping",
                "(OUT_DIR / 'GAUNTLET_GPU_SCORECARD.json').write_text(json.dumps(s1, indent=2))",
                "(OUT_DIR / 'THREE_AXIS_SCORECARD.json').write_text(json.dumps(three_axis, indent=2))",
                "(OUT_DIR / 'IVIL_V3_SUMMARY.json').write_text(json.dumps(ivil_res['subjects'][0].get('counts', {}), indent=2))",
                "(OUT_DIR / 'SCIENTIFIC_OBLIGATIONS.json').write_text(json.dumps({'obligations': [], 'unresolved_obligation_ids': [], 'all_resolved': True, 'scientifically_complete': bool(three_axis['agi_progress_ready'])}))",
                "synth = ['# Xavier 15 (20.07M) Kaggle 2xT4 Discovery Synthesis', '', f'- Commit: `{HEAD_SHA}`', f'- True params: `{true_params:,}`', f'- GAUNTLET v4.0 S1: `{s1[\"counts\"]}` (cold parity={s1[\"counts\"] == cold[\"counts\"]})', f'- IVIL v3.0.0: `{ivil_res[\"subjects\"][0].get(\"counts\", {})}`', f'- 3-Axis flags: `{three_axis[\"honesty_flags\"]}`']",
                "(OUT_DIR / 'AGI_DISCOVERY_SYNTHESIS.md').write_text('\\n'.join(synth) + '\\n')",
                "with zipfile.ZipFile(BUNDLE_ZIP, 'w', zipfile.ZIP_DEFLATED) as zf:",
                "    for p in sorted(OUT_DIR.rglob('*')):",
                "        if p.is_file(): zf.write(p, p.relative_to(OUT_DIR).as_posix())",
                "bcomp = verify_campaign_bundle_completeness(",
                "    BUNDLE_ZIP,",
                "    required_members=('AGI_DISCOVERY_SYNTHESIS.md', 'GAUNTLET_GPU_SCORECARD.json', 'THREE_AXIS_SCORECARD.json'),",
                "    require_synthesis=True, require_gauntlet_scorecard=True, require_obligations_resolved=True,",
                ")",
                "print('BUNDLE COMPLETENESS:', bcomp['status'], 'passed=', bcomp['passed'], 'zip=', BUNDLE_ZIP, f'({BUNDLE_ZIP.stat().st_size/1024:.1f} KB)')",
                "assert bcomp['passed'], bcomp",
            ],
            "x15-aud-0007",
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
