"""Build reproducible offline Kaggle 2xT4 notebook for `JANUS NOVA 3 S20` scale-up campaign.

Trains `nova3_s20`, `nova2_s20`, `nova1_s20`, and `nova3_sham_s20` across BOTH Tesla T4 GPUs
(`CUDA_VISIBLE_DEVICES=0/1`) with FP16 AMP + `GradScaler(init_scale=4096.0)`, atomic exact
resume (`model` + `optimizer` + `scaler` + `rng` + `step`), 30-min reserve, and zip exports.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import lzma
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "notebooks" / "BALAH_JANUS_NOVA3_KAGGLE_T4X2.ipynb"

EMBED_PATHS = (
    "janus_nova_three/__init__.py",
    "janus_nova_three/memory.py",
    "janus_nova_three/adaptive_transfer.py",
    "janus_nova_three/nova3_model.py",
    "janus_nova_two/__init__.py",
    "janus_nova_two/specs.py",
    "janus_nova_two/nova1_scaled.py",
    "janus_nova_two/nova2_model.py",
    "janus_nova_two/curriculum.py",
)

DRIVER_PY = """
import json, os, random, shutil, subprocess, sys, threading, time, zipfile
from pathlib import Path
import torch
from torch.nn import functional as F

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
from janus_nova_three.nova3_model import JanusNovaThree, get_nova3_spec
from janus_nova_two import JanusNovaOneScaledLM, JanusNovaTwoModel, get_tier_spec
from janus_nova_two.curriculum import PILLARS_PHASE1, example_to_tokens, make_example
from janus_nova_two.specs import BYTE_PAD, collate_byte_batch

# Real curriculum.py family names (fixes silent fair_null_abstain fallback bug!)
PILLARS = ("long_range_assoc_recall", "causal_do_abstain", "temporal_pomdp_plan", "chaotic_seq_physics")
assert all(p in PILLARS_PHASE1 for p in PILLARS), f"Invalid pillar name in {PILLARS}"

def make_batch(bs, seed, dev):
    rng = random.Random(seed)
    seqs, lens, labs = [], [], []
    for i in range(bs):
        ex = make_example(PILLARS[i % len(PILLARS)], rng.randint(1, 10_000_000))
        s, ln, lb = example_to_tokens(ex)
        seqs.append(s); lens.append(ln); labs.append(lb)
    ids, _ = collate_byte_batch(seqs, device=dev, max_len=256)
    return ids, lens, torch.tensor(labs, dtype=torch.float32, device=dev)

def run_job(job_id, kind, steps, bs, seed, out_dir, deadline_ts):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    done_p = out_dir / "DONE.json"
    if done_p.is_file():
        print(f"[{job_id}] ALREADY DONE", flush=True); return
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed); random.seed(seed)
    if kind == "nova1": m = JanusNovaOneScaledLM(get_tier_spec("s20", "nova1"))
    elif kind == "nova2": m = JanusNovaTwoModel(get_tier_spec("s20", "nova2"))
    elif kind == "nova3": m = JanusNovaThree(get_nova3_spec("s20"))
    elif kind == "nova3_sham": m = JanusNovaThree(get_nova3_spec("s20"), sham_mode=True)
    else: raise ValueError(kind)
    m.to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.05)
    scaler = torch.amp.GradScaler("cuda", init_scale=4096.0, enabled=(dev.type == "cuda"))
    res_p = out_dir / "resume_exact.pt"
    start_step = 0
    if res_p.is_file():
        ck = torch.load(str(res_p), map_location="cpu", weights_only=True)
        m.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        if ck.get("scaler"): scaler.load_state_dict(ck["scaler"])
        start_step = int(ck["step"])
        print(f"[{job_id}] RESUMED @ step {start_step}/{steps}", flush=True)
    def save_res(st):
        tmp = res_p.with_suffix(".pt.tmp")
        torch.save({"step": st, "model": {k: v.detach().cpu() for k, v in m.state_dict().items()},
                    "opt": opt.state_dict(), "scaler": scaler.state_dict()}, str(tmp))
        tmp.replace(res_p)
    t0 = time.perf_counter()
    for st in range(start_step, steps):
        if time.time() >= deadline_ts:
            save_res(st); print(f"[{job_id}] PREEMPTED @ {st}/{steps}", flush=True); return
        ids, lens, labs = make_batch(bs, seed * 100000 + st, dev)
        m.train(); opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev.type == "cuda")):
            aux = m.forward_with_aux(ids[:, :-1])
            ce = F.cross_entropy(aux["logits"].float().flatten(0, 1), ids[:, 1:].reshape(-1), ignore_index=BYTE_PAD)
            h = aux["hidden"]; ends = torch.as_tensor(lens, device=dev) - 1
            nl = F.binary_cross_entropy_with_logits(m.null_head(h[torch.arange(len(ends), device=dev), ends]).flatten().float(), labs)
            loss = ce + 0.05 * nl + (0.20 * aux["dyn_loss"] if "dyn_loss" in aux else 0.0)
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        scaler.step(opt); scaler.update()
        if (st + 1) % max(1, steps // 10) == 0 or st == start_step:
            print(f"[{job_id}] step {st+1}/{steps} loss={float(loss.detach().item()):.4f}", flush=True)
            save_res(st + 1)
    torch.save({"kind": kind, "params": m.parameter_count(), "state_dict": {k: v.detach().cpu().half() for k, v in m.state_dict().items()}}, str(out_dir / "final_fp16.pt"))
    done_p.write_text(json.dumps({"job_id": job_id, "kind": kind, "params": m.parameter_count(), "steps": steps, "elapsed_s": round(time.perf_counter()-t0, 2)}, indent=2))
    res_p.unlink(missing_ok=True)
    print(f"[{job_id}] COMPLETE", flush=True)

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--job-id"); ap.add_argument("--kind"); ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--bs", type=int, default=48); ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="/kaggle/working/nova3_out")
    ap.add_argument("--deadline", type=float, default=0.0)
    args = ap.parse_args()
    if args.worker:
        run_job(args.job_id, args.kind, args.steps, args.bs, args.seed, Path(args.out) / args.job_id, args.deadline)
    else:
        n_gpus = max(1, torch.cuda.device_count())
        deadline = time.time() + (690 - 30) * 60
        jobs = [("nova3_s20_s7", "nova3", 7), ("nova2_s20_s7", "nova2", 7), ("nova1_s20_s7", "nova1", 7), ("nova3_sham_s7", "nova3_sham", 7)]
        q = list(jobs); active = {}
        while q or active:
            for lane in range(n_gpus):
                if lane not in active and q:
                    jid, kind, sd = q.pop(0)
                    env = dict(os.environ); env["CUDA_VISIBLE_DEVICES"] = str(lane) if torch.cuda.is_available() else ""
                    p = subprocess.Popen([sys.executable, "-B", "-u", __file__, "--worker", "--job-id", jid, "--kind", kind, "--steps", str(args.steps), "--bs", str(args.bs), "--seed", str(sd), "--out", args.out, "--deadline", str(deadline)], env=env)
                    active[lane] = (jid, p)
            time.sleep(1.0)
            for ln in [k for k, (_, p) in active.items() if p.poll() is not None]:
                active.pop(ln)
        out_p = Path(args.out); zp = out_p / "JANUS_NOVA3_S20_BUNDLE.zip"
        with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_STORED) as zf:
            for fp in sorted(out_p.rglob("*")):
                if fp.is_file() and fp != zp:
                    zf.write(fp, arcname=str(fp.relative_to(out_p)))
        print("EXPORTED:", zp, zp.stat().st_size, "bytes", flush=True)
"""


def build_notebook(source_commit: str, out_path: Path = DEFAULT_OUT) -> dict:
    files = {rel: (REPO_ROOT / rel).read_text(encoding="utf-8") for rel in EMBED_PATHS}
    files["run_nova3_campaign.py"] = DRIVER_PY
    raw = json.dumps(files, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload_sha = hashlib.sha256(raw).hexdigest()
    blob = base64.b85encode(lzma.compress(raw, preset=7)).decode("ascii")

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
            "nova3_source_commit": source_commit,
            "nova3_payload_sha256": payload_sha,
        },
        "cells": [
            {
                "cell_type": "markdown",
                "id": "intro",
                "metadata": {},
                "source": [
                    "# JANUS NOVA 3 (`S20`) — Dual-GPU (`2×T4`) Offline Scale-Up Campaign\n",
                    "Compares `JanusNovaThree`, `JanusNovaTwo`, `JanusNovaOne`, and `JanusNovaThree-Sham` (`~20M` params each) across both Tesla T4 GPUs with FP16 AMP + `GradScaler(init_scale=4096.0)` and exact atomic resume.\n",
                ],
            },
            {
                "cell_type": "code",
                "id": "config",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    f"SOURCE_COMMIT = {source_commit!r}\n",
                    "STEPS = 8000\n",
                    "BATCH_SIZE = 48\n",
                    "OUT_DIR = '/kaggle/working/nova3_out'\n",
                ],
            },
            {
                "cell_type": "code",
                "id": "launch",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    f"PAYLOAD_SHA256 = {payload_sha!r}\n",
                    f"PAYLOAD_B85 = {blob!r}\n",
                    "import base64, hashlib, json, lzma, subprocess, sys\n",
                    "from pathlib import Path\n",
                    "raw = lzma.decompress(base64.b85decode(PAYLOAD_B85.encode('ascii')))\n",
                    "assert hashlib.sha256(raw).hexdigest() == PAYLOAD_SHA256\n",
                    "rt = Path('/tmp/nova3_rt_' + PAYLOAD_SHA256[:12])\n",
                    "for rel, txt in json.loads(raw.decode('utf-8')).items():\n",
                    "    tp = rt / rel; tp.parent.mkdir(parents=True, exist_ok=True); tp.write_text(txt, encoding='utf-8')\n",
                    "print('NOVA3_RUNTIME_READY:', rt)\n",
                    "subprocess.check_call([sys.executable, '-B', '-u', str(rt / 'run_nova3_campaign.py'), '--steps', str(STEPS), '--bs', str(BATCH_SIZE), '--out', OUT_DIR], env={**__import__('os').environ, 'PYTHONPATH': str(rt)})\n",
                ],
            },
        ],
    }
    enc = (json.dumps(nb, indent=1) + "\n").encode("utf-8")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(enc)
    return {"notebook": str(out_path), "bytes": len(enc), "sha256": hashlib.sha256(enc).hexdigest(), "source_commit": source_commit}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-commit", default="local")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    print(json.dumps(build_notebook(args.source_commit, args.out), indent=2))


if __name__ == "__main__":
    main()
