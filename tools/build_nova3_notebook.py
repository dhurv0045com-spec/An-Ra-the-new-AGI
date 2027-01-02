"""Build hardened, self-contained offline Kaggle 2xT4 notebook for `JANUS NOVA 3` (`DIA-101`).

Audit repairs implemented:
  1. Zero developer-repo dependencies (works when extracted into an isolated directory).
  2. Explicit campaign state machine (`PENDING`, `RUNNING`, `CHECKPOINTED`, `PREEMPTED`,
     `FAILED`, `COMPLETED`, `VERIFIED`) persisted atomically to `campaign_state.json`.
  3. Exact continuation (`resume_exact.pt`, schema `nova3-resume-v2`): model, optimizer,
     cosine scheduler, GradScaler, attempted_step, optimizer_step (AMP-skip accurate),
     Python/NumPy/Torch/CUDA RNG state, spec, config_fingerprint, source/payload hash.
  4. Strict validation of worker returncodes, `DONE.json`, `final_model.pt` SHA-256 & reload.
     Never exports `JANUS_NOVA3_COMPLETE_BUNDLE.zip` or exits 0 on failed/incomplete workers.
  5. Inspector-compatible `final_model.pt` containing `spec`, `arch_name`, `param_count`,
     `init_weight_sha256`, `weight_sha256`, and `config_fingerprint`.
  6. Automatic prior-session resume import matching `config_fingerprint`.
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

DRIVER_PY = r'''"""Hardened offline campaign driver for JANUS NOVA 1/2/3 (`nova3-resume-v2`)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from janus_nova_three.nova3_model import JanusNovaThree, get_nova3_spec
from janus_nova_two import JanusNovaOneScaledLM, JanusNovaTwoModel, get_tier_spec
from janus_nova_two.curriculum import PILLARS_PHASE1, example_to_tokens, make_example
from janus_nova_two.specs import BYTE_PAD, collate_byte_batch

RESUME_SCHEMA = "nova3-resume-v2"
DATASET_VERSION = "real-4pillar-v2"
STATE_PENDING = "PENDING"
STATE_RUNNING = "RUNNING"
STATE_CHECKPOINTED = "CHECKPOINTED"
STATE_PREEMPTED = "PREEMPTED"
STATE_FAILED = "FAILED"
STATE_COMPLETED = "COMPLETED"
STATE_VERIFIED = "VERIFIED"
EXIT_PREEMPTED = 75

# Verified curriculum.py family names (hard guard against silent fallback!)
PILLARS = ("long_range_assoc_recall", "causal_do_abstain", "temporal_pomdp_plan", "chaotic_seq_physics")
assert all(p in PILLARS_PHASE1 for p in PILLARS), f"Invalid pillar in {PILLARS}"


def _atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    data = (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _atomic_torch_save(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(payload, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _weight_sha256(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        t = p.detach().cpu().contiguous()
        h.update(name.encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_model(kind: str, tier: str) -> torch.nn.Module:
    if kind == "nova1":
        return JanusNovaOneScaledLM(get_tier_spec(tier, "nova1"))
    if kind == "nova2":
        return JanusNovaTwoModel(get_tier_spec(tier, "nova2"))
    if kind == "nova3":
        return JanusNovaThree(get_nova3_spec(tier))
    if kind == "nova3_sham":
        return JanusNovaThree(get_nova3_spec(tier), sham_mode=True)
    raise ValueError(f"Unsupported model kind: {kind!r}")


def _config_fingerprint(cfg: dict[str, Any]) -> str:
    raw = json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def make_batch(bs: int, seed: int, dev: torch.device, max_len: int = 256) -> tuple[torch.Tensor, list[int], torch.Tensor]:
    rng = random.Random(seed)
    seqs, lens, labs = [], [], []
    for i in range(bs):
        ex = make_example(PILLARS[i % len(PILLARS)], rng.randint(1, 10_000_000))
        s, ln, lb = example_to_tokens(ex, max_len=max_len)
        seqs.append(s)
        lens.append(ln)
        labs.append(lb)
    ids, _ = collate_byte_batch(seqs, device=dev, max_len=max_len)
    return ids, lens, torch.tensor(labs, dtype=torch.float32, device=dev)


def evaluate_model(model: torch.nn.Module, seed_base: int = 101500, n_per_fam: int = 8) -> dict[str, float]:
    out: dict[str, float] = {}
    hits, tot = 0, 0
    for fi, fam in enumerate(PILLARS):
        prompts, cands_l, golds = [], [], []
        for i in range(n_per_fam):
            ex = make_example(fam, seed_base + fi * 1000 + i)
            prompts.append(ex["prompt"])
            cands_l.append(ex["candidates"])
            golds.append(ex["gold"])
        scores = model.score_choices(prompts, cands_l, batch_size=32)
        h = sum(1 for sc, g in zip(scores, golds) if max(sc, key=sc.get) == g)
        out[fam] = round(h / max(1, n_per_fam), 4)
        hits += h
        tot += n_per_fam
    out["mean_acc"] = round(hits / max(1, tot), 4)
    return out


def _verify_final_artifact(job_dir: Path, expected_fp: str) -> tuple[bool, str]:
    done_p = job_dir / "DONE.json"
    ckpt_p = job_dir / "final_model.pt"
    if not done_p.is_file() or not ckpt_p.is_file():
        return False, "missing DONE.json or final_model.pt"
    try:
        done = json.loads(done_p.read_text(encoding="utf-8"))
        if done.get("schema_version") != RESUME_SCHEMA:
            return False, f"schema mismatch: {done.get('schema_version')}"
        if done.get("config_fingerprint") != expected_fp:
            return False, "config_fingerprint mismatch in DONE.json"
        if done.get("status") not in (STATE_COMPLETED, STATE_VERIFIED):
            return False, f"bad DONE status: {done.get('status')}"
        if _file_sha256(ckpt_p) != done.get("final_file_sha256"):
            return False, "final_model.pt file sha256 mismatch"
        ck = torch.load(str(ckpt_p), map_location="cpu", weights_only=True)
        for req in ("spec", "state_dict", "weight_sha256", "config_fingerprint", "arch_name", "param_count"):
            if req not in ck:
                return False, f"missing key {req!r} in final_model.pt"
        if ck["config_fingerprint"] != expected_fp:
            return False, "config_fingerprint mismatch in final_model.pt"
        # Strict architecture reload check
        m = _build_model(ck["kind"], ck["tier"])
        sd = {k: (v.float() if v.is_floating_point() and v.dtype != torch.float32 else v) for k, v in ck["state_dict"].items()}
        m.load_state_dict(sd, strict=True)
        for p in m.parameters():
            if not torch.isfinite(p).all():
                return False, "non-finite weights in final_model.pt"
        if _weight_sha256(m) != ck["weight_sha256"]:
            return False, "recomputed weight_sha256 mismatch"
    except Exception as exc:
        return False, f"verification exception: {exc}"
    return True, "ok"


def _restore_prior_resumes(prior_roots: list[Path], out_root: Path, expected_fps: dict[str, str]) -> list[str]:
    restored: list[str] = []
    for root in prior_roots:
        if not root.exists():
            continue
        # Scan directories with DONE.json or resume_exact.pt
        candidates = list(root.rglob("resume_exact.pt")) + list(root.rglob("DONE.json"))
        for fp in candidates:
            jid = fp.parent.name
            if jid not in expected_fps:
                continue
            dst = out_root / jid
            dst.mkdir(parents=True, exist_ok=True)
            dst_f = dst / fp.name
            if dst_f.exists():
                continue
            try:
                if fp.name == "resume_exact.pt":
                    ck = torch.load(str(fp), map_location="cpu", weights_only=True)
                    if ck.get("schema_version") == RESUME_SCHEMA and ck.get("config_fingerprint") == expected_fps[jid]:
                        dst_f.write_bytes(fp.read_bytes())
                        restored.append(f"{jid}/{fp.name}")
                elif fp.name == "DONE.json":
                    d = json.loads(fp.read_text(encoding="utf-8"))
                    src_m = fp.parent / "final_model.pt"
                    if d.get("schema_version") == RESUME_SCHEMA and d.get("config_fingerprint") == expected_fps[jid] and src_m.is_file():
                        (dst / "final_model.pt").write_bytes(src_m.read_bytes())
                        dst_f.write_bytes(fp.read_bytes())
                        restored.append(f"{jid}/DONE.json")
            except Exception:
                continue
        # Scan zip archives
        for zp in root.rglob("*.zip"):
            try:
                with zipfile.ZipFile(zp, "r") as zf:
                    names = set(zf.namelist())
                    for nm in sorted(names):
                        parts = Path(nm).parts
                        if len(parts) < 2:
                            continue
                        jid, fname = parts[-2], parts[-1]
                        if jid not in expected_fps or fname not in ("resume_exact.pt", "DONE.json"):
                            continue
                        dst = out_root / jid
                        dst.mkdir(parents=True, exist_ok=True)
                        if (dst / fname).exists():
                            continue
                        tmp = dst / (fname + ".tmp")
                        tmp.write_bytes(zf.read(nm))
                        if fname == "resume_exact.pt":
                            ck = torch.load(str(tmp), map_location="cpu", weights_only=True)
                            ok = ck.get("schema_version") == RESUME_SCHEMA and ck.get("config_fingerprint") == expected_fps[jid]
                        else:
                            d = json.loads(tmp.read_text(encoding="utf-8"))
                            m_key = str(Path(nm).parent / "final_model.pt").replace("\\\\", "/")
                            ok = d.get("schema_version") == RESUME_SCHEMA and d.get("config_fingerprint") == expected_fps[jid] and m_key in names
                            if ok:
                                (dst / "final_model.pt").write_bytes(zf.read(m_key))
                        if ok:
                            os.replace(tmp, dst / fname)
                            restored.append(f"{zp.name}:{jid}/{fname}")
                        else:
                            tmp.unlink(missing_ok=True)
            except Exception:
                continue
    return restored


def _pack_np_rng(st: tuple[Any, ...]) -> list[Any]:
    return [str(st[0]), [int(x) for x in st[1].tolist()], int(st[2]), int(st[3]), float(st[4])]


def _unpack_np_rng(packed: list[Any]) -> tuple[Any, ...]:
    return (str(packed[0]), np.asarray(packed[1], dtype=np.uint32), int(packed[2]), int(packed[3]), float(packed[4]))


def _load_resume_exact(
    res_p: Path,
    model: torch.nn.Module,
    opt: torch.optim.Optimizer,
    sched: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    expected_fp: str,
) -> tuple[int, int]:
    ck = torch.load(str(res_p), map_location="cpu", weights_only=True)
    if not isinstance(ck, dict) or ck.get("schema_version") != RESUME_SCHEMA:
        raise ValueError(f"Incompatible resume schema at {res_p}: {ck.get('schema_version') if isinstance(ck, dict) else type(ck)}")
    if ck.get("config_fingerprint") != expected_fp:
        raise ValueError(f"Resume config_fingerprint mismatch at {res_p}")
    model.load_state_dict(ck["model"], strict=True)
    opt.load_state_dict(ck["opt"])
    sched.load_state_dict(ck["sched"])
    if ck.get("scaler") is not None and scaler.is_enabled():
        scaler.load_state_dict(ck["scaler"])
    # Restore exact RNG state (all weights_only=True safe primitives!)
    py_s = ck["rng_python"]
    random.setstate((py_s[0], tuple(py_s[1]), py_s[2]))
    np.random.set_state(_unpack_np_rng(ck["rng_numpy"]))
    torch.set_rng_state(ck["rng_torch"])
    if torch.cuda.is_available() and ck.get("rng_cuda") is not None:
        torch.cuda.set_rng_state_all(ck["rng_cuda"])
    return int(ck["attempted_step"]), int(ck["optimizer_step"])


def run_job(
    job_id: str,
    kind: str,
    tier: str,
    steps: int,
    bs: int,
    lr: float,
    seed: int,
    out_dir: Path,
    deadline_ts: float,
    *,
    source_commit: str = "local",
    payload_sha256: str = "",
    stop_after_step: int | None = None,
    force_overflow_at: int | None = None,
    save_dtype: str = "fp32",
    eval_n: int = 8,
    use_amp: bool = True,
) -> int:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_p = out_dir / "state.json"

    _seed_everything(seed)
    model = _build_model(kind, tier)
    spec_dict = model.spec.to_dict()
    cfg = {
        "schema_version": RESUME_SCHEMA,
        "dataset_version": DATASET_VERSION,
        "job_id": job_id,
        "kind": kind,
        "tier": tier,
        "spec": spec_dict,
        "steps": int(steps),
        "bs": int(bs),
        "lr": float(lr),
        "seed": int(seed),
    }
    fp = _config_fingerprint(cfg)
    ok_existing, _ = _verify_final_artifact(out_dir, fp)
    if ok_existing:
        print(f"[{job_id}] ALREADY VERIFIED", flush=True)
        return 0

    init_sha = _weight_sha256(model)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    amp_enabled = bool(use_amp and dev.type == "cuda")
    model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.1)
    scaler = torch.amp.GradScaler("cuda", init_scale=4096.0, enabled=amp_enabled)

    res_p = out_dir / "resume_exact.pt"
    attempted_step = 0
    optimizer_step = 0
    if res_p.is_file():
        attempted_step, optimizer_step = _load_resume_exact(res_p, model, opt, sched, scaler, fp)
        print(f"[{job_id}] RESUMED @ attempted={attempted_step}/{steps} opt_step={optimizer_step}", flush=True)

    _atomic_write_json(state_p, {
        "job_id": job_id, "state": STATE_RUNNING, "config_fingerprint": fp,
        "attempted_step": attempted_step, "optimizer_step": optimizer_step,
        "init_weight_sha256": init_sha,
    })

    def _save_resume(att: int, opt_st: int, st_label: str) -> None:
        payload = {
            "schema_version": RESUME_SCHEMA,
            "config_fingerprint": fp,
            "source_commit": source_commit,
            "payload_sha256": payload_sha256,
            "kind": kind,
            "tier": tier,
            "spec": spec_dict,
            "attempted_step": int(att),
            "optimizer_step": int(opt_st),
            "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "opt": opt.state_dict(),
            "sched": sched.state_dict(),
            "scaler": scaler.state_dict() if amp_enabled else None,
            "rng_python": [random.getstate()[0], list(random.getstate()[1]), random.getstate()[2]],
            "rng_numpy": _pack_np_rng(np.random.get_state()),
            "rng_torch": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "weight_sha256": _weight_sha256(model),
        }
        _atomic_torch_save(res_p, payload)
        _atomic_write_json(state_p, {
            "job_id": job_id, "state": st_label, "config_fingerprint": fp,
            "attempted_step": int(att), "optimizer_step": int(opt_st),
            "init_weight_sha256": init_sha,
        })

    t0 = time.perf_counter()
    skipped_updates = 0
    last_loss = float("nan")
    for st in range(attempted_step, steps):
        if (deadline_ts > 0 and time.time() >= deadline_ts) or (stop_after_step is not None and st >= stop_after_step):
            _save_resume(st, optimizer_step, STATE_PREEMPTED)
            print(f"[{job_id}] PREEMPTED @ attempted={st}/{steps} opt_step={optimizer_step}", flush=True)
            return EXIT_PREEMPTED

        ids, lens, labs = make_batch(bs, seed * 100000 + st, dev, max_len=256)
        model.train()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
            aux = model.forward_with_aux(ids[:, :-1])
            ce = F.cross_entropy(aux["logits"].float().flatten(0, 1), ids[:, 1:].reshape(-1), ignore_index=BYTE_PAD)
            h = aux["hidden"]
            ends = torch.as_tensor(lens, device=dev) - 1
            nl = F.binary_cross_entropy_with_logits(
                model.null_head(h[torch.arange(len(ends), device=dev), ends]).flatten().float(), labs
            )
            loss = ce + 0.05 * nl + (0.20 * aux["dyn_loss"] if "dyn_loss" in aux else 0.0)
        last_loss = float(loss.detach().item())
        if not np.isfinite(last_loss):
            _atomic_write_json(state_p, {
                "job_id": job_id, "state": STATE_FAILED, "reason": "non_finite_loss",
                "attempted_step": st, "optimizer_step": optimizer_step,
            })
            raise RuntimeError(f"[{job_id}] Non-finite loss at step {st}")

        if force_overflow_at is not None and st == force_overflow_at:
            # Explicit test hook to verify AMP/non-finite gradient skip accounting
            skipped_updates += 1
            attempted_step = st + 1
            if amp_enabled:
                scaler.update(scaler.get_scale() * 0.5)
            continue

        if amp_enabled:
            prev_scale = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            scaler.step(opt)
            scaler.update()
            stepped = (scaler.get_scale() >= prev_scale) and np.isfinite(grad_norm)
        else:
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            stepped = np.isfinite(grad_norm)
            if stepped:
                opt.step()

        if stepped:
            optimizer_step += 1
            sched.step()
        else:
            skipped_updates += 1
        attempted_step = st + 1

        if attempted_step % max(1, steps // 10) == 0 or st == 0:
            print(f"[{job_id}] step {attempted_step}/{steps} opt={optimizer_step} skip={skipped_updates} loss={last_loss:.4f}", flush=True)
            _save_resume(attempted_step, optimizer_step, STATE_CHECKPOINTED)

    # Final evaluation and inspector-compatible export
    eval_metrics = evaluate_model(model, seed_base=101500, n_per_fam=eval_n) if eval_n > 0 else {}
    cast_fn = (lambda v: v.detach().cpu().half()) if save_dtype == "fp16" else (lambda v: v.detach().cpu().float())
    final_sd = {k: cast_fn(v) for k, v in model.state_dict().items()}
    # Compute weight digest on float32 copy so inspector reload matches cleanly across dtypes
    model_f32 = _build_model(kind, tier)
    model_f32.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in final_sd.items()}, strict=True)
    final_sha = _weight_sha256(model_f32)

    final_p = out_dir / "final_model.pt"
    _atomic_torch_save(final_p, {
        "schema_version": RESUME_SCHEMA,
        "config_fingerprint": fp,
        "source_commit": source_commit,
        "payload_sha256": payload_sha256,
        "dataset_version": DATASET_VERSION,
        "job_id": job_id,
        "kind": kind,
        "tier": tier,
        "arch_name": str(model.arch_name),
        "spec": spec_dict,
        "param_count": int(model.parameter_count()),
        "init_weight_sha256": init_sha,
        "weight_sha256": final_sha,
        "save_dtype": save_dtype,
        "attempted_step": attempted_step,
        "optimizer_step": optimizer_step,
        "skipped_updates": skipped_updates,
        "final_loss": round(last_loss, 6) if np.isfinite(last_loss) else None,
        "eval_metrics": eval_metrics,
        "state_dict": final_sd,
    })
    done_obj = {
        "schema_version": RESUME_SCHEMA,
        "status": STATE_COMPLETED,
        "config_fingerprint": fp,
        "source_commit": source_commit,
        "payload_sha256": payload_sha256,
        "dataset_version": DATASET_VERSION,
        "job_id": job_id,
        "kind": kind,
        "tier": tier,
        "param_count": int(model.parameter_count()),
        "attempted_step": attempted_step,
        "optimizer_step": optimizer_step,
        "skipped_updates": skipped_updates,
        "init_weight_sha256": init_sha,
        "weight_sha256": final_sha,
        "final_file_sha256": _file_sha256(final_p),
        "eval_metrics": eval_metrics,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    _atomic_write_json(out_dir / "DONE.json", done_obj)
    ok_v, msg_v = _verify_final_artifact(out_dir, fp)
    if not ok_v:
        _atomic_write_json(state_p, {"job_id": job_id, "state": STATE_FAILED, "reason": msg_v})
        raise RuntimeError(f"[{job_id}] Post-save verification failed: {msg_v}")
    _atomic_write_json(state_p, {
        "job_id": job_id, "state": STATE_VERIFIED, "config_fingerprint": fp,
        "attempted_step": attempted_step, "optimizer_step": optimizer_step,
        "skipped_updates": skipped_updates, "weight_sha256": final_sha,
    })
    res_p.unlink(missing_ok=True)
    print(f"[{job_id}] VERIFIED opt={optimizer_step} skip={skipped_updates} mean={eval_metrics.get('mean_acc')}", flush=True)
    return 0


def _write_zip(zip_path: Path, root: Path, exclude: set[str]) -> int:
    count = 0
    tmp = zip_path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as zf:
        for fp in sorted(root.rglob("*")):
            if fp.is_file() and fp.name not in exclude and not fp.name.endswith(".tmp"):
                zf.write(fp, arcname=str(fp.relative_to(root)))
                count += 1
    os.replace(tmp, zip_path)
    return count


def main() -> None:
    ap = argparse.ArgumentParser(description="Hardened JANUS NOVA campaign runner")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--job-id")
    ap.add_argument("--kind", choices=("nova1", "nova2", "nova3", "nova3_sham"))
    ap.add_argument("--tier", default="s20", choices=("pilot", "s20"))
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--bs", type=int, default=48)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seeds", default="7")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--jobs", default="nova3,nova2,nova1,nova3_sham")
    ap.add_argument("--out", default="/kaggle/working/nova3_out")
    ap.add_argument("--prior-dir", action="append", default=[])
    ap.add_argument("--session-minutes", type=float, default=660.0)
    ap.add_argument("--deadline", type=float, default=0.0)
    ap.add_argument("--source-commit", default="local")
    ap.add_argument("--payload-sha256", default="")
    ap.add_argument("--stop-after-step", type=int, default=None)
    ap.add_argument("--force-overflow-at", type=int, default=None)
    ap.add_argument("--save-dtype", default="fp32", choices=("fp32", "fp16"))
    ap.add_argument("--eval-n", type=int, default=8)
    ap.add_argument("--no-amp", action="store_true")
    args = ap.parse_args()

    if args.worker:
        if not args.job_id or not args.kind:
            raise SystemExit("--worker requires --job-id and --kind")
        rc = run_job(
            args.job_id, args.kind, args.tier, args.steps, args.bs, args.lr, args.seed,
            Path(args.out) / args.job_id, args.deadline,
            source_commit=args.source_commit, payload_sha256=args.payload_sha256,
            stop_after_step=args.stop_after_step, force_overflow_at=args.force_overflow_at,
            save_dtype=args.save_dtype, eval_n=args.eval_n, use_amp=(not args.no_amp),
        )
        raise SystemExit(rc)

    out_p = Path(args.out)
    out_p.mkdir(parents=True, exist_ok=True)
    kinds = [k.strip() for k in args.jobs.split(",") if k.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    jobs = [(f"{k}_{args.tier}_s{sd}", k, sd) for sd in seeds for k in kinds]
    expected_fps: dict[str, str] = {}
    for jid, k, sd in jobs:
        sp = _build_model(k, args.tier).spec.to_dict()
        expected_fps[jid] = _config_fingerprint({
            "schema_version": RESUME_SCHEMA, "dataset_version": DATASET_VERSION,
            "job_id": jid, "kind": k, "tier": args.tier, "spec": sp,
            "steps": int(args.steps), "bs": int(args.bs), "lr": float(args.lr), "seed": int(sd),
        })

    prior_roots = [Path(p) for p in args.prior_dir]
    if Path("/kaggle/input").exists():
        prior_roots.append(Path("/kaggle/input"))
    restored = _restore_prior_resumes(prior_roots, out_p, expected_fps)
    if restored:
        print("RESTORED_PRIOR:", restored, flush=True)

    states: dict[str, dict[str, Any]] = {jid: {"state": STATE_PENDING, "rc": None, "detail": ""} for jid, _, _ in jobs}
    campaign_state_p = out_p / "campaign_state.json"

    def _flush_state(overall: str) -> None:
        _atomic_write_json(campaign_state_p, {
            "schema_version": RESUME_SCHEMA,
            "overall_state": overall,
            "source_commit": args.source_commit,
            "payload_sha256": args.payload_sha256,
            "tier": args.tier,
            "steps": int(args.steps),
            "bs": int(args.bs),
            "lr": float(args.lr),
            "restored_prior": restored,
            "jobs": states,
        })

    n_gpus = max(1, torch.cuda.device_count()) if torch.cuda.is_available() else 1
    deadline = (time.time() + args.session_minutes * 60.0) if args.session_minutes > 0 else 0.0
    q = list(jobs)
    active: dict[int, tuple[str, subprocess.Popen[bytes]]] = {}
    _flush_state(STATE_RUNNING)

    while q or active:
        for lane in range(n_gpus):
            if lane not in active and q:
                jid, kind, sd = q.pop(0)
                env = dict(os.environ)
                env["CUDA_VISIBLE_DEVICES"] = str(lane) if torch.cuda.is_available() else ""
                cmd = [
                    sys.executable, "-B", "-u", __file__, "--worker",
                    "--job-id", jid, "--kind", kind, "--tier", args.tier,
                    "--steps", str(args.steps), "--bs", str(args.bs), "--lr", str(args.lr),
                    "--seed", str(sd), "--out", str(out_p), "--deadline", str(deadline),
                    "--source-commit", args.source_commit, "--payload-sha256", args.payload_sha256,
                    "--save-dtype", args.save_dtype, "--eval-n", str(args.eval_n),
                ]
                if args.no_amp:
                    cmd.append("--no-amp")
                if args.stop_after_step is not None:
                    cmd.extend(["--stop-after-step", str(args.stop_after_step)])
                if args.force_overflow_at is not None:
                    cmd.extend(["--force-overflow-at", str(args.force_overflow_at)])
                proc = subprocess.Popen(cmd, env=env)
                active[lane] = (jid, proc)
                states[jid] = {"state": STATE_RUNNING, "rc": None, "detail": f"lane={lane}"}
                _flush_state(STATE_RUNNING)
        time.sleep(0.25)
        for ln in [k for k, (_, p) in active.items() if p.poll() is not None]:
            jid, proc = active.pop(ln)
            rc = int(proc.returncode)
            jdir = out_p / jid
            if rc == 0:
                ok_v, msg_v = _verify_final_artifact(jdir, expected_fps[jid])
                states[jid] = {"state": STATE_VERIFIED if ok_v else STATE_FAILED, "rc": rc, "detail": msg_v}
            elif rc == EXIT_PREEMPTED and (jdir / "resume_exact.pt").is_file():
                states[jid] = {"state": STATE_PREEMPTED, "rc": rc, "detail": "checkpointed_before_deadline"}
            else:
                states[jid] = {"state": STATE_FAILED, "rc": rc, "detail": f"worker_exit_{rc}"}
            _flush_state(STATE_RUNNING)

    all_verified = all(v["state"] == STATE_VERIFIED for v in states.values())
    any_failed = any(v["state"] == STATE_FAILED for v in states.values())
    any_preempted = any(v["state"] == STATE_PREEMPTED for v in states.values())

    if all_verified:
        overall = STATE_VERIFIED
    elif any_failed:
        overall = STATE_FAILED
    elif any_preempted:
        overall = STATE_PREEMPTED
    else:
        overall = STATE_FAILED
    _flush_state(overall)

    # Always export RESUME bundle if any non-empty artifacts exist
    resume_zip = out_p / "JANUS_NOVA3_RESUME.zip"
    n_res = _write_zip(resume_zip, out_p, {"JANUS_NOVA3_RESUME.zip", "JANUS_NOVA3_COMPLETE_BUNDLE.zip"})
    print(f"CAMPAIGN_STATE={overall} RESUME_ENTRIES={n_res}", flush=True)

    if all_verified:
        eval_summary = {}
        for jid, _, _ in jobs:
            done_data = json.loads((out_p / jid / "DONE.json").read_text(encoding="utf-8"))
            eval_summary[jid] = done_data.get("eval_metrics", {})
        _atomic_write_json(out_p / "eval_summary.json", {"overall_state": STATE_VERIFIED, "results": eval_summary})
        comp_zip = out_p / "JANUS_NOVA3_COMPLETE_BUNDLE.zip"
        n_comp = _write_zip(comp_zip, out_p, {"JANUS_NOVA3_RESUME.zip", "JANUS_NOVA3_COMPLETE_BUNDLE.zip"})
        print(f"COMPLETE_BUNDLE_VERIFIED={comp_zip} ENTRIES={n_comp}", flush=True)
        raise SystemExit(0)

    if overall == STATE_PREEMPTED:
        raise SystemExit(EXIT_PREEMPTED)
    raise SystemExit(1)


if __name__ == "__main__":
    main()
'''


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
            "nova3_resume_schema": "nova3-resume-v2",
        },
        "cells": [
            {
                "cell_type": "markdown",
                "id": "intro",
                "metadata": {},
                "source": [
                    "# JANUS NOVA 3 (`S20`) — Hardened Dual-GPU (`2×T4`) Offline Campaign (`nova3-resume-v2`)\n",
                    "Self-contained offline runner supporting `nova1`, `nova2`, `nova3` (v2.1), and `nova3_sham` across both T4 GPUs with explicit state machine (`VERIFIED`/`PREEMPTED`/`FAILED`), exact resume (`model+opt+sched+scaler+RNG`), AMP-skip tracking, and strict artifact verification.\n",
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
                    "TIER = 's20'\n",
                    "STEPS = 8000\n",
                    "BATCH_SIZE = 48\n",
                    "LR = 3e-4\n",
                    "SEEDS = '7,19'\n",
                    "JOBS = 'nova3,nova2,nova1,nova3_sham'\n",
                    "SESSION_MINUTES = 660\n",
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
                    "import base64, hashlib, json, lzma, os, subprocess, sys\n",
                    "from pathlib import Path\n",
                    "raw = lzma.decompress(base64.b85decode(PAYLOAD_B85.encode('ascii')))\n",
                    "assert hashlib.sha256(raw).hexdigest() == PAYLOAD_SHA256\n",
                    "rt = Path('/tmp/nova3_rt_' + PAYLOAD_SHA256[:12])\n",
                    "for rel, txt in json.loads(raw.decode('utf-8')).items():\n",
                    "    tp = rt / rel; tp.parent.mkdir(parents=True, exist_ok=True); tp.write_text(txt, encoding='utf-8')\n",
                    "print('NOVA3_RUNTIME_READY:', rt, 'SHA:', PAYLOAD_SHA256[:12])\n",
                    "cmd = [sys.executable, '-B', '-u', str(rt / 'run_nova3_campaign.py'), '--tier', TIER, '--steps', str(STEPS), '--bs', str(BATCH_SIZE), '--lr', str(LR), '--seeds', SEEDS, '--jobs', JOBS, '--session-minutes', str(SESSION_MINUTES), '--source-commit', SOURCE_COMMIT, '--payload-sha256', PAYLOAD_SHA256, '--out', OUT_DIR]\n",
                    "rc = subprocess.call(cmd, env={**os.environ, 'PYTHONPATH': str(rt)})\n",
                    "if rc == 75:\n",
                    "    print('PREEMPTED_CLEANLY: attach JANUS_NOVA3_RESUME.zip and re-run to continue.')\n",
                    "elif rc != 0:\n",
                    "    raise RuntimeError(f'Campaign FAILED with exit code {rc}; inspect campaign_state.json')\n",
                ],
            },
        ],
    }
    enc = (json.dumps(nb, indent=1) + "\n").encode("utf-8")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(enc)
    return {"notebook": str(out_path), "bytes": len(enc), "sha256": hashlib.sha256(enc).hexdigest(), "source_commit": source_commit, "payload_sha256": payload_sha}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-commit", default="local")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    print(json.dumps(build_notebook(args.source_commit, args.out), indent=2))


if __name__ == "__main__":
    main()
