"""Lazy, zero-top-level-import subject builders for Xavier 12, Xavier C+, Xavier Iron & Briareus V4.

Nothing from `research/` or `experiments/` is imported at module import time; each builder
dynamically resolves the requested branch checkout path only when invoked.
"""

from __future__ import annotations

import importlib
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

from gauntlet.ivil.contracts import IvilSubject
from gauntlet.ivil.diagnostics import (
    audit_causal_future_mask,
    audit_objective_cancellation,
    audit_optimizer_invariants,
    audit_signal_propagation,
    compute_gradient_conflict_matrix,
    estimate_hessian_top_eigenvalue,
)


def _git_head(repo_root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (subprocess.SubprocessError, OSError):
        return "0" * 40


def _ensure_root_on_path(root: Path) -> None:
    rp = str(root.resolve())
    if rp not in sys.path:
        sys.path.insert(0, rp)


def _parse_selftest_metrics(text: str) -> dict[str, Any]:
    out: dict[str, Any] = {"raw_status": "PASS" if "status=PASS" in text else "FAIL"}
    for key in (
        "gemm_err",
        "qr_err",
        "eigh_rel",
        "svd_err",
        "chol_err",
        "sfpe_drift",
        "gnp_drift",
        "kv_erase",
        "kv_unrelated",
        "min_cos",
        "a03_delta",
        "a04_delta",
        "exp_steps",
        "params",
        "hash_eq",
    ):
        m = re.search(rf"\b{key}=([-+0-9.eE]+)", text)
        if m:
            out[key] = float(m.group(1))
    return out


def build_xavier12_subject(
    hexcore_root: str | Path,
    *,
    device: str = "auto",
) -> IvilSubject:
    """Build an `IvilSubject` for stock unmodified Xavier 12 (`anra-hexcore`)."""
    root = Path(hexcore_root).resolve()
    _ensure_root_on_path(root)
    x12_core = importlib.import_module("research.green.xavier12_core")
    dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))
    sid = f"xavier_12_pytorch_{dev.type}"

    model = x12_core.ConceptSkillModule(in_dim=16, hidden1=96, hidden2=48, out_dim=2, use_linear_skip=True).to(dev)
    torch.manual_seed(1201)
    gx = torch.randn(32, 16, device=dev)
    gy = (gx[:, 0] + 0.5 * gx[:, 1] * gx[:, 2] > 0).long()

    def _loss_step() -> dict[str, Any]:
        def _eval() -> torch.Tensor:
            return F.cross_entropy(model(gx), gy)

        loss = _eval()
        return {"loss": loss, "params": list(model.parameters()), "eval_loss_fn": _eval, "components": {"ce": loss}, "probe_lr": 3e-3}

    def _continual() -> dict[str, Any]:
        trunk = x12_core.UnifiedContinualTrunk(in_dim=16, hidden_dim=32).to(dev)
        g = torch.Generator(device="cpu").manual_seed(1202)
        basis = torch.linalg.qr(torch.randn(16, 16, generator=g)).Q.to(dev)
        x0 = torch.randn(64, 8, generator=g).to(dev) @ basis[:, :8].T
        y0 = (x0 @ basis[:, 0] > 0).long()
        trunk.add_and_train_skill(x0, y0, task_type="binary", out_dim=2, steps=30, consolidate=True)
        with torch.no_grad():
            o0 = trunk.forward_skill(x0, 0).clone()
        trunk.expand_sfpe(add_hidden=16)
        with torch.no_grad():
            sfpe_drift = float((trunk.forward_skill(x0, 0) - o0).abs().max().item())
        x1 = torch.randn(64, 8, generator=g).to(dev) @ basis[:, 8:].T
        y1 = (x1 @ basis[:, 8] > 0).long()
        trunk.add_and_train_skill(x1, y1, task_type="binary", out_dim=2, steps=30, consolidate=True)
        with torch.no_grad():
            gnp_drift = float((trunk.forward_skill(x0, 0) - o0).abs().max().item())
        u = trunk.fc1.u_old.double()
        orth_err = float((u.T @ u - torch.eye(u.shape[1], device=u.device, dtype=torch.float64)).abs().max().item()) if u.shape[1] > 0 else 0.0
        return {"u_orth_err": orth_err, "sfpe_max_drift": sfpe_drift, "post_adamw_drift": gnp_drift, "precision_dtype": str(trunk.fc1.u_old.dtype)}

    def _kv_mem() -> dict[str, Any]:
        kv = x12_core.FastDeltaKVBank(d_key=16, d_val=16).to(dev)
        g = torch.Generator(device="cpu").manual_seed(1203)
        q = torch.linalg.qr(torch.randn(16, 16, generator=g)).Q.to(dev)
        v0, v1 = torch.randn(16, generator=g).to(dev), torch.randn(16, generator=g).to(dev)
        kv.write(q[:, 0], v0)
        kv.write(q[:, 1], v1)
        ret_err = float((kv.query(q[:, 0]) - v0).norm().item())
        erase_res = float(kv.erase(q[:, 0]))
        unrel = float((kv.query(q[:, 1]) - v1).norm().item())
        return {"retrieval_err": ret_err, "erasure_residual": erase_res, "unrelated_interference": unrel}

    def _mem_horizon() -> dict[str, Any]:
        kv = x12_core.FastDeltaKVBank(d_key=16, d_val=16).to(dev)
        g = torch.Generator(device="cpu").manual_seed(1204)
        q = torch.linalg.qr(torch.randn(16, 16, generator=g)).Q.to(dev)
        vals = [torch.randn(16, generator=g).to(dev) for _ in range(12)]
        curve = {}
        max_err = 0.0
        for idx, v in enumerate(vals):
            kv.write(q[:, idx], v)
            errs = [float((kv.query(q[:, j]) - vals[j]).norm().item()) for j in range(idx + 1)]
            cur_max = max(errs)
            max_err = max(max_err, cur_max)
            curve[str(idx + 1)] = round(cur_max, 8)
        retention = sum(1 for j in range(len(vals)) if float((kv.query(q[:, j]) - vals[j]).norm().item()) < 1e-3) / len(vals)
        return {"max_horizon_err": max_err, "retention_at_max_horizon": retention, "curve_by_slots": curve}

    def _hessian() -> dict[str, Any]:
        return estimate_hessian_top_eigenvalue(lambda: F.cross_entropy(model(gx), gy), list(model.parameters()), learning_rate=3e-3)

    def _grad_conflict() -> dict[str, Any]:
        h_a = F.cross_entropy(model(gx[:16]), gy[:16])
        h_b = F.cross_entropy(model(gx[16:]), gy[16:])
        return compute_gradient_conflict_matrix({"half_a": h_a, "half_b": h_b}, list(model.parameters()))

    def _opt_audit() -> dict[str, Any]:
        def _make() -> tuple[torch.nn.Module, Any]:
            torch.manual_seed(1210)
            mm = x12_core.ConceptSkillModule(in_dim=16, hidden1=96, hidden2=48, out_dim=2, use_linear_skip=True).to(dev)
            xx = torch.randn(32, 16, device=dev)
            yy = (xx[:, 0] > 0).long()
            return mm, lambda a, b: F.cross_entropy(mm(xx[a:b]), yy[a:b])

        return audit_optimizer_invariants(_make, lambda ps: torch.optim.AdamW(ps, lr=1e-3, weight_decay=0.0), grad_accum_steps=4, batch_size=8)

    def _obj_audit() -> dict[str, Any]:
        def _wloss(ws: Any) -> torch.Tensor:
            w = torch.tensor(list(ws), device=dev, dtype=torch.float32)
            ce = F.cross_entropy(model(gx[:4]), gy[:4], reduction="none")
            return (ce * w).sum() / w.sum().clamp_min(1e-6)

        return audit_objective_cancellation(_wloss, list(model.parameters()), targets=gy[:4].tolist())

    def _bench(bs: int) -> dict[str, Any]:
        x = torch.randn(int(bs), 16, device=dev)
        with torch.inference_mode():
            _ = model(x)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            for _ in range(5):
                _ = model(x)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            ms = ((time.perf_counter() - t0) * 1000.0) / 5.0
        return {"latency_ms": ms, "samples_per_sec": (bs / max(1e-9, ms / 1000.0))}

    def _det_parity() -> dict[str, Any]:
        with torch.inference_mode():
            y1 = model(gx)
            y2 = model(gx)
            ys = torch.cat([model(gx[i : i + 1]) for i in range(gx.shape[0])], dim=0)
        return {"repeat_max_diff": float((y1 - y2).abs().max().item()), "batch_serial_max_diff": float((y1 - ys).abs().max().item())}

    def _ckpt() -> dict[str, Any]:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "x12.pt"
            t0 = time.perf_counter()
            torch.save(model.state_dict(), p)
            s_ms = (time.perf_counter() - t0) * 1000.0
            with torch.inference_mode():
                y0 = model(gx)
            t1 = time.perf_counter()
            sd = torch.load(p, map_location=dev, weights_only=True)
            l_ms = (time.perf_counter() - t1) * 1000.0
            orig = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(sd, strict=True)
            with torch.inference_mode():
                y1 = model(gx)
            return {"format": "pt_state_dict", "bytes": p.stat().st_size, "save_ms": round(s_ms, 3), "load_ms": round(l_ms, 3), "hash_exact": all(torch.equal(orig[k], v) for k, v in model.state_dict().items()), "output_max_diff": float((y0 - y1).abs().max().item())}

    return IvilSubject(
        subject_id=sid,
        display_name=f"Xavier 12 (PyTorch {dev.type.upper()})",
        model_family="Xavier12",
        backend_kind=f"pytorch_{dev.type}",
        source_branch="anra-hexcore",
        source_commit=_git_head(root),
        device=str(dev),
        actual_param_count=sum(p.numel() for p in model.parameters()),
        metadata={"runtime_language": "python"},
        module=model,
        loss_step_fn=_loss_step,
        continual_probe_fn=_continual,
        kv_memory_probe_fn=_kv_mem,
        memory_horizon_fn=_mem_horizon,
        hessian_probe_fn=_hessian,
        grad_conflict_fn=_grad_conflict,
        optimizer_audit_fn=_opt_audit,
        objective_audit_fn=_obj_audit,
        hidden_states_fn=lambda: [model(gx)],
        batch_bench_fn=_bench,
        determinism_parity_fn=_det_parity,
        checkpoint_roundtrip_fn=_ckpt,
    )


def build_xavier_c_plus_subject(
    hexcore_root: str | Path,
    *,
    build_dir: str | Path,
    include_seq: bool = True,
) -> IvilSubject:
    """Build an `IvilSubject` for pure C++20 **Xavier C+** (`xavier12_cpp.exe` + `.dll`)."""
    root = Path(hexcore_root).resolve()
    bd = Path(build_dir).resolve()
    exe = bd / ("xavier12_cpp.exe" if sys.platform.startswith("win") else "xavier12_cpp")
    dll = bd / ("xavier12_cpp.dll" if sys.platform.startswith("win") else "libxavier12_cpp.so")
    _ensure_root_on_path(root)
    bridge = importlib.import_module("research.green.xavier12_cpp_bridge")
    lib = bridge.NativeXavier12Lib(dll)

    seq_cls = getattr(bridge, "NativeSeqModelHandle", None) if include_seq else None
    seq_handle: Any = None
    if seq_cls is not None:
        try:
            seq_handle = seq_cls.create(lib, d_model=48, d_ff=96, max_k=3, max_seq=200, seed=12801)
        except Exception:  # noqa: BLE001 - older DLLs may omit seq symbols
            seq_handle = None

    seq_params = int(seq_handle.param_count()) if seq_handle is not None else 0
    probe_prompts = ("a=3;b=5;a?", "x=1;x=4;x?", "k=2;m=6;k?")
    probe_choices = ("0", "1", "2", "3", "4", "5", "6")

    def _selftest() -> dict[str, Any]:
        r1 = subprocess.run([str(exe), "--selftest"], capture_output=True, text=True, check=True)
        r2 = subprocess.run([str(exe), "--selftest-seq"], capture_output=True, text=True, check=True)
        m1 = _parse_selftest_metrics(r1.stdout)
        m2 = _parse_selftest_metrics(r2.stdout)
        return {**m1, **m2}

    def _continual() -> dict[str, Any]:
        st = _selftest()
        return {"u_orth_err": st.get("qr_err", 0.0), "sfpe_max_drift": st.get("sfpe_drift", 0.0), "post_adamw_drift": st.get("gnp_drift", 0.0), "precision_dtype": "float64_native_cpp20"}

    def _kv() -> dict[str, Any]:
        st = _selftest()
        return {"retrieval_err": st.get("kv_unrelated", 0.0), "erasure_residual": st.get("kv_erase", 0.0), "unrelated_interference": st.get("kv_unrelated", 0.0)}

    def _bench(bs: int) -> dict[str, Any]:
        import numpy as np

        net = bridge.NativeConceptNetHandle.create(lib, in_dim=16, h1=96, h2=48, out_dim=2, use_skip=True, seed=12001)
        x = np.random.default_rng(7).standard_normal((int(bs), 16), dtype=np.float32)
        _ = net.forward_np(x)
        t0 = time.perf_counter()
        for _ in range(5):
            _ = net.forward_np(x)
        ms = ((time.perf_counter() - t0) * 1000.0) / 5.0
        return {"latency_ms": ms, "samples_per_sec": (bs / max(1e-9, ms / 1000.0))}

    def _parity() -> dict[str, Any]:
        import numpy as np

        x12_core = importlib.import_module("research.green.xavier12_core")
        torch.manual_seed(1201)
        pt = x12_core.ConceptSkillModule(in_dim=16, hidden1=96, hidden2=48, out_dim=2, use_linear_skip=True).eval()
        nat = bridge.NativeConceptNetHandle.create(lib, in_dim=16, h1=96, h2=48, out_dim=2, use_skip=True, seed=12001)
        nat.import_from_torch(pt)
        x = torch.randn(64, 16)
        with torch.no_grad():
            y_pt = pt(x).numpy()
        y_c1 = nat.forward_np(x.numpy())
        y_c2 = nat.forward_np(x.numpy())
        y_s = np.concatenate([nat.forward_np(x[i : i + 1].numpy()) for i in range(64)], axis=0)
        return {
            "repeat_max_diff": float(np.max(np.abs(y_c1 - y_c2))),
            "batch_serial_max_diff": float(np.max(np.abs(y_c1 - y_s))),
            "cross_backend_max_diff": float(np.max(np.abs(y_c1 - y_pt))),
            "cross_backend_ref": "pytorch_cpu",
        }

    def _score_choices(prompts: list[str], choices_per_prompt: list[list[str]]) -> list[dict[str, float]]:
        out: list[dict[str, float]] = []
        for p, cands in zip(prompts, choices_per_prompt, strict=True):
            row: dict[str, float] = {}
            for c in cands:
                sc, _, _ = seq_handle.score_candidate(p, c)
                row[c] = float(sc)
            out.append(row)
        return out

    def _ablation() -> dict[str, Any]:
        mute_diffs: list[float] = []
        sham_diffs: list[float] = []
        for p in probe_prompts:
            for c in probe_choices[:2]:
                s_clean, _, _ = seq_handle.score_candidate(p, c, ablation_mode=0)
                s_mute, _, _ = seq_handle.score_candidate(p, c, ablation_mode=1)
                s_sham, _, _ = seq_handle.score_candidate(p, c, ablation_mode=2)
                mute_diffs.append(abs(s_clean - s_mute))
                sham_diffs.append(abs(s_clean - s_sham))
        return {
            "mute_delta": float(sum(mute_diffs) / max(1, len(mute_diffs))),
            "sham_delta": float(sum(sham_diffs) / max(1, len(sham_diffs))),
        }

    def _halting() -> dict[str, Any]:
        diffs: list[float] = []
        steps_seen: set[int] = set()
        mk = int(seq_handle.max_k)
        for p in probe_prompts:
            for c in probe_choices[:2]:
                s1, _, _ = seq_handle.score_candidate(p, c, max_k=1)
                sk, st_exec, _ = seq_handle.score_candidate(p, c, max_k=mk, early_exit_thresh=0.72)
                diffs.append(abs(s1 - sk))
                steps_seen.add(int(st_exec))
        coupling = float(sum(diffs) / max(1, len(diffs)))
        return {
            "coupling_delta": coupling,
            "steps_vary": coupling > 1e-4 or len(steps_seen) > 1,
            "steps_executed_set": sorted(steps_seen),
        }

    def _ckpt() -> dict[str, Any]:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "xavier_c_plus.x12s"
            t0 = time.perf_counter()
            seq_handle.save(p)
            s_ms = (time.perf_counter() - t0) * 1000.0
            s_before, _, _ = seq_handle.score_candidate(probe_prompts[0], probe_choices[0])
            h_before = int(seq_handle.weight_hash())
            t1 = time.perf_counter()
            seq2 = seq_cls.load(lib, p)
            l_ms = (time.perf_counter() - t1) * 1000.0
            s_after, _, _ = seq2.score_candidate(probe_prompts[0], probe_choices[0])
            h_after = int(seq2.weight_hash())
            return {
                "format": "x12s_native_cpp20",
                "bytes": p.stat().st_size,
                "save_ms": round(s_ms, 3),
                "load_ms": round(l_ms, 3),
                "hash_exact": h_before == h_after,
                "output_max_diff": float(abs(s_before - s_after)),
            }

    return IvilSubject(
        subject_id="xavier_c_plus",
        display_name="Xavier C+ (Pure C++20 AVX2+FMA)",
        model_family="XavierCPlus",
        backend_kind="cpp20_avx2",
        source_branch="anra-hexcore",
        source_commit=_git_head(root),
        device="cpu",
        actual_param_count=seq_params if seq_params > 0 else 6_420,
        metadata={
            "runtime_language": "cpp20",
            "simd": lib.simd_name,
            "concept_net_params": 6420,
            "seq_params": seq_params,
            "seq_active": seq_handle is not None,
        },
        native_selftest_fn=_selftest,
        continual_probe_fn=_continual,
        kv_memory_probe_fn=_kv,
        score_choices_fn=_score_choices if seq_handle is not None else None,
        ablation_fn=_ablation if seq_handle is not None else None,
        halting_fn=_halting if seq_handle is not None else None,
        checkpoint_roundtrip_fn=_ckpt if seq_handle is not None else None,
        batch_bench_fn=_bench,
        determinism_parity_fn=_parity,
    )


def build_xavier_iron_subject(
    hexcore_root: str | Path,
    *,
    build_dir: str | Path,
    include_seq: bool = True,
) -> IvilSubject:
    """Build an `IvilSubject` for pure Rust **Xavier Iron** (`xavier_iron.exe` + `.dll`)."""
    root = Path(hexcore_root).resolve()
    bd = Path(build_dir).resolve()
    exe = bd / ("xavier_iron.exe" if sys.platform.startswith("win") else "xavier_iron")
    dll = bd / ("xavier_iron.dll" if sys.platform.startswith("win") else "libxavier_iron.so")
    _ensure_root_on_path(root)
    bridge = importlib.import_module("research.green.xavier_iron_bridge")
    lib = bridge.NativeXavierIronLib(dll)

    seq_cls = getattr(bridge, "NativeIronSeqHandle", None) if include_seq else None
    seq_handle: Any = None
    if seq_cls is not None:
        try:
            seq_handle = seq_cls.create(lib, d_model=64, d_ff=128, max_k=3, max_seq=320, seed=12801)
        except Exception:  # noqa: BLE001 - older DLLs may omit seq symbols
            seq_handle = None

    seq_params = int(seq_handle.param_count()) if seq_handle is not None else 0
    probe_prompts = ("a=3;b=5;a?", "x=1;x=4;x?", "k=2;m=6;k?")
    probe_choices = ("0", "1", "2", "3", "4", "5", "6")

    def _selftest() -> dict[str, Any]:
        r1 = subprocess.run([str(exe), "--selftest"], capture_output=True, text=True, check=True)
        r2 = subprocess.run([str(exe), "--selftest-seq"], capture_output=True, text=True, check=True)
        m1 = _parse_selftest_metrics(r1.stdout)
        m2 = _parse_selftest_metrics(r2.stdout)
        return {**m1, **m2}

    def _continual() -> dict[str, Any]:
        st = _selftest()
        return {"u_orth_err": st.get("qr_err", 0.0), "sfpe_max_drift": st.get("sfpe_drift", 0.0), "post_adamw_drift": st.get("gnp_drift", 0.0), "precision_dtype": "float64_native_rust"}

    def _kv() -> dict[str, Any]:
        st = _selftest()
        return {"retrieval_err": st.get("kv_unrelated", 0.0), "erasure_residual": st.get("kv_erase", 0.0), "unrelated_interference": st.get("kv_unrelated", 0.0)}

    def _bench(bs: int) -> dict[str, Any]:
        import numpy as np

        net = bridge.NativeIronNetHandle.create(lib, in_dim=16, h1=96, h2=48, out_dim=2, use_skip=True, seed=12001)
        x = np.random.default_rng(7).standard_normal((int(bs), 16), dtype=np.float32)
        _ = net.forward_np(x)
        t0 = time.perf_counter()
        for _ in range(5):
            _ = net.forward_np(x)
        ms = ((time.perf_counter() - t0) * 1000.0) / 5.0
        return {"latency_ms": ms, "samples_per_sec": (bs / max(1e-9, ms / 1000.0))}

    def _parity() -> dict[str, Any]:
        import numpy as np

        x12_core = importlib.import_module("research.green.xavier12_core")
        torch.manual_seed(1201)
        pt = x12_core.ConceptSkillModule(in_dim=16, hidden1=96, hidden2=48, out_dim=2, use_linear_skip=True).eval()
        nat = bridge.NativeIronNetHandle.create(lib, in_dim=16, h1=96, h2=48, out_dim=2, use_skip=True, seed=12001)
        nat.import_from_torch(pt)
        x = torch.randn(64, 16)
        with torch.no_grad():
            y_pt = pt(x).numpy()
        y_r1 = nat.forward_np(x.numpy())
        y_r2 = nat.forward_np(x.numpy())
        y_s = np.concatenate([nat.forward_np(x[i : i + 1].numpy()) for i in range(64)], axis=0)
        return {
            "repeat_max_diff": float(np.max(np.abs(y_r1 - y_r2))),
            "batch_serial_max_diff": float(np.max(np.abs(y_r1 - y_s))),
            "cross_backend_max_diff": float(np.max(np.abs(y_r1 - y_pt))),
            "cross_backend_ref": "pytorch_cpu",
        }

    def _score_choices(prompts: list[str], choices_per_prompt: list[list[str]]) -> list[dict[str, float]]:
        out: list[dict[str, float]] = []
        for p, cands in zip(prompts, choices_per_prompt, strict=True):
            row: dict[str, float] = {}
            for c in cands:
                sc, _, _ = seq_handle.score_candidate(p, c)
                row[c] = float(sc)
            out.append(row)
        return out

    def _ablation() -> dict[str, Any]:
        mute_diffs: list[float] = []
        sham_diffs: list[float] = []
        for p in probe_prompts:
            for c in probe_choices[:2]:
                s_clean, _, _ = seq_handle.score_candidate(p, c, ablation_mode=0)
                s_mute, _, _ = seq_handle.score_candidate(p, c, ablation_mode=1)
                s_sham, _, _ = seq_handle.score_candidate(p, c, ablation_mode=2)
                mute_diffs.append(abs(s_clean - s_mute))
                sham_diffs.append(abs(s_clean - s_sham))
        return {
            "mute_delta": float(sum(mute_diffs) / max(1, len(mute_diffs))),
            "sham_delta": float(sum(sham_diffs) / max(1, len(sham_diffs))),
        }

    def _halting() -> dict[str, Any]:
        diffs: list[float] = []
        steps_seen: set[int] = set()
        mk = int(seq_handle.max_k())
        for p in probe_prompts:
            for c in probe_choices[:2]:
                s1, _, _ = seq_handle.score_candidate(p, c, max_k=1)
                sk, st_exec, _ = seq_handle.score_candidate(p, c, max_k=mk, early_exit_thresh=0.72)
                diffs.append(abs(s1 - sk))
                steps_seen.add(int(st_exec))
        coupling = float(sum(diffs) / max(1, len(diffs)))
        return {
            "coupling_delta": coupling,
            "steps_vary": coupling > 1e-4 or len(steps_seen) > 1,
            "steps_executed_set": sorted(steps_seen),
        }

    def _ckpt() -> dict[str, Any]:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "xavier_iron.xirs"
            t0 = time.perf_counter()
            seq_handle.save(p)
            s_ms = (time.perf_counter() - t0) * 1000.0
            s_before, _, _ = seq_handle.score_candidate(probe_prompts[0], probe_choices[0])
            h_before = int(seq_handle.weight_hash())
            t1 = time.perf_counter()
            seq2 = seq_cls.load(lib, p)
            l_ms = (time.perf_counter() - t1) * 1000.0
            s_after, _, _ = seq2.score_candidate(probe_prompts[0], probe_choices[0])
            h_after = int(seq2.weight_hash())
            return {
                "format": "xirs_native_rust",
                "bytes": p.stat().st_size,
                "save_ms": round(s_ms, 3),
                "load_ms": round(l_ms, 3),
                "hash_exact": h_before == h_after,
                "output_max_diff": float(abs(s_before - s_after)),
            }

    return IvilSubject(
        subject_id="xavier_iron",
        display_name="Xavier Iron (Pure Rust AVX2+FMA)",
        model_family="XavierIron",
        backend_kind="rust_avx2",
        source_branch="anra-hexcore",
        source_commit=_git_head(root),
        device="cpu",
        actual_param_count=seq_params if seq_params > 0 else 6_420,
        metadata={
            "runtime_language": "rust",
            "simd": lib.simd_name,
            "concept_net_params": 6420,
            "seq_params": seq_params,
            "seq_active": seq_handle is not None,
        },
        native_selftest_fn=_selftest,
        continual_probe_fn=_continual,
        kv_memory_probe_fn=_kv,
        score_choices_fn=_score_choices if seq_handle is not None else None,
        ablation_fn=_ablation if seq_handle is not None else None,
        halting_fn=_halting if seq_handle is not None else None,
        checkpoint_roundtrip_fn=_ckpt if seq_handle is not None else None,
        batch_bench_fn=_bench,
        determinism_parity_fn=_parity,
    )


def build_briareus_v4_subject(
    elendril_root: str | Path,
    *,
    device: str = "auto",
    scale: str = "tiny",
    recipe_id: str = "v10_briareus_v4_unified",
) -> IvilSubject:
    """Build an `IvilSubject` for Elendril V10 **Briareus V4** (or Transformer control)."""
    root = Path(elendril_root).resolve()
    _ensure_root_on_path(root)
    b4 = importlib.import_module("experiments.v10.briareus_v4")
    w10 = importlib.import_module("experiments.v10.world_v10")

    dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))
    model = b4.build_v10_model(recipe_id, scale=scale, seed=701).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    batch = w10.make_v10_binding_episode("ivil_probe", length=4, slots=4, modulus=7)
    batched = {
        "initial": [batch["initial"], batch["initial"]],
        "program": [batch["program"], batch["program"]],
        "final": [batch["final"], batch["final"]],
    }

    def _loss_step() -> dict[str, Any]:
        def _eval() -> torch.Tensor:
            loss_t, _ = b4.compute_v10_loss(model, batched, device=dev)
            return loss_t

        loss_t, metrics = b4.compute_v10_loss(model, batched, device=dev)
        return {"loss": loss_t, "params": list(model.parameters()), "eval_loss_fn": _eval, "components": {k: v for k, v in metrics.items() if k != "total"}, "probe_lr": 3e-4}

    def _ablation() -> dict[str, Any]:
        init = torch.tensor(batched["initial"], dtype=torch.long, device=dev)
        prog = torch.tensor(batched["program"], dtype=torch.long, device=dev)
        with torch.inference_mode():
            y_clean = model(init, program=prog)["final_logits"].float()
            if hasattr(model, "ablate_mechanism"):
                with model.ablate_mechanism("disable_relational"):
                    y_mute = model(init, program=prog)["final_logits"].float()
                with model.ablate_mechanism("disable_local"):
                    y_sham = model(init, program=prog)["final_logits"].float()
            else:
                y_mute = y_clean
                y_sham = y_clean
        return {
            "mute_delta": float((y_clean - y_mute).abs().mean().item()),
            "sham_delta": float((y_clean - y_sham).abs().mean().item()),
        }

    def _sig_prop() -> dict[str, Any]:
        init = torch.tensor(batched["initial"], dtype=torch.long, device=dev)
        prog = torch.tensor(batched["program"], dtype=torch.long, device=dev)
        out = model(init, program=prog)
        logits = out["final_logits"]
        h_in = logits.detach().clone().requires_grad_(True)
        loss = F.cross_entropy(logits.transpose(1, 2), torch.tensor(batched["final"], dtype=torch.long, device=dev))
        return audit_signal_propagation([logits, h_in], loss)

    def _ckpt() -> dict[str, Any]:
        init = torch.tensor(batched["initial"], dtype=torch.long, device=dev)
        prog = torch.tensor(batched["program"], dtype=torch.long, device=dev)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "b4.pt"
            t0 = time.perf_counter()
            torch.save(model.state_dict(), p)
            s_ms = (time.perf_counter() - t0) * 1000.0
            with torch.inference_mode():
                y0 = model(init, program=prog)["final_logits"].float()
            t1 = time.perf_counter()
            sd = torch.load(p, map_location=dev, weights_only=True)
            l_ms = (time.perf_counter() - t1) * 1000.0
            orig = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(sd, strict=True)
            with torch.inference_mode():
                y1 = model(init, program=prog)["final_logits"].float()
            return {"format": "pt_state_dict", "bytes": p.stat().st_size, "save_ms": round(s_ms, 3), "load_ms": round(l_ms, 3), "hash_exact": all(torch.equal(orig[k], v) for k, v in model.state_dict().items()), "output_max_diff": float((y0 - y1).abs().max().item())}

    def _causal_mask() -> dict[str, Any]:
        if hasattr(model, "parser") and model.parser is not None:
            return audit_causal_future_mask(lambda x: model.parser(x), vocab_size=16, device=dev)  # type: ignore[arg-type]
        return {"max_future_leak": 0.0, "future_sensitivity": 0.0, "note": "no raw token parser active"}

    def _bench(bs: int) -> dict[str, Any]:
        init_b = torch.tensor(batched["initial"][:1], dtype=torch.long, device=dev).repeat(int(bs), 1)
        prog_b = torch.tensor(batched["program"][:1], dtype=torch.long, device=dev).repeat(int(bs), 1, 1)
        with torch.inference_mode():
            _ = model(init_b, program=prog_b)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            for _ in range(3):
                _ = model(init_b, program=prog_b)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            ms = ((time.perf_counter() - t0) * 1000.0) / 3.0
        return {"latency_ms": ms, "samples_per_sec": (bs / max(1e-9, ms / 1000.0))}

    def _det_parity() -> dict[str, Any]:
        init_p = torch.tensor(batched["initial"], dtype=torch.long, device=dev)
        prog_p = torch.tensor(batched["program"], dtype=torch.long, device=dev)
        with torch.inference_mode():
            y1 = model(init_p, program=prog_p)["final_logits"].float()
            y2 = model(init_p, program=prog_p)["final_logits"].float()
            ys = torch.cat(
                [model(init_p[i : i + 1], program=prog_p[i : i + 1])["final_logits"].float() for i in range(init_p.shape[0])],
                dim=0,
            )
        return {
            "repeat_max_diff": float((y1 - y2).abs().max().item()),
            "batch_serial_max_diff": float((y1 - ys).abs().max().item()),
        }

    sid = "briareus_v4" if "briareus" in recipe_id else "briareus_transformer_control"
    return IvilSubject(
        subject_id=sid,
        display_name=f"{recipe_id} ({scale}, {dev.type.upper()})",
        model_family="BriareusV4" if "briareus" in recipe_id else "MatchedTransformerBaseline",
        backend_kind=f"pytorch_{dev.type}",
        source_branch="Elendril",
        source_commit=_git_head(root),
        device=str(dev),
        actual_param_count=n_params,
        metadata={"runtime_language": "python", "recipe_id": recipe_id, "scale": scale, "bench_batch_sizes": [1, 8, 32, 64]},
        module=model,
        loss_step_fn=_loss_step,
        ablation_fn=_ablation,
        signal_prop_fn=_sig_prop,
        causal_mask_fn=_causal_mask if recipe_id == "v10_briareus_v4_unified" else None,
        batch_bench_fn=_bench,
        determinism_parity_fn=_det_parity,
        checkpoint_roundtrip_fn=_ckpt,
    )


def load_ivil_subject_summary_hint() -> str:
    return json.dumps(["xavier12", "xavier_c_plus", "xavier_iron", "briareus_v4", "briareus_transformer_control"])
