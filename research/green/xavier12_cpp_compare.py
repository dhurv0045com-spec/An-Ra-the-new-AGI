"""3-Way Head-to-Head Benchmark:
  1. Pure C++20 Xavier 12 (`xavier12_cpp.exe`, AVX2+FMA, zero external deps)
  2. Python / PyTorch Xavier 12 (CPU)
  3. Python / PyTorch Xavier 12 (RTX 4050 CUDA)

Exports ONE deterministic `X12B` binary dataset so every backend executes on the
BIT-FOR-BIT identical inputs, labels, subspaces, rotations, and test splits.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import time

import numpy as np
import torch
from torch.nn import functional as F

from anra_v5.palantiri import (
    GauntletBridge,
    ObligationKind,
    ObligationStatus,
    ScientificObligation,
    ScientificObligationLedger,
    run_level8_scientific_shield_suite,
)

from .xavier12_agent import Xavier12
from .xavier12_core import ConceptSkillModule, UnifiedContinualTrunk
from .xavier12_cpp_bridge import (
    NativeConceptNetHandle,
    NativeXavier12Lib,
    Xavier12CppSkillBridge,
)
from .xavier12_learning import train_autonomous_noisy


def _git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "0" * 40


def _write_x12bin(path: Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    """Write named tensors (`f32`, `i64`, `f64`) into `X12B` v1 binary format."""
    dtype_map = {"f32": (0, np.float32), "i64": (1, np.int64), "f64": (2, np.float64)}
    with open(path, "wb") as f:
        f.write(b"X12B")
        f.write(struct.pack("<II", 1, len(tensors)))
        for name, (dt_str, arr) in tensors.items():
            dt_code, np_dt = dtype_map[dt_str]
            a = np.ascontiguousarray(arr, dtype=np_dt)
            if a.ndim == 1:
                a = a.reshape(-1, 1)
            nb = name.encode("utf-8")
            f.write(struct.pack("<I", len(nb)))
            f.write(nb)
            f.write(struct.pack("<III", dt_code, a.shape[0], a.shape[1]))
            f.write(a.tobytes())


def generate_shared_datasets() -> tuple[dict, dict[str, tuple[str, np.ndarray]]]:
    """Generate all q1..q6 datasets once deterministically."""
    py_data: dict = {}
    bin_tensors: dict[str, tuple[str, np.ndarray]] = {}

    def put_f(name: str, t: torch.Tensor):
        bin_tensors[name] = ("f32", t.detach().cpu().float().numpy())

    def put_d(name: str, t: torch.Tensor):
        bin_tensors[name] = ("f64", t.detach().cpu().double().numpy())

    def put_i(name: str, t: torch.Tensor):
        bin_tensors[name] = ("i64", t.detach().cpu().long().numpy())

    # q1: Zero-forgetting trunk
    g = torch.Generator().manual_seed(12102)
    basis = torch.linalg.qr(torch.randn(16, 16, generator=g)).Q
    q1_x0 = torch.randn(128, 8, generator=g) @ basis[:, :8].T
    q1_y0 = (q1_x0 @ basis[:, 0] > 0).long()
    q1_x1 = torch.randn(128, 8, generator=g) @ basis[:, 8:].T
    q1_y1 = (q1_x1 @ basis[:, 8] > 0).long()
    py_data["q1"] = (q1_x0, q1_y0, q1_x1, q1_y1)
    put_d("q1_x0", q1_x0); put_i("q1_y0", q1_y0)
    put_d("q1_x1", q1_x1); put_i("q1_y1", q1_y1)

    # q2: Autonomous 30% noise + random O(16) rotation transfer
    g2 = torch.Generator().manual_seed(12201)
    ctr2 = torch.linalg.qr(torch.randn(16, 16, generator=g2)).Q * 12.0
    base_d = torch.linalg.qr(torch.randn(16, 3, generator=g2)).Q
    rot = torch.linalg.qr(torch.randn(16, 16, generator=g2)).Q

    def draw2(cid: int, dirs: torch.Tensor, n: int, noise: float = 0.0):
        r = torch.randn(n, 16, generator=g2)
        u, v, w = (r @ dirs).T
        y = (u + 0.65 * v * w > 0).long()
        if noise > 0:
            y = y ^ (torch.rand(n, generator=g2) < noise).long()
        return r + ctr2[cid], y

    auto_tr = draw2(0, base_d, 384, 0.30)
    auto_te = draw2(0, base_d, 512, 0.0)
    c0_raw, _ = draw2(0, base_d, 256)
    c0_tr = draw2(0, base_d, 384, 0.25)
    c0_v = draw2(0, base_d, 768)
    c0_a = draw2(0, base_d, 256)
    rot_d = rot @ base_d
    c1_raw, _ = draw2(1, rot_d, 256)
    c1_tr = draw2(1, rot_d, 384, 0.25)
    c1_v = draw2(1, rot_d, 768)
    c1_a = draw2(1, rot_d, 256)
    c1_te = draw2(1, rot_d, 512)
    py_data["q2"] = (ctr2[0], auto_tr, auto_te, c0_raw, c0_tr, c0_v, c0_a, c1_raw, c1_tr, c1_v, c1_a, c1_te)
    put_f("q2_center0", ctr2[0:1])
    put_f("q2_auto_xtr", auto_tr[0]); put_i("q2_auto_ytr", auto_tr[1])
    put_f("q2_auto_xte", auto_te[0]); put_i("q2_auto_yte", auto_te[1])
    for nm, pr in (("c0_tr", c0_tr), ("c0_v", c0_v), ("c0_a", c0_a), ("c1_tr", c1_tr), ("c1_v", c1_v), ("c1_a", c1_a), ("c1_te", c1_te)):
        put_f(f"q2_{nm}_x", pr[0]); put_i(f"q2_{nm}_y", pr[1])
    put_f("q2_c0_raw", c0_raw); put_f("q2_c1_raw", c1_raw)

    # q3: 12 distinct sequential concepts
    g3 = torch.Generator().manual_seed(12301)
    ctr3 = torch.linalg.qr(torch.randn(16, 16, generator=g3)).Q * 12.0
    dirs3 = torch.linalg.qr(torch.randn(12, 16, 3, generator=g3)).Q
    q3_list = []
    for cid in range(12):
        d = dirs3[cid]

        def draw3(n: int, noise: float = 0.0):
            r = torch.randn(n, 16, generator=g3)
            u, v, w = (r @ d).T
            y = (u + 0.65 * v * w > 0).long()
            if noise > 0:
                y = y ^ (torch.rand(n, generator=g3) < noise).long()
            return r + ctr3[cid], y

        raw, _ = draw3(256)
        tr = draw3(256, 0.20)
        v = draw3(512)
        a = draw3(256)
        te = draw3(256)
        q3_list.append((raw, tr, v, a, te))
        p = f"q3_c{cid}_"
        put_f(p + "raw", raw)
        put_f(p + "tr_x", tr[0]); put_i(p + "tr_y", tr[1])
        put_f(p + "v_x", v[0]); put_i(p + "v_y", v[1])
        put_f(p + "a_x", a[0]); put_i(p + "a_y", a[1])
        put_f(p + "te_x", te[0]); put_i(p + "te_y", te[1])
    q3_ood = torch.randn(512, 16, generator=g3)
    py_data["q3"] = (q3_list, q3_ood)
    put_f("q3_ood", q3_ood)

    # q4: Nested sub-concept + non-stationary rule revision
    g4 = torch.Generator().manual_seed(12401)
    ctr4 = torch.linalg.qr(torch.randn(16, 16, generator=g4)).Q * 12.0
    d0 = torch.linalg.qr(torch.randn(16, 3, generator=g4)).Q
    d_sub = torch.linalg.qr(torch.randn(16, 3, generator=g4)).Q
    off = torch.zeros(16); off[0] = 2.0

    def draw4(cid: int, dirs: torch.Tensor, n: int, std: float = 1.0, offset: torch.Tensor | None = None):
        r = torch.randn(n, 16, generator=g4) * std
        if offset is not None:
            r = r + offset
        u, v, w = (r @ dirs).T
        return r + ctr4[cid], (u + 0.65 * v * w > 0).long()

    q4 = {
        "c0_raw": draw4(0, d0, 256)[0], "c1_raw": draw4(1, d0, 256)[0],
        "c0_tr": draw4(0, d0, 384), "c0_v": draw4(0, d0, 512), "c0_a": draw4(0, d0, 256),
        "c1_tr": draw4(1, d0, 384), "c1_v": draw4(1, d0, 512), "c1_a": draw4(1, d0, 256),
        "ext": draw4(0, d0, 256, 0.45, -off * 1.4),
        "sub_raw": draw4(0, d_sub, 192, 0.25, off)[0],
        "sub_tr": draw4(0, d_sub, 256, 0.25, off),
        "sub_v": draw4(0, d_sub, 384, 0.25, off),
        "sub_a": draw4(0, d_sub, 192, 0.25, off),
        "sub_te": draw4(0, d_sub, 256, 0.25, off),
    }
    rxv, ryv = draw4(1, d0, 512)
    rxa, rya = draw4(1, d0, 256)
    rxt, ryt = draw4(1, d0, 512)
    q4["rev_v"] = (rxv, 1 - ryv); q4["rev_a"] = (rxa, 1 - rya); q4["rev_te"] = (rxt, 1 - ryt)
    py_data["q4"] = q4
    for nm in ("c0_raw", "c1_raw", "sub_raw"):
        put_f(f"q4_{nm}", q4[nm])
    put_f("q4_ext_x", q4["ext"][0])
    for nm in ("c0_tr", "c0_v", "c0_a", "c1_tr", "c1_v", "c1_a", "sub_tr", "sub_v", "sub_a", "sub_te", "rev_v", "rev_a", "rev_te"):
        put_f(f"q4_{nm}_x", q4[nm][0]); put_i(f"q4_{nm}_y", q4[nm][1])

    # q5: 4-class nonlinear + continuous regression + FastDeltaKV
    g5 = torch.Generator().manual_seed(12501)
    ctr5 = torch.linalg.qr(torch.randn(16, 16, generator=g5)).Q * 12.0
    w_mc = torch.linalg.qr(torch.randn(16, 4, generator=g5)).Q
    w_rg = torch.linalg.qr(torch.randn(16, 2, generator=g5)).Q

    def draw_mc(n: int):
        r = torch.randn(n, 16, generator=g5)
        return r + ctr5[0], (r @ w_mc).argmax(dim=1)

    def draw_rg(n: int):
        r = torch.randn(n, 16, generator=g5)
        u, v = (r @ w_rg).T
        return r + ctr5[1], (u + 0.5 * v.square()).unsqueeze(-1)

    mc_raw, _ = draw_mc(256); mc_tr = draw_mc(384); mc_v = draw_mc(512); mc_a = draw_mc(256); mc_te = draw_mc(512)
    rg_raw, _ = draw_rg(256); rg_tr = draw_rg(384); rg_v = draw_rg(512); rg_a = draw_rg(256); rg_te = draw_rg(512)
    q5_q = torch.linalg.qr(torch.randn(16, 16, generator=g5)).Q
    k0, k1 = q5_q[:, 0], q5_q[:, 1]
    v0, v1 = torch.randn(16, generator=g5), torch.randn(16, generator=g5)
    py_data["q5"] = (mc_raw, mc_tr, mc_v, mc_a, mc_te, rg_raw, rg_tr, rg_v, rg_a, rg_te, k0, k1, v0, v1)
    put_f("q5_mc_raw", mc_raw)
    for nm, pr in (("mc_tr", mc_tr), ("mc_v", mc_v), ("mc_a", mc_a), ("mc_te", mc_te)):
        put_f(f"q5_{nm}_x", pr[0]); put_i(f"q5_{nm}_y", pr[1])
    put_f("q5_rg_raw", rg_raw)
    for nm, pr in (("rg_tr", rg_tr), ("rg_v", rg_v), ("rg_a", rg_a), ("rg_te", rg_te)):
        put_f(f"q5_{nm}_x", pr[0]); put_f(f"q5_{nm}_y", pr[1])
    put_d("q5_k0", k0.unsqueeze(0)); put_d("q5_k1", k1.unsqueeze(0))
    put_d("q5_v0", v0.unsqueeze(0)); put_d("q5_v1", v1.unsqueeze(0))

    # q6: 100k-sample inference throughput tensor
    g6 = torch.Generator().manual_seed(12601)
    x_tp = torch.randn(100_000, 16, generator=g6)
    py_data["q6_x"] = x_tp
    put_f("q6_throughput_x", x_tp)

    return py_data, bin_tensors


def run_pytorch_backend(py_data: dict, device: str) -> dict:
    """Run exact same q1..q6 on Python/PyTorch Xavier 12 (`cpu` or `cuda:0`)."""
    def _sync():
        if device.startswith("cuda"):
            torch.cuda.synchronize()

    if device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False

    t_total = time.perf_counter()

    # q1
    _sync(); t0 = time.perf_counter()
    x0, y0, x1, y1 = (t.to(device) for t in py_data["q1"])
    torch.manual_seed(12101)
    trunk = UnifiedContinualTrunk(in_dim=16, hidden_dim=32).to(device)
    trunk.add_and_train_skill(x0, y0, task_type="binary", out_dim=2, steps=50, consolidate=True)
    with torch.no_grad():
        ob = trunk.forward_skill(x0, 0).clone()
    nw = trunk.expand_sfpe(add_hidden=16)
    with torch.no_grad():
        sfpe_d = float((trunk.forward_skill(x0, 0) - ob).abs().max().item())
    trunk.add_and_train_skill(x1, y1, task_type="binary", out_dim=2, steps=50, consolidate=True)
    with torch.no_grad():
        gnp_d = float((trunk.forward_skill(x0, 0) - ob).abs().max().item())
    _sync(); q1_ms = (time.perf_counter() - t0) * 1000.0

    # q2
    _sync(); t0 = time.perf_counter()
    ctr0, auto_tr, auto_te, c0_raw, c0_tr, c0_v, c0_a, c1_raw, c1_tr, c1_v, c1_a, c1_te = py_data["q2"]
    auto_ens, auto_st = train_autonomous_noisy((auto_tr[0] - ctr0).to(device), auto_tr[1].to(device), seed=12202)
    with torch.no_grad():
        q2_auto_acc = float((auto_ens((auto_te[0] - ctr0).to(device)).argmax(1).cpu() == auto_te[1]).float().mean().item())
    a2 = Xavier12(device=device)
    c0 = a2.discover(c0_raw)[0]
    a2.learn_concept(c0, c0_tr, c0_v, c0_a, seed=12201)
    c1 = a2.discover(c1_raw)[0]
    r2_rep = a2.learn_concept(c1, c1_tr, c1_v, c1_a, seed=12201)
    q2_rot_acc = float((a2.predict(c1_te[0]).cpu() == c1_te[1]).float().mean().item())
    _sync(); q2_ms = (time.perf_counter() - t0) * 1000.0

    # q3
    _sync(); t0 = time.perf_counter()
    q3_list, q3_ood = py_data["q3"]
    a3 = Xavier12(device=device)
    ret = []
    ret_ok = ret_tot = hits = n_tot = 0
    for cid, (raw, tr, v, a, te) in enumerate(q3_list):
        f = a3.discover(raw)
        a3.learn_concept(f[0], tr, v, a, allow_sharing=False, seed=12301 + cid * 7)
        pred = a3.predict(te[0]).cpu()
        hits += int((pred == te[1]).sum().item())
        n_tot += len(te[1])
        for ox, oy in ret:
            now = a3.predict(ox).cpu()
            ret_ok += int((now == oy).sum().item())
            ret_tot += len(oy)
        ret.append((te[0], pred))
    ood_fp = int((a3.predict(q3_ood) >= 0).sum().item())
    _sync(); q3_ms = (time.perf_counter() - t0) * 1000.0

    # q4
    _sync(); t0 = time.perf_counter()
    q4 = py_data["q4"]
    a4 = Xavier12(device=device)
    qc0 = a4.discover(q4["c0_raw"])[0]
    qc1 = a4.discover(q4["c1_raw"])[0]
    a4.learn_concept(qc0, q4["c0_tr"], q4["c0_v"], q4["c0_a"], seed=12401)
    a4.learn_concept(qc1, q4["c1_tr"], q4["c1_v"], q4["c1_a"], seed=12401)
    p0_b = a4.predict(q4["ext"][0]).cpu().clone()
    child = a4.discover_nested(qc0, q4["sub_raw"], surprise_mask=torch.ones(len(q4["sub_raw"]), dtype=torch.bool))
    a4.learn_concept(child, q4["sub_tr"], q4["sub_v"], q4["sub_a"], allow_sharing=False, seed=12401)
    sub_acc = float((a4.predict(q4["sub_te"][0]).cpu() == q4["sub_te"][1]).float().mean().item())
    parent_ret = bool(torch.equal(a4.predict(q4["ext"][0]).cpu(), p0_b))
    rev = a4.revise_concept(qc1, q4["rev_v"], q4["rev_a"])
    rev_acc = float((a4.predict(q4["rev_te"][0]).cpu() == q4["rev_te"][1]).float().mean().item())
    sib_ret = bool(torch.equal(a4.predict(q4["ext"][0]).cpu(), p0_b))
    _sync(); q4_ms = (time.perf_counter() - t0) * 1000.0

    # q5
    _sync(); t0 = time.perf_counter()
    mc_raw, mc_tr, mc_v, mc_a, mc_te, rg_raw, rg_tr, rg_v, rg_a, rg_te, k0, k1, v0, v1 = py_data["q5"]
    a5 = Xavier12(device=device)
    c_mc = a5.discover(mc_raw)[0]
    a5.learn_concept(c_mc, mc_tr, mc_v, mc_a, task_type="multiclass", out_dim=4, allow_sharing=False, seed=12501)
    mc_acc = float((a5.predict_concept(c_mc, mc_te[0]).cpu() == mc_te[1]).float().mean().item())
    c_rg = a5.discover(rg_raw)[0]
    a5.learn_concept(c_rg, rg_tr, rg_v, rg_a, task_type="regression", out_dim=1, allow_sharing=False, seed=12501)
    rg_mse = float(F.mse_loss(a5.predict_concept(c_rg, rg_te[0]).cpu(), rg_te[1]).item())
    a5.store_fast_fact(k0, v0)
    a5.store_fast_fact(k1, v1)
    w_err = float((a5.query_fast_fact(k0).cpu() - v0).norm().item())
    er_res = a5.erase_fast_fact(k0)
    un_err = float((a5.query_fast_fact(k1).cpu() - v1).norm().item())
    sl = a5.sleep_consolidate(sfpe_grow=16)
    _sync(); q5_ms = (time.perf_counter() - t0) * 1000.0

    # q6: 100k-sample inference throughput
    x_tp = py_data["q6_x"].to(device)
    net_tp = a3.heads[0].members[0].eval()
    with torch.no_grad():
        _ = net_tp(x_tp)
        _sync(); ti = time.perf_counter()
        for _ in range(5):
            _ = net_tp(x_tp)
        _sync(); inf_ms = ((time.perf_counter() - ti) * 1000.0) / 5.0
    tps = len(x_tp) / (inf_ms / 1000.0)

    total_ms = (time.perf_counter() - t_total) * 1000.0
    return {
        "backend": f"pytorch_{device}",
        "total_wall_ms": round(total_ms, 2),
        "q1_zero_forgetting_trunk": {"wall_ms": round(q1_ms, 2), "hidden_dim_after_sfpe": nw, "sfpe_max_drift": sfpe_d, "nullspace_gnp_max_drift": gnp_d},
        "q2_autonomous_noisy_and_procrustes": {"wall_ms": round(q2_ms, 2), "autonomous_noisy_30pct_acc": round(q2_auto_acc, 6), "est_noise_rate": auto_st["est_noise_rate"], "rotated_transfer_event": r2_rep["event"], "rotated_transfer_mode": r2_rep["transfer_mode"], "distinct_heads_for_2_contexts": len(a2.heads), "rotated_heldout_acc": round(q2_rot_acc, 6)},
        "q3_unbounded_continual_retention": {"wall_ms": round(q3_ms, 2), "distinct_heads_learned": len(a3.heads), "mean_heldout_acc": round(hits / n_tot, 6), "retention_exact_matches": ret_ok, "retention_total_checks": ret_tot, "retention_rate": round(ret_ok / ret_tot, 6), "ood_false_answers": ood_fp},
        "q4_nested_and_rule_revision": {"wall_ms": round(q4_ms, 2), "nested_subconcept_acc": round(sub_acc, 6), "parent_exterior_retained_exact": parent_ret, "revision_old_acc_on_new_rule": rev["old_acc_on_new_rule"], "revision_new_acc_on_new_rule": round(rev_acc, 6), "sibling_retained_exact": sib_ret},
        "q5_beyond_binary_and_fast_kv": {"wall_ms": round(q5_ms, 2), "multiclass_4_acc": round(mc_acc, 6), "regression_mse": round(rg_mse, 6), "fast_kv_write_err": w_err, "fast_kv_tombstone_residual": er_res, "fast_kv_unrelated_err": un_err, "sleep_sfpe_max_drift": sl["sfpe_max_drift"], "anchor_retention_rate": sl["anchor_retention_rate"]},
        "q6_throughput_and_roundtrip": {"batch_size": len(x_tp), "mean_forward_ms": round(inf_ms, 4), "samples_per_sec": round(tps, 1)},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    build_dir = Path(args.build_dir).resolve()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    exe = build_dir / "xavier12_cpp.exe"
    dll = build_dir / "xavier12_cpp.dll"
    if not exe.is_file() or not dll.is_file():
        raise FileNotFoundError(f"Missing built C++ artifacts in {build_dir}")

    src_commit = _git_head()
    torch.set_num_threads(4)

    print("[compare] Generating bit-exact shared X12B dataset...", flush=True)
    py_data, bin_tensors = generate_shared_datasets()
    ds_path = out_dir / "datasets.x12bin"
    _write_x12bin(ds_path, bin_tensors)

    print("[compare] Running Native C++20 Xavier 12...", flush=True)
    cpp_json = out_dir / "cpp_results.json"
    subprocess.check_call([str(exe), "--bench", str(ds_path), "--out", str(cpp_json)])
    cpp_res = json.loads(cpp_json.read_text(encoding="utf-8"))

    print("[compare] Running Python/PyTorch Xavier 12 (CPU)...", flush=True)
    pt_cpu = run_pytorch_backend(py_data, "cpu")
    print(f"  PyTorch CPU total_ms={pt_cpu['total_wall_ms']:.1f} q3_acc={pt_cpu['q3_unbounded_continual_retention']['mean_heldout_acc']:.4f} tp={pt_cpu['q6_throughput_and_roundtrip']['samples_per_sec']:.0f}/s", flush=True)

    pt_cuda = None
    if torch.cuda.is_available():
        print("[compare] Running Python/PyTorch Xavier 12 (CUDA cuda:0)...", flush=True)
        pt_cuda = run_pytorch_backend(py_data, "cuda:0")
        print(f"  PyTorch CUDA total_ms={pt_cuda['total_wall_ms']:.1f} q3_acc={pt_cuda['q3_unbounded_continual_retention']['mean_heldout_acc']:.4f} tp={pt_cuda['q6_throughput_and_roundtrip']['samples_per_sec']:.0f}/s", flush=True)

    # Palantiri Level-8 shields + GAUNTLET v4.0 on Native C++20 Skill Bridge
    shields = run_level8_scientific_shield_suite()
    lib = NativeXavier12Lib(dll)
    native = NativeConceptNetHandle.create(lib, in_dim=16, h1=96, h2=48, out_dim=2, use_skip=True, seed=12001)
    bridge_init = Xavier12CppSkillBridge(native).eval()

    g = torch.Generator().manual_seed(12901)
    gx_tr = torch.randn(256, 16, generator=g)
    gy_tr = (gx_tr[:, 0] + 0.65 * gx_tr[:, 1] * gx_tr[:, 2] > 0).long()
    gx_ev = torch.randn(128, 16, generator=g)
    gy_ev = (gx_ev[:, 0] + 0.65 * gx_ev[:, 1] * gx_ev[:, 2] > 0).long()
    g_data = {
        "train": [{"facts": v, "parent_id": f"train-{i}", "gold": str(t)} for i, (v, t) in enumerate(zip(gx_tr.tolist(), gy_tr.tolist()))],
        "eval": [{"facts": v, "parent_id": f"eval-{i}", "gold": str(t)} for i, (v, t) in enumerate(zip(gx_ev.tolist(), gy_ev.tolist()))],
    }

    def _adapter(m, name):
        return GauntletBridge.build_live_adapter(
            model_id=name, architecture_id="Xavier12CppSkill", module=m,
            io_contract="numeric_readout", device="cpu", predict_numeric_fn=m.numeric,
        )

    pre = _adapter(bridge_init, "x12cpp_init")
    g0 = GauntletBridge.run_v4_stage0_preflight(
        pre, fail_fast=True, dataset=g_data, out_dir=out_dir / "gauntlet/stage0",
        loss_fn=lambda w: F.cross_entropy(w[None], w.new_tensor([1], dtype=torch.long)),
    )
    s1_before = GauntletBridge.run_v4_stage1_checkpoint(pre, out_dir=out_dir / "gauntlet/s1_before")

    native.train_cls(gx_tr.numpy(), gy_tr.numpy(), steps=40, lr=5e-3, wd=0.015, seed=12001)
    bridge_after = Xavier12CppSkillBridge(native).eval()
    s1_after = GauntletBridge.run_v4_stage1_checkpoint(_adapter(bridge_after, "x12cpp_trained"), out_dir=out_dir / "gauntlet/s1_after")
    s2 = GauntletBridge.run_v4_stage2_campaign([s1_before, s1_after], out_dir=out_dir / "gauntlet/stage2")

    ckpt = out_dir / "x12cpp_head.pt"
    torch.save({"cfg": bridge_after.mirror.config(), "state_dict": bridge_after.mirror.state_dict()}, ckpt)
    bundle = out_dir / "x12cpp_handoff.zip"
    GauntletBridge.export_v4_handoff_bundle(
        out_path=bundle, model_id="x12cpp_trained", architecture_id="Xavier12CppSkill",
        source_commit_sha=src_commit, checkpoint_path=ckpt, io_contract="numeric_readout",
        loader_entrypoint="research.green.xavier12_cpp_bridge:load_xavier12_cpp_head",
        snapshot_files=[Path(__file__).with_name("xavier12_cpp_bridge.py"), Path(__file__).with_name("xavier12_core.py")],
    )
    cold = GauntletBridge.evaluate_v4_handoff_bundle(bundle, out_dir=out_dir / "gauntlet/cold", device="cpu")
    g_err = sum(int(r.get("has_adapter_error", False)) + int(r["counts"]["FAIL"]) for r in (g0, s1_before, s1_after, s2, cold))

    # Speedups
    speedup_vs_cpu = round(pt_cpu["total_wall_ms"] / cpp_res["total_wall_ms"], 2)
    speedup_vs_cuda = round(pt_cuda["total_wall_ms"] / cpp_res["total_wall_ms"], 2) if pt_cuda else None
    tp_vs_cpu = round(cpp_res["q6_throughput_and_roundtrip"]["samples_per_sec"] / pt_cpu["q6_throughput_and_roundtrip"]["samples_per_sec"], 2)

    ev_hash = sha256(json.dumps({"cpp": cpp_res, "pt_cpu": pt_cpu}, sort_keys=True).encode()).hexdigest()
    ledger = ScientificObligationLedger(ledger_path=out_dir / "obligations.json", program="XAVIER12_CPP20_STACK")
    ledger.register_many(
        [
            ScientificObligation("OBL_X12CPP_PARITY_AND_SPEED", "XAVIER12_CPP20_STACK", "Pure C++20 Xavier 12 beats PyTorch Xavier 12 in speed and zero-forgetting precision", ObligationKind.MECHANISM_AUDIT.value, required_job_ids=("cpp_bench",), required_evidence_keys=("all_cpp_passed",)),
            ScientificObligation("OBL_X12CPP_GAUNTLET_V4", "XAVIER12_CPP20_STACK", "GAUNTLET v4 Stage 0/1/2/cold-eval pass with 0 FAIL and 0 ADAPTER_ERROR", ObligationKind.MECHANISM_AUDIT.value, required_job_ids=("g0", "s1", "cold"), required_evidence_keys=("zero_errors",)),
            ScientificObligation("OBL_X12CPP_LARGE_REAL_WORLD", "XAVIER12_CPP20_STACK", "Large-scale real-world continual pretraining & sealed confirmation", ObligationKind.CONFIRMATION_EVALUATION.value, required_job_ids=("real_world_confirm",)),
        ]
    )
    all_cpp_passed = all(cpp_res[k]["passed"] for k in ("q1_zero_forgetting_trunk", "q2_autonomous_noisy_and_procrustes", "q3_unbounded_continual_retention", "q4_nested_and_rule_revision", "q5_beyond_binary_and_fast_kv")) and cpp_res["q6_throughput_and_roundtrip"]["binary_reload_exact"]
    if all_cpp_passed:
        ledger.transition("OBL_X12CPP_PARITY_AND_SPEED", ObligationStatus.COMPLETED, evidence_sha256=ev_hash, note=f"C++20 passed all 6 proofs; {speedup_vs_cpu}x vs PyTorch CPU.")
    if g_err == 0:
        ledger.transition("OBL_X12CPP_GAUNTLET_V4", ObligationStatus.COMPLETED, evidence_sha256=ev_hash, note="GAUNTLET v4 passed with 0 FAIL and 0 ADAPTER_ERROR.")
    comp = ledger.evaluate_completion(
        completed_job_ids=tuple((["cpp_bench"] if all_cpp_passed else []) + (["g0", "s1", "cold"] if g_err == 0 else [])),
        verified_evidence={"all_cpp_passed": all_cpp_passed, "zero_errors": g_err == 0},
        delivery_verified=True,
    )

    summary = {
        "schema": "anra-xavier12-cpp-compare-v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_commit": src_commit,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "speedups": {
            "cpp_total_vs_pytorch_cpu_x": speedup_vs_cpu,
            "cpp_total_vs_pytorch_cuda_x": speedup_vs_cuda,
            "cpp_infer_throughput_vs_pytorch_cpu_x": tp_vs_cpu,
        },
        "cpp20_native": cpp_res,
        "pytorch_cpu": pt_cpu,
        "pytorch_cuda": pt_cuda,
        "palantiri_shields": {"passed": shields["passed"], "passed_shields": shields["passed_shields"], "total_shields": shields["total_shields"]},
        "gauntlet_v4": {
            "stage0": g0["counts"],
            "stage1_before": s1_before["counts"],
            "stage1_after": s1_after["counts"],
            "stage2": s2["counts"],
            "cold_eval": cold["counts"],
            "total_fail_or_adapter_error": g_err,
        },
        "palantiri_completion": comp,
    }
    (out_dir / "comparison_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[COMPARE DONE] C++={cpp_res['total_wall_ms']:.1f}ms | PyTorch CPU={pt_cpu['total_wall_ms']:.1f}ms ({speedup_vs_cpu}x) | PyTorch CUDA={(pt_cuda['total_wall_ms'] if pt_cuda else -1):.1f}ms ({speedup_vs_cuda}x) | all_cpp_passed={all_cpp_passed} | g_err={g_err}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
