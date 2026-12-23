"""Xavier 12 Standalone Continual-Intelligence Qualification Suite.

Verifies all 5 core Xavier 12 capabilities + Palantiri Level-8 shields + GAUNTLET v4.0
Stage 0 / Stage 1 / Stage 2 / cold-rescore handoff bundle (no slow legacy comparison):
  q1_zero_forgetting_trunk: exact SFPE zero-drift growth + NullspaceGNP orthogonality
  q2_autonomous_noisy_and_procrustes: 30% label-noise self-correction + random O(16) rotation reuse
  q3_unbounded_continual_retention: 12 distinct sequential concepts with 100.0% exact retention
  q4_nested_and_rule_revision: nested sub-concept + non-stationary rule revision with exact sibling retention
  q5_beyond_binary_and_fast_kv: 4-class nonlinear + regression + FastDeltaKV tombstone + sleep consolidation
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time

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
from .xavier12_learning import train_autonomous_noisy


def _git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "0" * 40


def q1_zero_forgetting_trunk(device: str) -> dict:
    """Exact SFPE zero-drift expansion + NullspaceGNP zero-forgetting on shared trunk."""
    torch.manual_seed(12101)
    trunk = UnifiedContinualTrunk(in_dim=16, hidden_dim=32).to(device)
    g = torch.Generator().manual_seed(12102)
    basis = torch.linalg.qr(torch.randn(16, 16, generator=g)).Q
    x0 = (torch.randn(128, 8, generator=g) @ basis[:, :8].T).to(device)
    y0 = (x0 @ basis[:, 0].to(device) > 0).long()
    trunk.add_and_train_skill(x0, y0, task_type="binary", out_dim=2, steps=50, consolidate=True)
    with torch.no_grad():
        out0_before = trunk.forward_skill(x0, 0).clone()

    new_w = trunk.expand_sfpe(add_hidden=16)
    with torch.no_grad():
        sfpe_drift = float((trunk.forward_skill(x0, 0) - out0_before).abs().max().item())

    x1 = (torch.randn(128, 8, generator=g) @ basis[:, 8:].T).to(device)
    y1 = (x1 @ basis[:, 8].to(device) > 0).long()
    trunk.add_and_train_skill(x1, y1, task_type="binary", out_dim=2, steps=50, consolidate=True)
    with torch.no_grad():
        null_drift = float((trunk.forward_skill(x0, 0) - out0_before).abs().max().item())

    return {
        "hidden_dim_after_sfpe": new_w,
        "sfpe_max_drift": sfpe_drift,
        "nullspace_gnp_max_drift": null_drift,
        "passed": (sfpe_drift < 1e-5) and (null_drift < 1e-5),
    }


def q2_autonomous_noisy_and_procrustes(device: str) -> dict:
    """Autonomous 30% noisy-label self-correction (0 clean labels) + rotated skill transfer."""
    g = torch.Generator().manual_seed(12201)
    centers = torch.linalg.qr(torch.randn(16, 16, generator=g)).Q * 12.0
    base_dirs = torch.linalg.qr(torch.randn(16, 3, generator=g)).Q
    rot = torch.linalg.qr(torch.randn(16, 16, generator=g)).Q

    def draw(cid: int, dirs: torch.Tensor, n: int, noise: float = 0.0):
        r = torch.randn(n, 16, generator=g)
        u, v, w = (r @ dirs).T
        y = (u + 0.65 * v * w > 0).long()
        if noise > 0:
            y = y ^ (torch.rand(n, generator=g) < noise).long()
        return r + centers[cid], y

    # Pure autonomous learning on 30% label corruption (zero clean labels!)
    x_tr, y_tr = draw(0, base_dirs, 384, noise=0.30)
    x_te, y_te = draw(0, base_dirs, 512, noise=0.0)
    auto_ens, stats = train_autonomous_noisy(
        (x_tr - centers[0]).to(device), y_tr.to(device), seed=12202
    )
    with torch.no_grad():
        auto_acc = float((auto_ens((x_te - centers[0]).to(device)).argmax(1).cpu() == y_te).float().mean().item())

    # Full Procrustes transfer across a random O(16) rotation
    agent = Xavier12(device=device)
    c0 = agent.discover(draw(0, base_dirs, 256)[0])[0]
    agent.learn_concept(c0, draw(0, base_dirs, 384, 0.25), draw(0, base_dirs, 768), draw(0, base_dirs, 256))
    rot_dirs = rot @ base_dirs
    c1 = agent.discover(draw(1, rot_dirs, 256)[0])[0]
    rec = agent.learn_concept(c1, draw(1, rot_dirs, 384, 0.25), draw(1, rot_dirs, 768), draw(1, rot_dirs, 256))
    xr, yr = draw(1, rot_dirs, 512)
    rot_acc = float((agent.predict(xr).cpu() == yr).float().mean().item())

    return {
        "autonomous_noisy_30pct_acc": round(auto_acc, 5),
        "est_noise_rate": stats["est_noise_rate"],
        "rotated_transfer_event": rec["event"],
        "rotated_transfer_mode": rec["transfer_mode"],
        "distinct_heads_for_2_contexts": len(agent.heads),
        "rotated_heldout_acc": round(rot_acc, 5),
        "passed": (
            auto_acc >= 0.74
            and rec["event"] == "shared"
            and rec["transfer_mode"] == "procrustes_rotation"
            and len(agent.heads) == 1
            and rot_acc >= 0.85
        ),
    }


def q3_unbounded_continual_retention(device: str) -> dict:
    """12 distinct sequential non-reusable concepts with 100.0% exact retention."""
    g = torch.Generator().manual_seed(12301)
    centers = torch.linalg.qr(torch.randn(16, 16, generator=g)).Q * 12.0
    dirs_bank = torch.linalg.qr(torch.randn(12, 16, 3, generator=g)).Q
    agent = Xavier12(device=device)

    retained: list[tuple[torch.Tensor, torch.Tensor]] = []
    ret_ok = 0
    ret_tot = 0
    hits = 0
    n_tot = 0

    for cid in range(12):
        d = dirs_bank[cid]

        def draw(n: int, noise: float = 0.0):
            r = torch.randn(n, 16, generator=g)
            u, v, w = (r @ d).T
            y = (u + 0.65 * v * w > 0).long()
            if noise > 0:
                y = y ^ (torch.rand(n, generator=g) < noise).long()
            return r + centers[cid], y

        cids = agent.discover(draw(256)[0])
        agent.learn_concept(cids[0], draw(256, 0.20), draw(512), draw(256), allow_sharing=False, seed=12301 + cid * 7)
        x_te, y_te = draw(256)
        pred = agent.predict(x_te).cpu()
        hits += int((pred == y_te).sum().item())
        n_tot += len(y_te)

        for ox, oy in retained:
            now = agent.predict(ox).cpu()
            ret_ok += int((now == oy).sum().item())
            ret_tot += len(oy)
        retained.append((x_te, pred))

    ood = torch.randn(512, 16, generator=g)
    ood_fp = int((agent.predict(ood) >= 0).sum().item())
    return {
        "distinct_heads_learned": len(agent.heads),
        "contexts_stored": len(agent.discoverer.manifolds),
        "mean_heldout_acc": round(hits / n_tot, 5),
        "retention_exact_matches": ret_ok,
        "retention_total_checks": ret_tot,
        "retention_rate": round(ret_ok / max(1, ret_tot), 6),
        "ood_false_answers": ood_fp,
        "passed": len(agent.heads) == 12 and ret_ok == ret_tot and (hits / n_tot) >= 0.90 and ood_fp == 0,
    }


def q4_nested_and_rule_revision(device: str) -> dict:
    """Nested sub-concept inside an older acceptance region + non-stationary rule revision."""
    g = torch.Generator().manual_seed(12401)
    agent = Xavier12(device=device)
    centers = torch.linalg.qr(torch.randn(16, 16, generator=g)).Q * 12.0
    d0 = torch.linalg.qr(torch.randn(16, 3, generator=g)).Q
    d_sub = torch.linalg.qr(torch.randn(16, 3, generator=g)).Q
    sub_offset = torch.zeros(16)
    sub_offset[0] = 2.0

    def draw(cid: int, dirs: torch.Tensor, n: int, std: float = 1.0, offset: torch.Tensor | None = None):
        r = torch.randn(n, 16, generator=g) * std
        if offset is not None:
            r = r + offset
        u, v, w = (r @ dirs).T
        return r + centers[cid], (u + 0.65 * v * w > 0).long()

    c0 = agent.discover(draw(0, d0, 256)[0])[0]
    c1 = agent.discover(draw(1, d0, 256)[0])[0]
    agent.learn_concept(c0, draw(0, d0, 384), draw(0, d0, 512), draw(0, d0, 256))
    agent.learn_concept(c1, draw(1, d0, 384), draw(1, d0, 512), draw(1, d0, 256))

    x0_ext, _ = draw(0, d0, 256, std=0.45, offset=-sub_offset * 1.4)
    p0_before = agent.predict(x0_ext).cpu().clone()

    x_sub_raw, _ = draw(0, d_sub, 192, std=0.25, offset=sub_offset)
    child = agent.discover_nested(c0, x_sub_raw, surprise_mask=torch.ones(len(x_sub_raw), dtype=torch.bool))
    agent.learn_concept(
        child,
        draw(0, d_sub, 256, std=0.25, offset=sub_offset),
        draw(0, d_sub, 384, std=0.25, offset=sub_offset),
        draw(0, d_sub, 192, std=0.25, offset=sub_offset),
        allow_sharing=False,
    )
    x_sub_te, y_sub_te = draw(0, d_sub, 256, std=0.25, offset=sub_offset)
    sub_acc = float((agent.predict(x_sub_te).cpu() == y_sub_te).float().mean().item())
    parent_retained = bool(torch.equal(agent.predict(x0_ext).cpu(), p0_before))

    x1_v, y1_v = draw(1, d0, 512)
    x1_a, y1_a = draw(1, d0, 256)
    x1_te, y1_te = draw(1, d0, 512)
    rev = agent.revise_concept(c1, (x1_v, 1 - y1_v), (x1_a, 1 - y1_a))
    rev_acc = float((agent.predict(x1_te).cpu() == (1 - y1_te)).float().mean().item())
    sibling_retained = bool(torch.equal(agent.predict(x0_ext).cpu(), p0_before))

    return {
        "nested_child_id": child,
        "nested_subconcept_acc": round(sub_acc, 5),
        "parent_exterior_retained_exact": parent_retained,
        "revision_old_acc_on_new_rule": rev["old_acc_on_new_rule"],
        "revision_new_acc_on_new_rule": round(rev_acc, 5),
        "sibling_retained_exact": sibling_retained,
        "passed": sub_acc >= 0.85 and parent_retained and rev_acc >= 0.90 and sibling_retained,
    }


def q5_beyond_binary_and_fast_kv(device: str) -> dict:
    """4-class nonlinear + continuous regression + FastDeltaKV tombstone + sleep consolidation."""
    g = torch.Generator().manual_seed(12501)
    agent = Xavier12(device=device)
    centers = torch.linalg.qr(torch.randn(16, 16, generator=g)).Q * 12.0

    w_mc = torch.linalg.qr(torch.randn(16, 4, generator=g)).Q

    def draw_mc(n: int):
        r = torch.randn(n, 16, generator=g)
        return r + centers[0], (r @ w_mc).argmax(dim=1)

    c_mc = agent.discover(draw_mc(256)[0])[0]
    agent.learn_concept(c_mc, draw_mc(384), draw_mc(512), draw_mc(256), task_type="multiclass", out_dim=4, allow_sharing=False)
    x_mc, y_mc = draw_mc(512)
    mc_acc = float((agent.predict_concept(c_mc, x_mc).cpu() == y_mc).float().mean().item())

    w_rg = torch.linalg.qr(torch.randn(16, 2, generator=g)).Q

    def draw_rg(n: int):
        r = torch.randn(n, 16, generator=g)
        u, v = (r @ w_rg).T
        return r + centers[1], (u + 0.5 * v.square()).unsqueeze(-1)

    c_rg = agent.discover(draw_rg(256)[0])[0]
    agent.learn_concept(c_rg, draw_rg(384), draw_rg(512), draw_rg(256), task_type="regression", out_dim=1, allow_sharing=False)
    x_rg, y_rg = draw_rg(512)
    rg_mse = float(F.mse_loss(agent.predict_concept(c_rg, x_rg).cpu(), y_rg).item())

    q = torch.linalg.qr(torch.randn(16, 16, generator=g)).Q
    v0, v1 = torch.randn(16, generator=g), torch.randn(16, generator=g)
    agent.store_fast_fact(q[:, 0], v0)
    agent.store_fast_fact(q[:, 1], v1)
    q0_err = float((agent.query_fast_fact(q[:, 0]).cpu() - v0).norm().item())
    er_res = agent.erase_fast_fact(q[:, 0])
    q1_err = float((agent.query_fast_fact(q[:, 1]).cpu() - v1).norm().item())

    sleep = agent.sleep_consolidate(sfpe_grow=16)

    return {
        "multiclass_4_acc": round(mc_acc, 5),
        "regression_mse": round(rg_mse, 5),
        "fast_kv_write_err": round(q0_err, 8),
        "fast_kv_tombstone_residual": round(er_res, 8),
        "fast_kv_unrelated_err": round(q1_err, 8),
        "sleep_sfpe_max_drift": sleep["sfpe_max_drift"],
        "anchor_retention_rate": sleep["anchor_retention_rate"],
        "passed": (
            mc_acc >= 0.88
            and rg_mse < 0.25
            and er_res < 1e-5
            and sleep["sfpe_max_drift"] < 2e-5
            and sleep["anchor_retention_rate"] == 1.0
        ),
    }


def run_suite(*, out_dir: Path, device: str = "auto") -> dict:
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    if device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
    src_commit = _git_head()

    shields = run_level8_scientific_shield_suite()
    if not shields["passed"]:
        raise RuntimeError(f"Palantiri Level-8 shields failed: {shields}")

    print(f"[Xavier 12 Qualification] device={device} commit={src_commit[:8]}", flush=True)
    r1 = q1_zero_forgetting_trunk(device)
    print(f"  q1 trunk: sfpe={r1['sfpe_max_drift']:.2e} null={r1['nullspace_gnp_max_drift']:.2e} pass={r1['passed']}", flush=True)
    r2 = q2_autonomous_noisy_and_procrustes(device)
    print(f"  q2 noisy+rot: noisy={r2['autonomous_noisy_30pct_acc']:.4f} rot={r2['rotated_heldout_acc']:.4f} heads={r2['distinct_heads_for_2_contexts']} pass={r2['passed']}", flush=True)
    r3 = q3_unbounded_continual_retention(device)
    print(f"  q3 12-skill: heads={r3['distinct_heads_learned']} acc={r3['mean_heldout_acc']:.4f} ret={r3['retention_exact_matches']}/{r3['retention_total_checks']} ood={r3['ood_false_answers']} pass={r3['passed']}", flush=True)
    r4 = q4_nested_and_rule_revision(device)
    print(f"  q4 nested+rev: sub={r4['nested_subconcept_acc']:.4f} rev={r4['revision_new_acc_on_new_rule']:.4f} sib_ret={r4['sibling_retained_exact']} pass={r4['passed']}", flush=True)
    r5 = q5_beyond_binary_and_fast_kv(device)
    print(f"  q5 mc+reg+kv: mc4={r5['multiclass_4_acc']:.4f} mse={r5['regression_mse']:.4f} er={r5['fast_kv_tombstone_residual']:.2e} pass={r5['passed']}", flush=True)

    # GAUNTLET v4.0 full qualification (Stage 0 -> Stage 1 before/after -> Stage 2 -> cold bundle)
    g = torch.Generator().manual_seed(12901)
    gx_tr = torch.randn(256, 16, generator=g)
    gy_tr = (gx_tr[:, 0] + 0.65 * gx_tr[:, 1] * gx_tr[:, 2] > 0).long()
    gx_ev = torch.randn(128, 16, generator=g)
    gy_ev = (gx_ev[:, 0] + 0.65 * gx_ev[:, 1] * gx_ev[:, 2] > 0).long()
    g_data = {
        "train": [{"facts": v, "parent_id": f"train-{i}", "gold": str(t)} for i, (v, t) in enumerate(zip(gx_tr.tolist(), gy_tr.tolist()))],
        "eval": [{"facts": v, "parent_id": f"eval-{i}", "gold": str(t)} for i, (v, t) in enumerate(zip(gx_ev.tolist(), gy_ev.tolist()))],
    }

    torch.manual_seed(12001)
    init_head = ConceptSkillModule(in_dim=16, hidden1=96, hidden2=48, out_dim=2).to(device).eval()

    def _adapter(m, name):
        return GauntletBridge.build_live_adapter(
            model_id=name,
            architecture_id="Xavier12Skill",
            module=m,
            io_contract="numeric_readout",
            device=device,
            predict_numeric_fn=m.numeric,
        )

    pre = _adapter(init_head, "x12_init")
    g0 = GauntletBridge.run_v4_stage0_preflight(
        pre,
        fail_fast=True,
        dataset=g_data,
        out_dir=out_dir / "gauntlet/stage0",
        loss_fn=lambda w: F.cross_entropy(w[None], w.new_tensor([1], dtype=torch.long)),
    )
    s1_before = GauntletBridge.run_v4_stage1_checkpoint(pre, out_dir=out_dir / "gauntlet/s1_before")

    trained_head = ConceptSkillModule(in_dim=16, hidden1=96, hidden2=48, out_dim=2).to(device)
    opt = torch.optim.AdamW(trained_head.parameters(), lr=5e-3, foreach=False)
    tx, ty = gx_tr.to(device), gy_tr.to(device)
    for _ in range(40):
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(trained_head(tx), ty).backward()
        opt.step()
    trained_head.eval()
    s1_after = GauntletBridge.run_v4_stage1_checkpoint(_adapter(trained_head, "x12_trained"), out_dir=out_dir / "gauntlet/s1_after")
    s2 = GauntletBridge.run_v4_stage2_campaign([s1_before, s1_after], out_dir=out_dir / "gauntlet/stage2")

    ckpt = out_dir / "checkpoints" / "x12_head.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": trained_head.config(), "state_dict": trained_head.state_dict()}, ckpt)
    bundle = out_dir / "x12_handoff.zip"
    GauntletBridge.export_v4_handoff_bundle(
        out_path=bundle,
        model_id="x12_trained",
        architecture_id="Xavier12Skill",
        source_commit_sha=src_commit,
        checkpoint_path=ckpt,
        io_contract="numeric_readout",
        loader_entrypoint="research.green.xavier12_core:load_xavier12_head",
        snapshot_files=[Path(__file__).with_name("xavier12_core.py")],
    )
    cold = GauntletBridge.evaluate_v4_handoff_bundle(bundle, out_dir=out_dir / "gauntlet/cold", device=device)

    all_q_passed = all(r["passed"] for r in (r1, r2, r3, r4, r5))
    g_err = sum(int(r.get("has_adapter_error", False)) + int(r["counts"]["FAIL"]) for r in (g0, s1_before, s1_after, s2, cold))
    g_pass = g_err == 0

    ev_hash = sha256(json.dumps({"q1": r1, "q2": r2, "q3": r3, "q4": r4, "q5": r5}, sort_keys=True).encode()).hexdigest()
    ledger = ScientificObligationLedger(
        ledger_path=out_dir / "obligations.json",
        program="XAVIER12_CONTINUAL_INTELLIGENCE",
    )
    ledger.register_many(
        [
            ScientificObligation(
                "OBL_X12_MECHANISMS",
                "XAVIER12_CONTINUAL_INTELLIGENCE",
                "Verify zero-forgetting trunk (SFPE+NullspaceGNP), autonomous noisy self-correction, Procrustes rotation transfer, 12-skill unbounded retention, nested discovery, rule revision, multiclass, regression, and FastDeltaKV erasure",
                ObligationKind.MECHANISM_AUDIT.value,
                required_job_ids=("q1..5",),
                required_evidence_keys=("all_q_passed",),
            ),
            ScientificObligation(
                "OBL_X12_GAUNTLET_V4",
                "XAVIER12_CONTINUAL_INTELLIGENCE",
                "GAUNTLET v4 Stage 0/1/2/cold-eval pass with 0 FAIL and 0 ADAPTER_ERROR",
                ObligationKind.MECHANISM_AUDIT.value,
                required_job_ids=("g0", "s1", "cold"),
                required_evidence_keys=("zero_errors",),
            ),
            ScientificObligation(
                "OBL_X12_LARGE_REAL_WORLD",
                "XAVIER12_CONTINUAL_INTELLIGENCE",
                "Real-world multimodal continual pretraining & sealed held-out evaluation",
                ObligationKind.CONFIRMATION_EVALUATION.value,
                required_job_ids=("real_world_confirm",),
            ),
        ]
    )
    if all_q_passed:
        ledger.transition("OBL_X12_MECHANISMS", ObligationStatus.COMPLETED, evidence_sha256=ev_hash, note="All 5 standalone continual-intelligence proofs passed.")
    if g_pass:
        ledger.transition("OBL_X12_GAUNTLET_V4", ObligationStatus.COMPLETED, evidence_sha256=ev_hash, note="Stage 0/1/2/cold-rescore passed with 0 FAIL and 0 ADAPTER_ERROR.")
    completed_jobs = []
    if all_q_passed:
        completed_jobs.append("q1..5")
    if g_pass:
        completed_jobs.extend(["g0", "s1", "cold"])
    completion = ledger.evaluate_completion(
        completed_job_ids=tuple(completed_jobs),
        verified_evidence={"all_q_passed": all_q_passed, "zero_errors": g_pass},
        delivery_verified=True,
    )

    summary = {
        "schema": "anra-xavier12-qualification-v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_commit": src_commit,
        "device": torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu",
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "palantiri_shields": {"passed": shields["passed"], "passed_shields": shields["passed_shields"], "total_shields": shields["total_shields"]},
        "proofs": {
            "q1_zero_forgetting_trunk": r1,
            "q2_autonomous_noisy_and_procrustes": r2,
            "q3_unbounded_continual_retention": r3,
            "q4_nested_and_rule_revision": r4,
            "q5_beyond_binary_and_fast_kv": r5,
            "all_passed": all_q_passed,
        },
        "gauntlet_v4": {
            "stage0": g0["counts"],
            "stage1_before": s1_before["counts"],
            "stage1_after": s1_after["counts"],
            "stage2": s2["counts"],
            "cold_eval": cold["counts"],
            "total_fail_or_adapter_error": g_err,
        },
        "palantiri_completion": completion,
    }
    (out_dir / "qualification.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[Xavier 12 Qualification DONE] wall={summary['wall_seconds']}s all_passed={all_q_passed} g_err={g_err} scientifically_complete={completion['scientifically_complete']}", flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    run_suite(out_dir=Path(args.out), device=args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
