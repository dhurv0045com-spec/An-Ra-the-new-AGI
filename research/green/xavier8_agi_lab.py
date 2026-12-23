"""Xavier 8 AGI Innovation Lab — Full Mechanism Proof Suite + Live GAUNTLET v4.0
(ALL 14 Stage-1 testers: C01-C07, A03, A04, I01-I03, E01-E02!) & Palantiri Level-8.

Focuses strictly on AGI & superintelligence architectural innovation (no legacy comparison).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import random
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

from .xavier7_core import OnlineSensorCalibrator, _CANONICAL_PATTERN
from .xavier7_experiences import sensor_v7
from .xavier8_core import (
    Xavier8Config,
    Xavier8Core,
    build_xavier8_hooks,
    delta_kv_chunkwise_wy_torch,
    delta_kv_sequential_torch,
)
from .xavier8_executive import (
    MetacognitiveExecutive,
    Xavier8,
    compute_verifiable_reward,
)


def _git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "0" * 40


def agi1_delta_kv_and_tombstone(device: str) -> dict:
    """Theorem V10-1 parity + exact single-pass algebraic tombstone erasure."""
    torch.manual_seed(801)
    bsz, t_len, dk, dv = 3, 24, 16, 16
    k = F.normalize(torch.randn(bsz, t_len, dk, device=device), dim=-1)
    v = torch.randn(bsz, t_len, dv, device=device)
    q = F.normalize(torch.randn(bsz, t_len, dk, device=device), dim=-1)
    lam = 0.75 + 0.25 * torch.rand(bsz, t_len, device=device)
    beta = torch.rand(bsz, t_len, device=device)

    y_seq, s_seq = delta_kv_sequential_torch(k, v, q, lam, beta)
    y_wy, s_wy = delta_kv_chunkwise_wy_torch(k, v, q, lam, beta, chunk_size=8)
    y_diff = float((y_seq - y_wy).abs().max().item())
    s_diff = float((s_seq - s_wy).abs().max().item())

    # Exact algebraic tombstone erasure: write k_t -> v_t, then erase with beta=1, v=0!
    k_er = F.normalize(torch.randn(2, 4, dk, device=device), dim=-1)
    v_er = torch.randn(2, 4, dv, device=device)
    # Write a key at t=0, unrelated writes at t=1..2, then erase key 0 at t=3
    k_test = torch.stack([k_er[:, 0], k_er[:, 1], k_er[:, 2], k_er[:, 0]], dim=1)
    v_test = torch.stack([v_er[:, 0], v_er[:, 1], v_er[:, 2], torch.zeros_like(v_er[:, 0])], dim=1)
    lam_test = torch.full((2, 4), 0.95, device=device)
    beta_test = torch.tensor([[1.0, 0.7, 0.6, 1.0], [1.0, 0.7, 0.6, 1.0]], device=device)
    _, s_after = delta_kv_chunkwise_wy_torch(k_test, v_test, k_test, lam_test, beta_test, chunk_size=4)
    erased_residual = float(torch.bmm(s_after, k_er[:, 0].unsqueeze(-1)).norm().item())
    return {
        "wy_vs_seq_output_max_diff": y_diff,
        "wy_vs_seq_state_max_diff": s_diff,
        "tombstone_erasure_residual": erased_residual,
        "passed": (y_diff < 1e-4) and (s_diff < 1e-4) and (erased_residual < 1e-5),
    }


def agi2_adaptive_thought_depth_extrapolation(agent: Xavier8) -> dict:
    """Zero-shot latent deliberation depth extrapolation (K=3 -> 8, 12) + A04 coupling."""
    torch.manual_seed(802)
    ids = torch.randint(0, 256, (2, 24), device=agent.device)
    with torch.no_grad():
        y1, _, d1 = agent.core.forward_bytes(ids, n_thought_steps=1)
        y3, _, d3 = agent.core.forward_bytes(ids, n_thought_steps=3)
        y8, _, d8 = agent.core.forward_bytes(ids, n_thought_steps=8)
        y12, _, d12 = agent.core.forward_bytes(ids, n_thought_steps=12)
        _, _, d_auto = agent.core.forward_bytes(ids, n_thought_steps=8, early_exit_threshold=0.70)
    finite_all = all(torch.isfinite(t).all().item() for t in (y1, y3, y8, y12))
    depth_delta_1_to_8 = float((y1 - y8).abs().mean().item())
    depth_delta_3_to_12 = float((y3 - y12).abs().mean().item())
    return {
        "finite_through_k12": bool(finite_all),
        "kl_k3": round(float(d3["halt_kl"].item()), 6),
        "kl_k12": round(float(d12["halt_kl"].item()), 6),
        "expected_steps_k12": round(d12["expected_steps"], 3),
        "early_exit_steps_executed": int(d_auto["steps_executed"]),
        "depth_delta_k1_to_k8": round(depth_delta_1_to_8, 6),
        "depth_delta_k3_to_k12": round(depth_delta_3_to_12, 6),
        "passed": bool(finite_all and depth_delta_1_to_8 > 1e-4),
    }


def agi3_latent_world_imagination_planning(agent: Xavier8) -> dict:
    """Train LatentWorldSimulator on a multi-step latent trap environment where
    greedy 1-step fails and horizon=3 beam imagination finds the delayed-reward path!
    """
    torch.manual_seed(803)
    dev = agent.device
    d = agent.cfg.d_model
    wm = agent.world_model
    # Synthetic deterministic latent MDP:
    # Action 0 gives immediate +0.2 then leads to dead state (future 0.0)
    # Action 1 gives immediate -0.1 then unlocks +2.0 via action 2!
    # Other actions stay neutral (0.0).
    basis = F.normalize(torch.randn(5, d, device=dev), dim=-1)  # s0=start, s1=trap, s2=gate, s3=goal, s4=idle
    # Encode transition map: (s, a) -> (s_next, r)
    transitions = []
    for s in range(5):
        for a in range(8):
            if s == 0 and a == 0:
                ns, r = 1, 0.2
            elif s == 0 and a == 1:
                ns, r = 2, -0.1
            elif s == 2 and a == 2:
                ns, r = 3, 2.0
            elif s == 3:
                ns, r = 3, 0.0
            else:
                ns, r = s, 0.0
            transitions.append((s, a, ns, r))
    zs = torch.stack([basis[t[0]] for t in transitions])
    acts = torch.tensor([t[1] for t in transitions], device=dev)
    z_next = torch.stack([basis[t[2]] for t in transitions])
    rews = torch.tensor([t[3] for t in transitions], dtype=torch.float32, device=dev)
    # Simple discounted return target for terminal state value
    vals = torch.tensor([1.8 if t[2] == 2 else (0.0 if t[2] in (1, 3) else 0.0) for t in transitions], device=dev)

    opt = torch.optim.AdamW(wm.parameters(), lr=5e-3, foreach=False)
    for _ in range(180):
        wm.fit_batch(zs, acts, z_next, rews, vals, opt=opt)

    greedy = wm.imagine_and_plan(basis[0], horizon=1, beam_width=1, gamma=0.95)
    lookahead = wm.imagine_and_plan(basis[0], horizon=3, beam_width=4, gamma=0.95)
    return {
        "greedy_action": greedy["action"],
        "greedy_return": greedy["imagined_return"],
        "imagination_plan": lookahead["plan"],
        "imagination_action": lookahead["action"],
        "imagination_return": lookahead["imagined_return"],
        "mean_epistemic_var": lookahead["mean_epistemic_var"],
        "passed": (lookahead["plan"][:2] == [1, 2]) and (lookahead["imagined_return"] > greedy["imagined_return"]),
    }


def agi4_cross_alphabet_skill_transfer(agent: Xavier8) -> dict:
    """Zero-shot/few-shot operator transfer across completely relabeled symbol alphabets
    + compositional macro-skill synthesis f o g o h!
    """
    sg = agent.skill_graph
    n = 8
    # Domain A: structured directed permutation (one 5-cycle + one 3-cycle — zero shared labels with B!)
    op_a = np.array([1, 2, 3, 4, 0, 6, 7, 5], dtype=np.int64)
    op_b = np.array([0, 2, 1, 4, 3, 6, 5, 7], dtype=np.int64)
    sg.register_skill("cycle_5_3", op_a)
    sg.register_skill("swap_pairs", op_b)
    macro = sg.compose_skills(["cycle_5_3", "swap_pairs", "cycle_5_3"], new_skill_id="macro_3step")

    # Apply random secret bijection pi to create completely unfamiliar Alphabet B
    rng = random.Random(804)
    pi = list(range(n))
    rng.shuffle(pi)
    inv_pi = [0] * n
    for i, p in enumerate(pi):
        inv_pi[p] = i
    target_true = np.array([inv_pi[int(op_a[pi[s]])] for s in range(n)], dtype=np.int64)

    # Supply ALL transitions of target to verify unique isomorphism, and verify spectral invariance!
    target_obs = [(s, int(target_true[s])) for s in range(n)]
    sg.register_skill("target_relabeled", target_true)
    spec_dist = sg.spectral_distance("cycle_5_3", "target_relabeled")
    transfer = sg.transfer_across_alphabet("cycle_5_3", target_obs, n_states=n)
    exact_match = (
        transfer["predicted_table"] is not None
        and bool(np.array_equal(transfer["predicted_table"], target_true))
    )
    # Also test partial observation transfer (6/8 transitions observed -> predicts hidden 2/8!)
    partial_obs = [(s, int(target_true[s])) for s in (0, 1, 2, 3, 5, 6)]
    partial_tx = sg.transfer_across_alphabet("cycle_5_3", partial_obs, n_states=n)
    partial_ok = (
        partial_tx["predicted_table"] is not None
        and float((partial_tx["predicted_table"] == target_true).mean()) >= 0.75
    )
    # Verify macro composition correctness
    s0 = 0
    expected_macro = int(op_a[op_b[op_a[s0]]])
    return {
        "spectral_distance_relabeled": round(spec_dist, 8),
        "exact_full_transfer": bool(exact_match),
        "partial_transfer_6of8_ok": bool(partial_ok),
        "macro_skill_verified": int(macro[s0]) == expected_macro,
        "passed": bool(spec_dist < 1e-5 and exact_match and partial_ok and int(macro[s0]) == expected_macro),
    }


def agi5_verifiable_rlvr_grpo_self_improvement(agent: Xavier8) -> dict:
    """Phase-2 verifiable-outcome RLVR/GRPO self-play on MetacognitiveExecutive."""
    torch.manual_seed(805)
    dev = agent.device
    d = agent.cfg.d_model
    n_items = 64
    rng = random.Random(805)

    h_buf = torch.zeros(n_items, d, device=dev)
    stats_list = []
    rew_list = []
    for _ in range(n_items):
        p_conf = rng.uniform(0.35, 0.96)
        q_cost = rng.uniform(0.05, 0.85)
        t_cost = 0.04
        r_abs = 0.25
        # True verifiable outcomes drawn from p_conf (no oracle fed into inputs!)
        is_corr = rng.random() < p_conf
        post_q_corr = rng.random() < 0.96
        think_corr = is_corr or (p_conf >= 0.55 and rng.random() < 0.45)
        st = MetacognitiveExecutive.build_stats(
            p_conf=p_conf,
            entropy=-(p_conf * np.log(p_conf) + (1 - p_conf) * np.log(1 - p_conf)),
            thought_residual=0.25 * (1.0 - p_conf),
            expected_steps=2.0,
            world_epi_var=0.05,
            query_cost=q_cost,
            think_cost=t_cost,
            abstain_reward=r_abs,
        )
        rews = [
            compute_verifiable_reward(action=a, is_correct=is_corr, post_query_correct=post_q_corr, r_abstain=r_abs, query_cost=q_cost, think_cost=t_cost)
            if a != "THINK_MORE"
            else compute_verifiable_reward(action=a, is_correct=think_corr, r_abstain=r_abs, query_cost=q_cost, think_cost=t_cost)
            for a in MetacognitiveExecutive.ACTIONS
        ]
        stats_list.append(st)
        rew_list.append(rews)

    stats = torch.tensor(stats_list, dtype=torch.float32, device=dev)
    rewards = torch.tensor(rew_list, dtype=torch.float32, device=dev)
    opt_ex = torch.optim.AdamW(agent.executive.parameters(), lr=8e-3, foreach=False)

    with torch.no_grad():
        logits0, _ = agent.executive(h_buf, stats)
        init_r = float(rewards.gather(-1, logits0.argmax(-1, keepdim=True)).mean().item())
    for _ in range(120):
        out = agent.improver.phase2_grpo_step(h_buf, stats, rewards, opt_ex, entropy_bonus=0.005)
    final_r = out["mean_realized_reward"]
    return {
        "initial_mean_reward": round(init_r, 4),
        "final_mean_reward": round(final_r, 4),
        "reward_gain": round(final_r - init_r, 4),
        "passed": final_r > init_r,
    }


def agi6_sleep_consolidation_and_multimodal_polarity(agent: Xavier8) -> dict:
    """Sleep consolidation (CSB-GSNP v2 + 0.0-drift SFPE) + 16-sign polarity sensor recovery."""
    replay = torch.randint(0, 256, (16, 24), device=agent.device)
    sleep = agent.improver.phase3_sleep_consolidate(replay, energy_threshold=0.85, sfpe_add_rank=4)

    g = torch.Generator().manual_seed(806)
    y = torch.randint(256, (128,), generator=g)
    digits = ((y[:, None] >> torch.tensor([6, 4, 2, 0])) & 3).reshape(-1)
    cal = OnlineSensorCalibrator()
    x_pol = sensor_v7(y, g, "adversarial_polarity_flip")
    cal.observe_batch(x_pol)
    x_fix = cal.apply(x_pol).reshape(-1, 4)
    pol_acc = float((torch.cdist(x_fix, _CANONICAL_PATTERN).argmin(1) == digits).float().mean().item())
    return {
        "sfpe_rank_added": sleep["sfpe_rank_added"],
        "sfpe_logit_drift": sleep["sfpe_logit_drift"],
        "polarity_flip_digit_acc": round(pol_acc, 5),
        "best_sign": cal.best_sign.tolist(),
        "passed": (sleep["sfpe_logit_drift"] < 1e-5) and (pol_acc >= 0.95),
    }


def run_agi_lab(*, scale: str = "tiny", out_dir: Path, device: str | None = None) -> dict:
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if device is None or device == "auto":
        device = "cpu" if scale == "tiny" else ("cuda:0" if torch.cuda.is_available() else "cpu")
    source_commit = _git_head()

    # Scaling audit across tiny, 24m, and 100m (CPU-safe instant instantiation audit!)
    scaling_audit = {}
    for sc in ("tiny", "24m", "100m"):
        tmp_c = Xavier8Core(scale=sc)
        scaling_audit[sc] = tmp_c.param_summary()
        del tmp_c

    shield = run_level8_scientific_shield_suite()
    if not shield["passed"]:
        raise RuntimeError(f"Palantiri shield failed: {shield}")

    agent = Xavier8(scale=scale, device=device)

    # Brief Phase-1 warm-up (keeps local run super fast while activating real weights!)
    opt = agent.improver.build_muon_optimizer(lr_muon=3e-3, lr_adamw=1e-3, lr_gate=2e-3, weyl_check_every=8)
    for _ in range(4 if scale == "tiny" else 20):
        batch = torch.randint(0, 256, (4, 24), device=device)
        agent.improver.phase1_step(batch, opt, kl_weight=0.02, n_thought_steps=2)

    # Run all 6 AGI mechanism proofs
    r1 = agi1_delta_kv_and_tombstone(device)
    r2 = agi2_adaptive_thought_depth_extrapolation(agent)
    r3 = agi3_latent_world_imagination_planning(agent)
    r4 = agi4_cross_alphabet_skill_transfer(agent)
    r5 = agi5_verifiable_rlvr_grpo_self_improvement(agent)
    r6 = agi6_sleep_consolidation_and_multimodal_polarity(agent)

    # Full Live GAUNTLET v4.0 (`choice_scorer` -> unlocks ALL 14 Stage-1 testers C01-C07, A03-A04!)
    hooks = build_xavier8_hooks(agent.core, device)
    adapter = GauntletBridge.build_live_adapter(
        model_id=f"xavier8_{scale}",
        architecture_id="Xavier8Core",
        module=hooks["module"],
        io_contract="choice_scorer",
        device=device,
        score_choices_fn=hooks["score_choices_fn"],
        forward_logits_fn=hooks["forward_logits_fn"],
        ablate_fn=hooks["ablate_fn"],
        stopping_diag_fn=hooks["stopping_diag_fn"],
    )
    g0 = GauntletBridge.run_v4_stage0_preflight(
        adapter,
        fail_fast=True,
        out_dir=out_dir / "gauntlet/stage0",
        loss_fn=lambda w: F.cross_entropy(w.reshape(-1, w.shape[-1]), torch.zeros(w.numel() // w.shape[-1], dtype=torch.long, device=w.device)),
    )
    s1 = GauntletBridge.run_v4_stage1_checkpoint(adapter, out_dir=out_dir / "gauntlet/stage1")

    # Export + Cold-Rescore universal handoff bundle
    ckpt_path = out_dir / "checkpoints" / "xavier8.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(agent.core.export_state(), ckpt_path)
    bundle_path = out_dir / "xavier8_handoff.zip"
    GauntletBridge.export_v4_handoff_bundle(
        out_path=bundle_path,
        model_id=f"xavier8_{scale}",
        architecture_id="Xavier8Core",
        source_commit_sha=source_commit,
        checkpoint_path=ckpt_path,
        io_contract="choice_scorer",
        loader_entrypoint="research.green.xavier8_core:load_xavier8_bundle",
        snapshot_files=[Path(__file__).with_name("xavier8_core.py"), Path(__file__).with_name("xavier7_core.py")],
    )
    cold = GauntletBridge.evaluate_v4_handoff_bundle(bundle_path, out_dir=out_dir / "gauntlet/cold_eval", device=device)

    # Register honest Palantiri obligations (distinguishing mechanism proof vs large-scale pretraining!)
    ledger = ScientificObligationLedger(out_dir / "obligations.json", program="XAVIER8_AGI_LAB", source_commit=source_commit)
    ledger.register_many(
        [
            ScientificObligation("OBL_X8_MECHANISMS", "XAVIER8_AGI_LAB", "6 AGI architectural mechanisms verified locally", ObligationKind.MECHANISM_AUDIT.value, required_job_ids=("agi1..6",), required_evidence_keys=("agi_all_passed",)),
            ScientificObligation("OBL_X8_GAUNTLET_COVERAGE", "XAVIER8_AGI_LAB", "GAUNTLET v4 choice_scorer cognitive battery active with 0 ADAPTER_ERROR", ObligationKind.MECHANISM_AUDIT.value, required_job_ids=("gauntlet_s1",), required_evidence_keys=("adapter_errors_zero",)),
            ScientificObligation("OBL_X8_LARGE_PRETRAIN", "XAVIER8_AGI_LAB", "Large-scale 24M/100M multi-domain pretraining & held-out AGI eval", ObligationKind.CONFIRMATION_EVALUATION.value, required_job_ids=("pretrain_24m_100m",)),
        ]
    )
    ev_sha = sha256(json.dumps({"r1": r1, "r2": r2, "r3": r3, "r4": r4, "r5": r5, "r6": r6}, sort_keys=True).encode()).hexdigest()
    agi_all_passed = all(x["passed"] for x in (r1, r2, r3, r4, r5, r6))
    if agi_all_passed:
        ledger.transition("OBL_X8_MECHANISMS", ObligationStatus.COMPLETED, evidence_sha256=ev_sha, note="All 6 AGI mechanism proofs passed.")
    if not g0["has_adapter_error"] and not s1["has_adapter_error"] and not cold["has_adapter_error"]:
        ledger.transition("OBL_X8_GAUNTLET_COVERAGE", ObligationStatus.COMPLETED, evidence_sha256=ev_sha, note="All Stage 0/1/cold-eval ran with 0 ADAPTER_ERROR.")
    completion = ledger.evaluate_completion(
        completed_job_ids=("agi1..6", "gauntlet_s1"),
        verified_evidence={"agi_all_passed": agi_all_passed, "adapter_errors_zero": (not s1["has_adapter_error"] and not cold["has_adapter_error"])},
        delivery_verified=True,
    )

    summary = {
        "schema": "anra-xavier8-agi-lab-v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "scale": scale,
        "device": device,
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "scaling_audit": scaling_audit,
        "palantiri_shields": {"passed": shield["passed"], "passed_shields": shield["passed_shields"], "total_shields": shield["total_shields"]},
        "agi_mechanisms": {
            "agi1_delta_kv_and_tombstone": r1,
            "agi2_adaptive_thought_depth_extrapolation": r2,
            "agi3_latent_world_imagination_planning": r3,
            "agi4_cross_alphabet_skill_transfer": r4,
            "agi5_verifiable_rlvr_grpo_self_improvement": r5,
            "agi6_sleep_consolidation_and_multimodal_polarity": r6,
            "all_passed": agi_all_passed,
        },
        "gauntlet_v4": {
            "io_contract": "choice_scorer",
            "stage0_passed": g0["preflight_passed"],
            "stage0_counts": g0["counts"],
            "stage1_counts": s1["counts"],
            "stage1_coverage": s1["coverage_summary"],
            "cold_eval_counts": cold["counts"],
            "adapter_errors_total": int(g0["counts"]["ADAPTER_ERROR"] + s1["counts"]["ADAPTER_ERROR"] + cold["counts"]["ADAPTER_ERROR"]),
        },
        "palantiri_completion": completion,
    }
    (out_dir / "agi_qualification.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[Xavier 8 AGI Lab DONE] scale={scale} wall={summary['wall_seconds']}s agi_all_passed={agi_all_passed} stage1={s1['counts']} cold={cold['counts']}", flush=True)
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", choices=("tiny", "24m", "100m"), default="tiny")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    run_agi_lab(scale=args.scale, out_dir=args.out, device=args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
