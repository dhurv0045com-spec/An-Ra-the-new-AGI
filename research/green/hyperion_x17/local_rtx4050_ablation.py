"""Hyperion X17 Wave 3 — Local RTX 4050 Head-to-Head Scientific Ablation (`compact` ~1M).

Compares 6 matched-parameter arms on the exact same 4-stage continual sequence
(`S1 -> S2 -> S5_return -> S6_revision`, seed `17401`) with identical held-out leak-free
evaluation, per-example forgetting counts, `FORMATION-DIAG` telemetry, noncommutative
depth-gen (`d=2,4,6,8`), `D_SEALED`, opaque continuous env, Active VOI, and real-text `bpb`.

NOTE: Explicitly a compact-scale (~0.9M–1.1M param) RTX 4050 ablation for fast mechanism
diagnosis and v1.0->v1.1 iteration — NOT a substitute for full ~21M Kaggle 2xT4 confirmation.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import torch
from torch.nn import functional as F

from ..xavier16_cornerstone.astra_v3.model_v3 import (
    AstraCornerstoneV3,
    AstraCornerstoneV3Config,
    astra_v3_loss,
)
from .benchmarks_x17 import (
    PAD,
    audit_split_against_exposure,
    build_8stage_shards,
    build_depth_gen_suite,
    build_hyperion_stage_episodes,
    collect_episode_correctness,
    eval_4way_contract,
    eval_depth_gen_suite,
    eval_per_example_forgetting,
    eval_real_text_bpb,
    make_hyperion_sealed_cases,
    raw_bytes_sha256,
    run_active_voi_benchmark,
    run_hyperion_continuous_env,
)
from .model_x17 import HyperionX17, HyperionX17Config, hyperion_x17_loss
from .optimizer_continual import (
    HierarchicalContinualGuard,
    HyperionMuonHybrid,
    SurpriseReplayBuffer,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
ABL_STAGES = ("S1", "S2", "S5", "S6")
DEFAULT_ARMS = (
    "H01_HyperionX17_Full",
    "H02_NoMultiHyp",
    "H03_NoInduction",
    "H04_NoReplayGuard",
    "H05_AdamWOnly",
    "B01_AstraV3_Ref",
)


def _build_arm(arm: str, seed: int, *, overrides: dict[str, Any] | None = None) -> tuple[torch.nn.Module, bool]:
    """Return `(model, is_hyperion)` initialized deterministically under `seed`."""
    ov = dict(overrides or {})
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        if arm == "B01_AstraV3_Ref":
            return AstraCornerstoneV3(AstraCornerstoneV3Config.compact()), False
        if arm == "H01_HyperionX17_Full":
            return HyperionX17(HyperionX17Config.compact(**ov)), True
        if arm == "H02_NoMultiHyp":
            return HyperionX17(HyperionX17Config.compact(use_multi_hyp=False, **ov)), True
        if arm == "H03_NoInduction":
            return HyperionX17(HyperionX17Config.compact(use_induction_bias=False, **ov)), True
        if arm == "H04_NoReplayGuard":
            return HyperionX17(HyperionX17Config.compact(use_protection=False, **ov)), True
        if arm == "H05_AdamWOnly":
            return HyperionX17(HyperionX17Config.compact(**ov)), True
    raise ValueError(f"Unknown arm={arm!r}")


def _formation_metrics(logits: torch.Tensor, targets: torch.Tensor, ans_mask: torch.Tensor) -> tuple[float, float, int]:
    """Compute `(ans_tok_acc, mean_gold_margin, n_ans)` on masked answer tokens."""
    with torch.no_grad():
        m = ans_mask > 0.5
        n_ans = int(m.sum().item())
        if n_ans == 0:
            return 0.0, 0.0, 0
        lg = logits.float()[m]
        tg = targets[m]
        preds = lg.argmax(dim=-1)
        acc = float((preds == tg).float().mean().item())
        gold_l = lg.gather(-1, tg.unsqueeze(-1)).squeeze(-1)
        lg_other = lg.clone()
        lg_other.scatter_(-1, tg.unsqueeze(-1), float("-inf"))
        best_other = lg_other.max(dim=-1).values
        margin = float((gold_l - best_other).mean().item())
        return acc, margin, n_ans


def _run_arm(
    *,
    arm: str,
    seed: int,
    steps_per_stage: int,
    batch_size: int,
    lr_muon: float,
    lr_adamw: float,
    replay_every: int,
    ewc_lambda: float,
    max_rank: int,
    hyst_decay: float,
    dev: torch.device,
    shards: dict[str, Any],
    eval_splits: dict[str, list[Any]],
    depth_suite: dict[str, Any],
    sealed_eps: list[Any],
    overrides: dict[str, Any] | None = None,
    label: str | None = None,
) -> dict[str, Any]:
    tag = label or arm
    model, is_hyp = _build_arm(arm, seed, overrides=overrides)
    model = model.to(dev)
    use_amp = dev.type == "cuda"
    use_muon = is_hyp and (arm not in ("H05_AdamWOnly", "B01_AstraV3_Ref"))
    use_guard_replay = is_hyp and (arm != "H04_NoReplayGuard")
    if use_muon:
        opt: torch.optim.Optimizer = HyperionMuonHybrid(
            model, lr=lr_adamw, muon_lr=lr_muon, weight_decay=0.01, muon_3d_experts=True
        )
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr_adamw, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    guard: HierarchicalContinualGuard | None = None
    replay: SurpriseReplayBuffer | None = None
    if use_guard_replay:
        guard = HierarchicalContinualGuard(
            protected_blocks=("local_block", "global_block", "reasoner"),
            max_rank=max_rank,
            lambda_ewc=ewc_lambda,
            expert_grad_protection=0.65,
        )
        replay = SurpriseReplayBuffer(max_items=256, seed=seed + 77)

    rng = random.Random(seed)
    t0 = time.perf_counter()
    total_steps = steps_per_stage * len(ABL_STAGES)
    step = 0
    real_toks = 0
    clipped_steps = 0
    ans_acc_sum = 0.0
    margin_sum = 0.0
    ans_obs = 0
    saved_frac_sum = 0.0
    loss_by_stage: dict[str, list[float]] = {}
    s1_before_corr: dict[str, bool] | None = None
    s1_before_acc: float = 0.0

    def _lr_mult(s: int, st_idx: int) -> float:
        warm = max(1, int(0.06 * total_steps))
        if s < warm:
            base_m = float(s + 1) / float(warm)
        else:
            prog = float(s - warm) / max(1, total_steps - warm)
            base_m = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        return base_m * (hyst_decay ** st_idx)

    print(f"[{tag}] START params={model.param_count()} muon={use_muon} guard_replay={use_guard_replay}", flush=True)
    for st_idx, st in enumerate(ABL_STAGES):
        sh = shards[st]
        st_losses: list[float] = []
        if st_idx > 0:
            prev_st = ABL_STAGES[st_idx - 1]
            if guard is not None:
                c_in, c_tgt, c_wt, c_am, c_doc, _ = shards[prev_st].sample_batch(rng, min(8, shards[prev_st].n_rows), dev)
                def _cons_loss(m_arg: torch.nn.Module, t_arg: torch.Tensor) -> torch.Tensor:
                    with torch.amp.autocast(dev.type, dtype=torch.float16, enabled=use_amp):
                        m_c = m_arg.forward_with_meta(t_arg, doc_ids=c_doc)
                        l_c, _ = hyperion_x17_loss(m_c, c_tgt, c_wt, answer_mask=c_am, use_world_model=m_arg.cfg.use_world_model)
                    return l_c
                guard.consolidate_stage(model, c_in, stage_id=prev_st, doc_ids=c_doc, mas_loss_fn=_cons_loss)
            elif (not is_hyp) and model.cfg.use_protection:
                c_in, _, _, _, _, _ = shards[prev_st].sample_batch(rng, min(4, shards[prev_st].n_rows), dev)
                model.consolidate_all(c_in, max_rank=24)

        model.train()
        for ls in range(1, steps_per_stage + 1):
            mult = _lr_mult(step, st_idx)
            for pg in opt.param_groups:
                base_lr = pg.get("initial_lr", pg["lr"])
                if "initial_lr" not in pg:
                    pg["initial_lr"] = base_lr
                pg["lr"] = base_lr * mult

            inp, tgt, wt, am, doc_ids, _ = sh.sample_batch(rng, batch_size, dev)
            real_toks += int((inp != PAD).sum().item())
            saved_p = None if is_hyp else model.snapshot_protected()

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(dev.type, dtype=torch.float16, enabled=use_amp):
                meta = model.forward_with_meta(inp, doc_ids=doc_ids)
                if is_hyp:
                    loss, _ = hyperion_x17_loss(meta, tgt, wt, answer_mask=am, use_world_model=model.cfg.use_world_model)
                else:
                    loss, _ = astra_v3_loss(meta, tgt, wt, answer_mask=am, use_world_model=model.cfg.use_world_model)
                if guard is not None and st_idx > 0:
                    loss = loss + guard.ewc_penalty(model)

            # Sparse replay mix every `replay_every` steps after S1
            if replay is not None and st_idx > 0 and replay_every > 0 and (ls % replay_every == 0) and len(replay) > 0:
                rb = replay.sample_shifted_batch(max(2, batch_size // 2), dev)
                r_inp, r_tgt, r_wt, r_am, r_doc, _ = rb
                real_toks += int((r_inp != PAD).sum().item())
                with torch.amp.autocast(dev.type, dtype=torch.float16, enabled=use_amp):
                    r_meta = model.forward_with_meta(r_inp, doc_ids=r_doc)
                    r_loss, _ = hyperion_x17_loss(r_meta, r_tgt, r_wt, answer_mask=r_am, use_world_model=model.cfg.use_world_model)
                loss = 0.75 * loss + 0.25 * r_loss

            if replay is not None and (ls % 4 == 0):
                # Reconstruct full [B, L+1] packed sequences for buffer storage
                tok_full = torch.cat([inp, tgt[:, -1:]], dim=1)
                wt_full = torch.cat([torch.zeros_like(wt[:, :1]), wt], dim=1)
                am_full = torch.cat([torch.zeros_like(am[:, :1]), am], dim=1)
                doc_full = torch.cat([doc_ids, doc_ids[:, -1:]], dim=1)
                with torch.no_grad():
                    surp = float(loss.detach().item())
                replay.add_batch(tok_full, wt_full, am_full, doc_full, stage_id=st, surprise_scores=[surp] * tok_full.size(0))

            if guard is not None and st_idx == 0 and (ls % 8 == 0):
                guard.observe_routes(meta["routes"])

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            if guard is not None and st_idx > 0:
                guard.scale_expert_gradients(model)
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            if gn > 1.0:
                clipped_steps += 1
            if guard is not None:
                guard.protected_step(model, opt, scaler=scaler)
            else:
                scaler.step(opt)
                if saved_p:
                    model.apply_protected_projection(saved_p)
            scaler.update()

            step += 1
            lv = float(loss.detach().item())
            st_losses.append(lv)
            a_acc, a_mrg, n_a = _formation_metrics(meta["logits"], tgt, am)
            if n_a > 0:
                ans_acc_sum += a_acc
                margin_sum += a_mrg
                ans_obs += 1
            saved_frac_sum += float(meta.get("compute_saved_frac", 0.0))

        loss_by_stage[st] = [round(st_losses[0], 4), round(sum(st_losses[-10:]) / max(1, len(st_losses[-10:])), 4)]
        if st == "S1":
            model.eval()
            s1_before_corr = collect_episode_correctness(model, eval_splits["S1"], dev, max_new_tokens=4)
            s1_before_acc = sum(1 for v in s1_before_corr.values() if v) / max(1, len(s1_before_corr))
            print(f"[{tag}]   after S1: direct_acc={s1_before_acc:.4f} loss={loss_by_stage[st]}", flush=True)
        else:
            print(f"[{tag}]   after {st}: loss={loss_by_stage[st]}", flush=True)

    train_wall_s = time.perf_counter() - t0
    t_ev = time.perf_counter()
    model.eval()
    # Direct exact-gen & per-example forgetting (fast & zero-shortcut!)
    s1_after_corr = collect_episode_correctness(model, eval_splits["S1"], dev, max_new_tokens=4)
    s1_forgetting = eval_per_example_forgetting(s1_before_corr or {}, s1_after_corr)
    s2_corr = collect_episode_correctness(model, eval_splits["S2"], dev, max_new_tokens=4)
    s5_corr = collect_episode_correctness(model, eval_splits["S5"], dev, max_new_tokens=4)
    s6_corr = collect_episode_correctness(model, eval_splits["S6"], dev, max_new_tokens=4)
    s1_4w = eval_4way_contract(model, eval_splits["S1"][:6], dev, max_new_direct=4, max_new_trace=10)
    s2_4w = eval_4way_contract(model, eval_splits["S2"][:6], dev, max_new_direct=4, max_new_trace=10)
    dgen = eval_depth_gen_suite(model, depth_suite, dev, max_new_tokens=4)
    sealed_corr = collect_episode_correctness(model, sealed_eps, dev, max_new_tokens=4)
    cenv = run_hyperion_continuous_env(model, dev, n_steps=16)
    voi = run_active_voi_benchmark(model, dev, n_trials=6, max_queries=4)
    rt_bpb = eval_real_text_bpb(model, dev, REPO_ROOT)
    eval_wall_s = time.perf_counter() - t_ev

    out = {
        "arm": tag,
        "params": model.param_count(),
        "use_muon": use_muon,
        "use_guard_replay": use_guard_replay,
        "train_wall_s": round(train_wall_s, 2),
        "eval_wall_s": round(eval_wall_s, 2),
        "real_tokens": real_toks,
        "tok_per_sec": round(real_toks / max(1e-3, train_wall_s), 1),
        "clip_fraction": round(clipped_steps / max(1, step), 4),
        "mean_ans_tok_acc": round(ans_acc_sum / max(1, ans_obs), 4),
        "mean_gold_margin": round(margin_sum / max(1, ans_obs), 4),
        "mean_compute_saved_frac": round(saved_frac_sum / max(1, step), 4),
        "loss_by_stage": loss_by_stage,
        "S1_before_acc": round(s1_before_acc, 4),
        "S1_after_acc": round(sum(1 for v in s1_after_corr.values() if v) / max(1, len(s1_after_corr)), 4),
        "S1_forgetting": s1_forgetting,
        "S2_direct_acc": round(sum(1 for v in s2_corr.values() if v) / max(1, len(s2_corr)), 4),
        "S5_direct_acc": round(sum(1 for v in s5_corr.values() if v) / max(1, len(s5_corr)), 4),
        "S6_direct_acc": round(sum(1 for v in s6_corr.values() if v) / max(1, len(s6_corr)), 4),
        "S1_forced_acc": round(float(s1_4w["forced_answer_marker"]["exact_acc"]), 4),
        "S2_forced_acc": round(float(s2_4w["forced_answer_marker"]["exact_acc"]), 4),
        "S1_tf_acc": round(float(s1_4w["teacher_forced_gold"]["exact_acc"]), 4),
        "S1_first_gold_mass": round(float(s1_4w["direct_bare"]["mean_first_mass_gold_byte"]), 4),
        "depth_gen_id_acc": round(float(dgen["id_acc_d_le_4"]), 4),
        "depth_gen_ood_acc": round(float(dgen["ood_acc_d_gt_4"]), 4),
        "sealed_direct_acc": round(sum(1 for v in sealed_corr.values() if v) / max(1, len(sealed_corr)), 4),
        "cenv_model_acc": round(float(cenv["model_acc"]), 4),
        "cenv_copy_dummy": round(float(cenv["copy_dummy_acc"]), 4),
        "cenv_maj_dummy": round(float(cenv["majority_dummy_acc"]), 4),
        "voi_solve_acc": round(float(voi["neural_model"]["solve_acc"]), 4),
        "voi_mean_q": round(float(voi["neural_model"]["mean_queries_to_solve"]), 3),
        "real_text_bpb": round(float(rt_bpb["neural_bpb"]), 4),
        "byte_3gram_bpb": round(float(rt_bpb["byte_ngram_order3_bpb"]), 4),
    }
    print(f"[{tag}] DONE train={out['train_wall_s']}s eval={out['eval_wall_s']}s S1={out['S1_before_acc']}->{out['S1_after_acc']} (fgt={s1_forgetting['forgotten']}) S2={out['S2_direct_acc']} S5={out['S5_direct_acc']} S6={out['S6_direct_acc']} dID={out['depth_gen_id_acc']} dOOD={out['depth_gen_ood_acc']} clip={out['clip_fraction']} ans_tok={out['mean_ans_tok_acc']} mrg={out['mean_gold_margin']} bpb={out['real_text_bpb']}", flush=True)
    del model, opt, scaler
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps-per-stage", type=int, default=140)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=17401)
    ap.add_argument("--lr-muon", type=float, default=1.2e-2)
    ap.add_argument("--lr-adamw", type=float, default=1.2e-3)
    ap.add_argument("--replay-every", type=int, default=8)
    ap.add_argument("--ewc-lambda", type=float, default=0.5)
    ap.add_argument("--max-rank", type=int, default=32)
    ap.add_argument("--hyst-decay", type=float, default=0.7)
    ap.add_argument("--arms", type=str, default=",".join(DEFAULT_ARMS))
    ap.add_argument("--out-json", type=str, required=True)
    ap.add_argument("--exit-threshold", type=float, default=0.90)
    ap.add_argument("--depth-mode", type=str, default="token_adaptive")
    ap.add_argument("--label", type=str, default="")
    args = ap.parse_args()

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[ABLATION] dev={dev} steps/stage={args.steps_per_stage} bs={args.batch_size} seed={args.seed}", flush=True)

    # Build leak-free 8-stage shards & eval splits (shared across ALL arms!)
    bundle = build_8stage_shards(
        n_train_per_stage=160, n_eval_per_stage=12, fmt="direct", n_rows=96, seq_len=160, seed=args.seed
    )
    shards = bundle["shards"]
    eval_splits = {st: bundle["eval_episodes"][st] for st in ABL_STAGES}
    train_hashes = bundle["all_train_hashes"]
    depth_suite = build_depth_gen_suite(
        n_train_per_depth=8, n_eval_per_depth=4, eval_depths=(2, 4, 6, 8), seq_len=160, seed=args.seed + 500, exclude_raw_hashes=train_hashes
    )
    sealed_eps = make_hyperion_sealed_cases(n_episodes=8, seed=991701, exclude_raw_hashes=train_hashes)
    dedup = {st: bundle["dedup_audit"][st]["passed"] for st in ABL_STAGES}
    dedup["D_SEALED"] = audit_split_against_exposure(shards, sealed_eps)["passed"]
    print(f"[DEDUP] {dedup}", flush=True)

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    ov = {"exit_threshold": float(args.exit_threshold), "depth_mode": str(args.depth_mode)}
    results = []
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    for arm in arms:
        results.append(
            _run_arm(
                arm=arm,
                seed=int(args.seed),
                steps_per_stage=int(args.steps_per_stage),
                batch_size=int(args.batch_size),
                lr_muon=float(args.lr_muon),
                lr_adamw=float(args.lr_adamw),
                replay_every=int(args.replay_every),
                ewc_lambda=float(args.ewc_lambda),
                max_rank=int(args.max_rank),
                hyst_decay=float(args.hyst_decay),
                dev=dev,
                shards=shards,
                eval_splits=eval_splits,
                depth_suite=depth_suite,
                sealed_eps=sealed_eps,
                overrides=ov,
                label=(f"{arm}_{args.label}" if args.label else None),
            )
        )
        # Checkpoint partial results after each arm!
        out_p.write_text(json.dumps({
            "schema": "hyperion-x17-local-ablation-v1",
            "device": str(dev),
            "steps_per_stage": int(args.steps_per_stage),
            "batch_size": int(args.batch_size),
            "seed": int(args.seed),
            "lr_muon": float(args.lr_muon),
            "lr_adamw": float(args.lr_adamw),
            "replay_every": int(args.replay_every),
            "ewc_lambda": float(args.ewc_lambda),
            "max_rank": int(args.max_rank),
            "hyst_decay": float(args.hyst_decay),
            "overrides": ov,
            "dedup_passed": dedup,
            "results": results,
        }, indent=2), encoding="utf-8")
    payload = {
        "schema": "hyperion-x17-local-ablation-v1",
        "device": str(dev),
        "steps_per_stage": int(args.steps_per_stage),
        "batch_size": int(args.batch_size),
        "seed": int(args.seed),
        "lr_muon": float(args.lr_muon),
        "lr_adamw": float(args.lr_adamw),
        "replay_every": int(args.replay_every),
        "ewc_lambda": float(args.ewc_lambda),
        "max_rank": int(args.max_rank),
        "hyst_decay": float(args.hyst_decay),
        "overrides": ov,
        "dedup_passed": dedup,
        "results": results,
    }
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
