"""Live RTX 4050 verification runner for ANRQ · Optimus-2 (branch BALAH).

Runs all 6 experimental families (`G1..G6`, 3 seeds `[701, 727, 751]`) sequentially under a
55% VRAM cap and saves full proof + exact DIA-02 reference audit to
`Experiment Result/BALAH/OPTIMUS2_PROOF.json`.
"""

from __future__ import annotations

import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.dia.dia_model import MetacogControllerDIA
from experiments.dia.world_dia import make_metacog_counterfactual_pairs
from experiments.optimus2 import OP2_BRANCH, OP2_MODEL_NAME, OP2_PROTOCOL_ID
from experiments.optimus2.gauntlet_op2 import score_gauntlet_op2
from experiments.optimus2.optimus2_model import (
    CausalDAGSkillCore,
    NoisyActiveBayesLearner,
    RawTokenBridgeOP2,
)
from experiments.optimus2.world_op2 import (
    ACTIVE_MODULUS,
    NOISY_ACTIVE_RULES,
    OP2_MODULUS,
    SKILL_TABLES,
    STAGE1_IDS,
    STAGE2_IDS,
    STAGE3_IDS,
    STAGE4_IDS,
    TRAIN_XS,
    UNSEEN_EVAL_XS,
    compute_exact_reference_audit,
    make_op2_local_override,
    make_op2_parent_revision_override,
    make_op2_perm,
    make_op2_polarity_perm,
    make_op2_raw_program_batch,
    make_op2_single_batch,
)

SEEDS = [701, 727, 751]


def _reset_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _mean(vals: list[float]) -> float:
    return round(sum(vals) / float(max(1, len(vals))), 4)


@torch.no_grad()
def _eval_dag(
    core: CausalDAGSkillCore,
    skill_ids: list[int],
    device: torch.device,
    *,
    allowed_xs: list[int] | None = None,
    perm: list[int] | None = None,
    override_tables: dict[int, list[int]] | None = None,
    use_bridge: bool = False,
) -> float:
    core.eval()
    domain = allowed_xs if allowed_xs is not None else list(range(OP2_MODULUS))
    inv = [0] * OP2_MODULUS
    if perm is not None:
        for i, q in enumerate(perm):
            inv[q] = i
    sids_l, xs_l, ys_l = [], [], []
    for sid in skill_ids:
        tbl = override_tables[sid] if (override_tables and sid in override_tables) else SKILL_TABLES[sid]
        for x in domain:
            y = perm[tbl[inv[x]]] if perm is not None else tbl[x]
            sids_l.append(sid)
            xs_l.append(x)
            ys_l.append(y)
    sids_t = torch.tensor(sids_l, dtype=torch.long, device=device)
    xs_t = torch.tensor(xs_l, dtype=torch.long, device=device)
    ys_t = torch.tensor(ys_l, dtype=torch.long, device=device)
    lp = core.forward_single(sids_t, xs_t, use_bridge=use_bridge)
    return float((lp.argmax(dim=-1) == ys_t).float().mean().item())


def _train_dag_stage(
    core: CausalDAGSkillCore,
    skill_ids: list[int],
    seed: int,
    steps: int,
    device: torch.device,
    *,
    lr: float = 0.03,
    batch_size: int = 128,
    allowed_xs: list[int] | None = None,
    override_tables: dict[int, list[int]] | None = None,
    track_flops: bool = False,
    param_mode: str = "all",
) -> None:
    if param_mode == "route_only":
        params = [core.comp_left_logits, core.comp_right_logits, core.comp_gate_logit]
        cached_prior = core.build_prior_P()
    elif param_mode == "ops_only":
        params = [p for sid in skill_ids for p in core.ops[sid].parameters() if p.requires_grad]
        cached_prior = None
    elif param_mode == "all":
        params = [core.log_scale] + [p for sid in skill_ids for p in core.ops[sid].parameters() if p.requires_grad]
        cached_prior = None
    else:
        raise ValueError(f"Unknown param_mode={param_mode!r}")
    opt = torch.optim.Adam(params, lr=lr)
    for step in range(steps):
        core.train()
        b = make_op2_single_batch(skill_ids, seed, step, batch_size, allowed_xs=allowed_xs, override_tables=override_tables)
        opt.zero_grad(set_to_none=True)
        loss = core.loss_single(
            torch.tensor(b["skill_id"], device=device),
            torch.tensor(b["x"], device=device),
            torch.tensor(b["y"], device=device),
            track_flops=track_flops,
            _cached_prior_P=cached_prior,
        )
        loss.backward()
        opt.step()


def _build_trained_dag_core(seed: int, device: torch.device, *, rank: int = 24) -> tuple[CausalDAGSkillCore, dict[str, Any]]:
    torch.manual_seed(seed)
    core = CausalDAGSkillCore(OP2_MODULUS, d_model=64, init_slots=32, max_slots=36, init_rank=rank, seed=seed).to(device)
    # Train S1 continuous latent primitives (NO [61,61] table!)
    _train_dag_stage(core, STAGE1_IDS, seed + 10, 420, device, lr=0.025, batch_size=128, param_mode="all")
    s1_edges = core.consolidate_skills(STAGE1_IDS, allow_compose=False)
    s1_acc = _eval_dag(core, STAGE1_IDS, device)

    # Train S2 & S3 via differentiable latent compositional routing -> commit LIVE DAG edges!
    _train_dag_stage(core, STAGE2_IDS, seed + 20, 260, device, lr=0.45, batch_size=128, param_mode="route_only")
    s2_edges = core.consolidate_skills(STAGE2_IDS, allow_compose=True, eval_xs=TRAIN_XS)
    _train_dag_stage(core, STAGE3_IDS, seed + 30, 260, device, lr=0.45, batch_size=128, param_mode="route_only")
    s3_edges = core.consolidate_skills(STAGE3_IDS, allow_compose=True, eval_xs=TRAIN_XS)
    ret_s123 = _eval_dag(core, STAGE1_IDS + STAGE2_IDS + STAGE3_IDS, device)
    return core, {"s1_acc": s1_acc, "ret_s123": ret_s123, "s1_edges": s1_edges, "s2_edges": s2_edges, "s3_edges": s3_edges}


# ---------------------------------------------------------------------------
# G1 & G2: Continuous Latent Transfer, Few-Shot vs Exact Ref & Causal DAG!
# ---------------------------------------------------------------------------
def run_g1_g2(device: torch.device) -> tuple[dict[str, Any], dict[str, Any]]:
    print("\n=== G1/G2: Optimus-2 Continuous Latent GF(61) Transfer + Live Causal DAG ===", flush=True)
    s4_full_l, s4_ux_l, scr_ux_l, ret_l = [], [], [], []
    fewshot: dict[str, list[float]] = {"2": [], "3": [], "4": []}
    p_rev_l, c16_prop_l, c24_prop_l, col_l = [], [], [], []
    loc16_l, p8_keep_l, s24_keep_l = [], [], []
    dag_checks: list[dict[str, Any]] = []

    for seed in SEEDS:
        core, info = _build_trained_dag_core(seed, device, rank=24)

        # G1: Few-shot S4 probes (k = 2, 3, 4 fixed random examples per skill -> unseen_x 45..60!)
        fs_prior_P = core.build_prior_P()
        for k in (2, 3, 4):
            # Snapshot state before k-shot probe
            l_save = core.comp_left_logits.data[STAGE4_IDS].clone()
            r_save = core.comp_right_logits.data[STAGE4_IDS].clone()
            g_save = core.comp_gate_logit.data[STAGE4_IDS].clone()
            rng_k = random.Random(f"op2-few-{seed}-{k}")
            sup_s, sup_x, sup_y = [], [], []
            for sid in STAGE4_IDS:
                for x in rng_k.sample(TRAIN_XS, k):
                    sup_s.append(sid)
                    sup_x.append(x)
                    sup_y.append(SKILL_TABLES[sid][x])
            fs_opt = torch.optim.Adam([core.comp_left_logits, core.comp_right_logits, core.comp_gate_logit], lr=0.35)
            st_t = torch.tensor(sup_s, device=device)
            xt_t = torch.tensor(sup_x, device=device)
            yt_t = torch.tensor(sup_y, device=device)
            for _ in range(90):
                fs_opt.zero_grad(set_to_none=True)
                loss = core.loss_single(st_t, xt_t, yt_t, _cached_prior_P=fs_prior_P)
                loss.backward()
                fs_opt.step()
            fewshot[str(k)].append(_eval_dag(core, STAGE4_IDS, device, allowed_xs=UNSEEN_EVAL_XS))
            with torch.no_grad():
                core.comp_left_logits.data[STAGE4_IDS].copy_(l_save)
                core.comp_right_logits.data[STAGE4_IDS].copy_(r_save)
                core.comp_gate_logit.data[STAGE4_IDS].copy_(g_save)

        # Full S4 training strictly on TRAIN_XS (0..44) -> eval strictly on UNSEEN_EVAL_XS (45..60)!
        _train_dag_stage(core, STAGE4_IDS, seed + 40, 320, device, lr=0.45, batch_size=128, allowed_xs=TRAIN_XS, param_mode="route_only")
        s4_edges = core.consolidate_skills(STAGE4_IDS, allow_compose=True, eval_xs=TRAIN_XS)
        s4_full_l.append(_eval_dag(core, STAGE4_IDS, device))
        s4_ux_l.append(_eval_dag(core, STAGE4_IDS, device, allowed_xs=UNSEEN_EVAL_XS))
        ret_l.append(_eval_dag(core, STAGE1_IDS + STAGE2_IDS + STAGE3_IDS, device))

        # From-scratch control on S4 (TRAIN_XS only)
        torch.manual_seed(seed)
        scr = CausalDAGSkillCore(OP2_MODULUS, d_model=64, init_slots=32, max_slots=36, init_rank=24, seed=seed).to(device)
        _train_dag_stage(scr, STAGE4_IDS, seed + 40, 180, device, lr=0.03, batch_size=96, allowed_xs=TRAIN_XS, param_mode="all")
        scr_ux_l.append(_eval_dag(scr, STAGE4_IDS, device, allowed_xs=UNSEEN_EVAL_XS))

        dag_checks.append(
            {
                "seed": seed,
                "s1_acc": round(info["s1_acc"], 4),
                "skill_16_edge": [int(core.node_mode[16]), int(core.dag_left[16]), int(core.dag_right[16])],
                "skill_24_edge": [int(core.node_mode[24]), int(core.dag_left[24]), int(core.dag_right[24])],
            }
        )

        # G2a: Causal Parent Revision on skill 8 (ZERO retraining on children 16 & 24!)
        unrelated = [s for s in range(32) if s not in (8, 16, 24)]
        before_unrel = _eval_dag(core, unrelated, device)
        rev_ov = make_op2_parent_revision_override(parent_id=8, delta=17)
        core.unlock_for_causal_revision(8)
        _train_dag_stage(core, [8], seed + 88, 350, device, lr=0.025, batch_size=128, override_tables=rev_ov, param_mode="ops_only")
        core.consolidate_skills([8], allow_compose=False)

        p_rev_l.append(_eval_dag(core, [8], device, override_tables=rev_ov))
        c16_prop_l.append(_eval_dag(core, [16], device, override_tables=rev_ov))
        c24_prop_l.append(_eval_dag(core, [24], device, override_tables=rev_ov))
        col_l.append(max(0.0, before_unrel - _eval_dag(core, unrelated, device)))

        # G2b: Local Override on child 16 ONLY (parent 8 & sibling 24 must stay 100% unchanged!)
        loc_ov = make_op2_local_override(child_id=16, delta=29)
        core.unlock_for_local_override(16)
        _train_dag_stage(core, [16], seed + 99, 350, device, lr=0.025, batch_size=128, override_tables=loc_ov, param_mode="ops_only")
        core.lock_local_override(16)

        loc16_l.append(_eval_dag(core, [16], device, override_tables=loc_ov))
        p8_keep_l.append(_eval_dag(core, [8], device, override_tables=rev_ov))
        s24_keep_l.append(_eval_dag(core, [24], device, override_tables=rev_ov))

        print(
            f"  seed={seed}: s1={info['s1_acc']:.3f} s4_ux={s4_ux_l[-1]:.3f}(scr={scr_ux_l[-1]:.3f}) "
            f"few2/3/4={fewshot['2'][-1]:.2f}/{fewshot['3'][-1]:.2f}/{fewshot['4'][-1]:.2f} | "
            f"causal_p8={p_rev_l[-1]:.3f} prop16={c16_prop_l[-1]:.3f} prop24={c24_prop_l[-1]:.3f} col={col_l[-1]:.4f} | "
            f"loc16={loc16_l[-1]:.3f} keep8={p8_keep_l[-1]:.3f} keep24={s24_keep_l[-1]:.3f}",
            flush=True,
        )

    g1 = {
        "s4_full_mean": _mean(s4_full_l),
        "s4_unseen_x_mean": _mean(s4_ux_l),
        "from_scratch_unseen_x_mean": _mean(scr_ux_l),
        "retention_s1_s3_mean": _mean(ret_l),
        "fewshot_unseen_x_mean": {k: _mean(v) for k, v in fewshot.items()},
        "dag_edges": dag_checks,
    }
    g2 = {
        "causal_parent_revised_mean": _mean(p_rev_l),
        "causal_child16_zero_retrain_mean": _mean(c16_prop_l),
        "causal_child24_zero_retrain_mean": _mean(c24_prop_l),
        "causal_unrelated_collateral_mean": _mean(col_l),
        "local_override_child16_mean": _mean(loc16_l),
        "local_override_parent8_unchanged_mean": _mean(p8_keep_l),
        "local_override_sibling24_unchanged_mean": _mean(s24_keep_l),
    }
    return g1, g2


# ---------------------------------------------------------------------------
# G3: Noisy-Teacher Active Querying (15% teacher label noise!)
# ---------------------------------------------------------------------------
def run_g3_noisy_active_teacher(device: torch.device) -> dict[str, Any]:
    print("\n=== G3: Noisy-Teacher Active Querying (15% teacher noise, K=1..4) ===", flush=True)
    noise_rate = 0.15
    xs_all = torch.arange(ACTIVE_MODULUS, dtype=torch.long, device=device)
    rule_t = torch.tensor(NOISY_ACTIVE_RULES, dtype=torch.long, device=device)
    res: dict[str, dict[str, list[float]]] = {st: {str(k): [] for k in (1, 2, 3, 4)} for st in ("eig", "random", "passive")}

    for seed in SEEDS:
        torch.manual_seed(seed)
        learner = NoisyActiveBayesLearner(ACTIVE_MODULUS, num_hypotheses=64, assumed_noise=noise_rate).to(device)
        opt = torch.optim.Adam(learner.parameters(), lr=0.05)
        for _ in range(450):
            learner.train()
            idx = torch.randint(0, 64, (64,), device=device)
            ay = rule_t[idx]
            ax = xs_all.unsqueeze(0).expand_as(ay)
            opt.zero_grad(set_to_none=True)
            learner.em_discovery_loss(ax, ay).backward()
            opt.step()

        learner.eval()
        for st in ("eig", "random", "passive"):
            for k in (1, 2, 3, 4):
                ok = tot = 0
                for trial in range(2):
                    rng = random.Random(f"op2-g3-{seed}-{st}-{k}-{trial}")
                    for rid in range(64):
                        tbl = NOISY_ACTIVE_RULES[rid]
                        ox: list[int] = []
                        oy: list[int] = []
                        for qi in range(k):
                            if st == "passive":
                                qx = (ACTIVE_MODULUS - 1) - qi
                            elif st == "random":
                                qx = rng.choice([x for x in range(ACTIVE_MODULUS) if x not in ox])
                            else:
                                qx = learner.select_query_eig(ox, oy, device)
                            true_y = tbl[qx]
                            # 15% teacher label noise!
                            if rng.random() < noise_rate:
                                obs_y = rng.choice([y for y in range(ACTIVE_MODULUS) if y != true_y])
                            else:
                                obs_y = true_y
                            ox.append(qx)
                            oy.append(obs_y)
                        bx = torch.tensor([ox], device=device)
                        by = torch.tensor([oy], device=device)
                        with torch.no_grad():
                            _, _, pred_clean = learner.posterior(bx, by)
                        preds = pred_clean[0].argmax(dim=-1).tolist()
                        oset = set(ox)
                        for tx in range(ACTIVE_MODULUS):
                            if tx not in oset:
                                ok += int(preds[tx] == tbl[tx])
                                tot += 1
                res[st][str(k)].append(ok / float(max(1, tot)))

    out = {
        "noise_rate": noise_rate,
        "eig_k3_clean_mean": _mean(res["eig"]["3"]),
        "random_k3_clean_mean": _mean(res["random"]["3"]),
        "passive_k3_clean_mean": _mean(res["passive"]["3"]),
        "by_strategy_and_budget": {st: {k: _mean(v) for k, v in d.items()} for st, d in res.items()},
    }
    print(f"  K=3 (15% noise): eig={out['eig_k3_clean_mean']:.3f} rnd={out['random_k3_clean_mean']:.3f} pas={out['passive_k3_clean_mean']:.3f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# G4: Expandable Compositional Operator Growth (HONESTLY fixes Optimus-1 F3!)
# ---------------------------------------------------------------------------
def run_g4_compositional_growth(device: torch.device) -> dict[str, Any]:
    print("\n=== G4: Expandable Compositional Growth (slots 8->16->32, rank 12->20->32) ===", flush=True)
    all_s = STAGE1_IDS + STAGE2_IDS + STAGE3_IDS + STAGE4_IDS
    sml_l, exp_l, lrg_l = [], [], []
    sml_gf, exp_gf, lrg_gf = [], [], []
    max_diff = 0.0

    for seed in SEEDS:
        # Fixed small (ONLY 8 operator slots -> physically cannot hold 32 skills!)
        torch.manual_seed(seed)
        ms = CausalDAGSkillCore(OP2_MODULUS, d_model=64, init_slots=8, max_slots=32, init_rank=12, seed=seed).to(device)
        _train_dag_stage(ms, STAGE1_IDS, seed + 1, 360, device, lr=0.025, batch_size=128, track_flops=True, param_mode="all")
        ms.consolidate_skills(STAGE1_IDS, allow_compose=False)
        # Slots 8..31 unavailable -> evaluate fixed_small across all 32 skills (only 0..7 learned!)
        sml_l.append(_eval_dag(ms, all_s, device))
        sml_gf.append(ms.lifetime_flops / 1e9)

        # Fixed large (32 slots, rank 32 from step 0 -> pays full 32-rank FLOPs even during Stage 1!)
        torch.manual_seed(seed)
        ml = CausalDAGSkillCore(OP2_MODULUS, d_model=64, init_slots=32, max_slots=32, init_rank=32, seed=seed).to(device)
        _train_dag_stage(ml, STAGE1_IDS, seed + 1, 360, device, lr=0.025, batch_size=128, track_flops=True, param_mode="all")
        ml.consolidate_skills(STAGE1_IDS, allow_compose=False)
        for sn_ids, off in ((STAGE2_IDS, 2), (STAGE3_IDS, 3), (STAGE4_IDS, 4)):
            _train_dag_stage(ml, sn_ids, seed + off, 260, device, lr=0.45, batch_size=128, track_flops=True, param_mode="route_only")
            ml.consolidate_skills(sn_ids, allow_compose=True, eval_xs=TRAIN_XS)
        lrg_l.append(_eval_dag(ml, all_s, device))
        lrg_gf.append(ml.lifetime_flops / 1e9)

        # Expanded (starts at 8 slots/rank 12 -> 16/20 -> 32/32 with EXACT 0.00e+00 preservation!)
        torch.manual_seed(seed)
        me = CausalDAGSkillCore(OP2_MODULUS, d_model=64, init_slots=8, max_slots=32, init_rank=12, seed=seed).to(device)
        _train_dag_stage(me, STAGE1_IDS, seed + 1, 360, device, lr=0.025, batch_size=128, track_flops=True, param_mode="all")
        me.consolidate_skills(STAGE1_IDS, allow_compose=False)

        px = torch.arange(OP2_MODULUS, device=device)
        ps = torch.zeros_like(px)
        with torch.no_grad():
            b1 = me.forward_single(ps, px)
        me.expand_capacity(16, 20, seed=seed + 10)
        with torch.no_grad():
            a1 = me.forward_single(ps, px)
        max_diff = max(max_diff, float((b1 - a1).abs().max().item()))

        _train_dag_stage(me, STAGE2_IDS, seed + 2, 260, device, lr=0.45, batch_size=128, track_flops=True, param_mode="route_only")
        me.consolidate_skills(STAGE2_IDS, allow_compose=True, eval_xs=TRAIN_XS)

        with torch.no_grad():
            b2 = me.forward_single(ps, px)
        me.expand_capacity(32, 32, seed=seed + 20)
        with torch.no_grad():
            a2 = me.forward_single(ps, px)
        max_diff = max(max_diff, float((b2 - a2).abs().max().item()))

        for sn_ids, off in ((STAGE3_IDS, 3), (STAGE4_IDS, 4)):
            _train_dag_stage(me, sn_ids, seed + off, 260, device, lr=0.45, batch_size=128, track_flops=True, param_mode="route_only")
            me.consolidate_skills(sn_ids, allow_compose=True, eval_xs=TRAIN_XS)
        exp_l.append(_eval_dag(me, all_s, device))
        exp_gf.append(me.lifetime_flops / 1e9)

    out = {
        "max_preservation_diff": max_diff,
        "fixed_small_final_mean": _mean(sml_l),
        "expanded_final_mean": _mean(exp_l),
        "fixed_large_final_mean": _mean(lrg_l),
        "fixed_small_gflops": _mean(sml_gf),
        "expanded_gflops": _mean(exp_gf),
        "fixed_large_gflops": _mean(lrg_gf),
    }
    print(
        f"  small={out['fixed_small_final_mean']:.3f} ({out['fixed_small_gflops']:.3f} GF) "
        f"| expanded={out['expanded_final_mean']:.3f} ({out['expanded_gflops']:.3f} GF, diff={max_diff:.2e}) "
        f"| large={out['fixed_large_final_mean']:.3f} ({out['fixed_large_gflops']:.3f} GF)",
        flush=True,
    )
    return out


# ---------------------------------------------------------------------------
# G5: Raw-Token RoPESpanParserV5 Fusion + GF(61) Polarity-Flip Bridge!
# ---------------------------------------------------------------------------
def run_g5_raw_and_bridge(device: torch.device) -> dict[str, Any]:
    print("\n=== G5: Raw-Token RoPESpanParserV5 Fusion + GF(61) Polarity-Flip Bridge ===", flush=True)
    raw_acc_l, pad16_agr_l, dist_agr_l, pol_l, perm_l = [], [], [], [], []
    skill_pool = STAGE1_IDS + STAGE2_IDS

    for seed in SEEDS:
        core, _ = _build_trained_dag_core(seed, device, rank=24)
        # 1. Train RawTokenBridgeOP2 through frozen latent DAG core
        torch.manual_seed(seed)
        rb = RawTokenBridgeOP2(width=64, max_skills=36).to(device)
        opt = torch.optim.Adam(rb.parameters(), lr=3e-3)
        for step in range(420):
            rb.train()
            b = make_op2_raw_program_batch(
                skill_pool, seed, step, 32, n_steps=2,
                inert_pad=random.Random(f"op2-pad-{seed}-{step}").choice((0, 4, 8, 12)),
                distractor_tokens=(random.Random(f"op2-dt-{seed}-{step}").choice((0, 2, 4)) if step % 2 == 0 else 0),
            )
            init = torch.tensor(b["initial"], device=device)
            raw = torch.tensor(b["raw_tokens"], device=device)
            tgt = torch.tensor(b["final"], device=device)
            opt.zero_grad(set_to_none=True)
            out = rb.forward_program(core, init, raw, n_steps=2, allowed_skills=skill_pool, return_aux=True)
            sa = out["step_aux"]
            loss_aux = (
                F.cross_entropy(sa["dst_logits"].reshape(-1, 4), torch.tensor(b["step_dst"], device=device).reshape(-1))
                + F.cross_entropy(sa["src_logits"].reshape(-1, 4), torch.tensor(b["step_src"], device=device).reshape(-1))
                + F.cross_entropy(sa["skill_logits"].reshape(-1, 36), torch.tensor(b["step_skill"], device=device).reshape(-1))
            )
            loss_ce = F.cross_entropy(out["final_logits"].transpose(1, 2), tgt)
            (loss_ce + loss_aux).backward()
            opt.step()

        rb.eval()
        with torch.no_grad():
            bc = make_op2_raw_program_batch(skill_pool, seed + 500, 0, 64, n_steps=2, inert_pad=0, distractor_tokens=0, split="eval")
            bp = make_op2_raw_program_batch(skill_pool, seed + 500, 0, 64, n_steps=2, inert_pad=16, distractor_tokens=0, split="eval")
            bd = make_op2_raw_program_batch(skill_pool, seed + 500, 0, 64, n_steps=2, inert_pad=0, distractor_tokens=4, split="eval")
            pc = rb.forward_program(core, torch.tensor(bc["initial"], device=device), torch.tensor(bc["raw_tokens"], device=device), 2, allowed_skills=skill_pool)["final_logits"].argmax(-1)
            pp = rb.forward_program(core, torch.tensor(bp["initial"], device=device), torch.tensor(bp["raw_tokens"], device=device), 2, allowed_skills=skill_pool)["final_logits"].argmax(-1)
            pd = rb.forward_program(core, torch.tensor(bd["initial"], device=device), torch.tensor(bd["raw_tokens"], device=device), 2, allowed_skills=skill_pool)["final_logits"].argmax(-1)
            tgt_e = torch.tensor(bc["final"], device=device)
            raw_acc_l.append(float((pc == tgt_e).float().mean().item()))
            pad16_agr_l.append(float((pc == pp).float().mean().item()))
            dist_agr_l.append(float((pc == pd).float().mean().item()))

        # 2. GF(61) Polarity-Flip & Random 61! Permutation Zero-Shot Transfer (4 symmetry-breaking skills -> 20 unseen!)
        train_bridge_sids = [0, 1, 6, 7]
        held_20 = [s for s in range(24) if s not in train_bridge_sids]
        for name, p_map, bucket in (
            ("pol", make_op2_polarity_perm(), pol_l),
            ("perm", make_op2_perm(seed, 5), perm_l),
        ):
            inv_p = [0] * OP2_MODULUS
            for i_q, q_v in enumerate(p_map):
                inv_p[q_v] = i_q
            bs_t = torch.repeat_interleave(torch.tensor(train_bridge_sids, device=device), OP2_MODULUS)
            bx_t = torch.arange(OP2_MODULUS, device=device).repeat(len(train_bridge_sids))
            by_t = torch.tensor([p_map[SKILL_TABLES[int(sv)][inv_p[int(xv)]]] for sv, xv in zip(bs_t.tolist(), bx_t.tolist())], device=device)

            core.bridge.reset_for_new_alphabet(seed + (11 if name == "pol" else 22))
            b_opt = torch.optim.Adam([core.bridge.align_logits], lr=0.40)
            for _ in range(400):
                b_opt.zero_grad(set_to_none=True)
                loss = core.loss_single(bs_t, bx_t, by_t, use_bridge=True)
                loss.backward()
                b_opt.step()
            bucket.append(_eval_dag(core, held_20, device, perm=p_map, use_bridge=True))
        core.bridge.reset_identity()
        print(f"  seed={seed}: raw_L2={raw_acc_l[-1]:.3f} pad16={pad16_agr_l[-1]:.3f} dist={dist_agr_l[-1]:.3f} pol_4to20={pol_l[-1]:.3f} perm_4to20={perm_l[-1]:.3f}", flush=True)

    return {
        "raw_L2_acc_mean": _mean(raw_acc_l),
        "pad16_agreement_mean": _mean(pad16_agr_l),
        "distractor_agreement_mean": _mean(dist_agr_l),
        "polarity_4to20_zeroshot_mean": _mean(pol_l),
        "random_perm_4to20_zeroshot_mean": _mean(perm_l),
    }


# ---------------------------------------------------------------------------
# G6: Utility-Regret Metacognition Counterfactuals (96 pairs x 3 seeds)
# ---------------------------------------------------------------------------
def run_g6_metacog(device: torch.device) -> dict[str, Any]:
    print("\n=== G6: Utility-Regret Metacognition (96 counterfactual pairs x 3 seeds) ===", flush=True)
    pairs_ok, regrets, act_regrets = [], [], []
    for seed in SEEDS:
        tr_p = make_metacog_counterfactual_pairs(seed + 1000, n_per_type=160, split="train")
        te_p = make_metacog_counterfactual_pairs(seed, n_per_type=32, split="test")
        tr_c = [c for p in tr_p for c in p]
        fx = torch.tensor([c["features"] for c in tr_c], dtype=torch.float32, device=device)
        ut = torch.tensor([c["utilities"] for c in tr_c], dtype=torch.float32, device=device)
        ba = torch.tensor([c["best_action"] for c in tr_c], dtype=torch.long, device=device)

        torch.manual_seed(seed)
        ctrl = MetacogControllerDIA(in_dim=8, hidden=64).to(device)
        opt = torch.optim.AdamW(ctrl.parameters(), lr=1e-2, weight_decay=1e-3)
        for step in range(1500):
            prog = step / 1499.0
            for pg in opt.param_groups:
                pg["lr"] = 1e-4 + (1e-2 - 1e-4) * 0.5 * (1.0 + math.cos(math.pi * prog))
            ctrl.train()
            opt.zero_grad(set_to_none=True)
            logits = ctrl(fx)
            probs = F.softmax(logits, dim=-1)
            reg_l = (ut.max(dim=-1).values - (probs * ut).sum(dim=-1)).mean()
            (12.0 * reg_l + 0.5 * F.cross_entropy(logits, ba)).backward()
            opt.step()

        ctrl.eval()
        ok = 0
        rs = ars = 0.0
        with torch.no_grad():
            for ca, cb in te_p:
                pa = int(ctrl(torch.tensor([ca["features"]], device=device)).argmax(-1).item())
                pb = int(ctrl(torch.tensor([cb["features"]], device=device)).argmax(-1).item())
                ok += int(pa == ca["best_action"] and pb == cb["best_action"])
                rs += (max(ca["utilities"]) - ca["utilities"][pa]) + (max(cb["utilities"]) - cb["utilities"][pb])
                ars += (max(ca["utilities"]) - ca["utilities"][0]) + (max(cb["utilities"]) - cb["utilities"][0])
        pairs_ok.append(ok / float(len(te_p)))
        regrets.append(rs / float(2 * len(te_p)))
        act_regrets.append(ars / float(2 * len(te_p)))
    out = {
        "paired_both_correct_mean": _mean(pairs_ok),
        "paired_min": round(min(pairs_ok), 4),
        "utility_regret_mean": _mean(regrets),
        "always_act_regret_mean": _mean(act_regrets),
    }
    print(f"  paired={out['paired_both_correct_mean']:.3f} (min={out['paired_min']:.3f}) regret={out['utility_regret_mean']:.4f} vs act={out['always_act_regret_mean']:.4f}", flush=True)
    return out


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA RTX 4050 required!")
    torch.cuda.set_per_process_memory_fraction(0.55)
    dev = torch.device("cuda:0")
    t0 = time.monotonic()
    print(f"[OPTIMUS-2/BALAH] Device={torch.cuda.get_device_name(0)} VRAM_cap=55% torch={torch.__version__}", flush=True)

    ref_audit = compute_exact_reference_audit(n_samples_per_k=200, seed=42)
    peaks: dict[str, float] = {}
    _reset_gpu()
    g1, g2 = run_g1_g2(dev)
    peaks["G1_G2"] = round(torch.cuda.max_memory_allocated() / 1048576.0, 1)
    _reset_gpu()
    g3 = run_g3_noisy_active_teacher(dev)
    peaks["G3"] = round(torch.cuda.max_memory_allocated() / 1048576.0, 1)
    _reset_gpu()
    g4 = run_g4_compositional_growth(dev)
    peaks["G4"] = round(torch.cuda.max_memory_allocated() / 1048576.0, 1)
    _reset_gpu()
    g5 = run_g5_raw_and_bridge(dev)
    peaks["G5"] = round(torch.cuda.max_memory_allocated() / 1048576.0, 1)
    _reset_gpu()
    g6 = run_g6_metacog(dev)
    peaks["G6"] = round(torch.cuda.max_memory_allocated() / 1048576.0, 1)

    raw = {
        "G1_latent_transfer": g1,
        "G2_causal_dag_revision": g2,
        "G3_noisy_active_teacher": g3,
        "G4_compositional_growth": g4,
        "G5_raw_parser_and_bridge": g5,
        "G6_metacog": g6,
    }
    scorecard = score_gauntlet_op2(raw)
    out = {
        "protocol_id": OP2_PROTOCOL_ID,
        "model_name": OP2_MODEL_NAME,
        "branch": OP2_BRANCH,
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "seeds": SEEDS,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "peak_vram_mb": max(peaks.values()),
        "peak_vram_by_family_mb": peaks,
        "exact_reference_audit_gf61": ref_audit,
        "gauntlet_op2": scorecard,
        "families": raw,
    }
    out_path = REPO_ROOT / "Experiment Result" / "BALAH" / "OPTIMUS2_PROOF.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"\n[OPTIMUS-2/BALAH] Done in {out['elapsed_s']}s | peak_vram={out['peak_vram_mb']}MB | Saved -> {out_path}", flush=True)
    print(f"[OPTIMUS-2/BALAH] Passed {scorecard['passed_gates']}/{scorecard['total_gates']} gates:", {k: v["verdict"] for k, v in scorecard["gates"].items()}, flush=True)


if __name__ == "__main__":
    main()
