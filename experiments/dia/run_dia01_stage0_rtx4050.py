"""Live RTX 4050 proof runner for ANRQ · DIA-01 Stage 0.5 & DIA-02 (branch BALAH).

Runs all 5 experimental families sequentially under a strict 55% VRAM cap:
  - F1 DIA-Transfer (`MODULUS=23`, `3` seeds x `2` task orders, train `0..17` / unseen `18..22`,
     all 7 controls + zero-shot 2-skill->16-skill renamed alphabet transfer)
  - F2 DIA-ActiveTeacher (`3` seeds, 6 strategies, truly low-info passive tail `x=10..12`)
  - F3 DIA-Growth (`3` seeds, capacity-bound 2-step multi-register GF(23) task, exact widening)
  - F4 DIA-Metacog (`3` seeds, 96 counterfactual pairs w/ per-pair breakdown + belief revision)
  - F5 DIA-02 Unified 7-Stage Lifecycle (`AnRqUnifiedMind`, 3 seeds)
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

from experiments.dia import DIA_BRANCH, DIA_PROTOCOL_ID
from experiments.dia.dia_model import (
    ActiveBayesLearner,
    CompositionalSkillCore,
    EpisodicMemoryBaseline,
    ExpandableDIACore,
    FlatContinualBaseline,
    MetacogControllerDIA,
)
from experiments.dia.dia_unified import run_unified_7stage_lifecycle
from experiments.dia.gauntlet_dia import score_gauntlet_dia
from experiments.dia.world_dia import (
    ACTIVE_MODULUS,
    ACTIVE_QUERY_RULES,
    MODULUS,
    STAGE1_IDS,
    STAGE2_IDS,
    STAGE3_IDS,
    STAGE4_IDS,
    STAGE_MAP,
    TASK_ORDERS,
    TRAIN_XS,
    UNSEEN_EVAL_XS,
    make_corrupted_skill_override,
    make_growth_multistep_batch,
    make_heldout_perm,
    make_metacog_counterfactual_pairs,
    make_single_skill_batch,
    oracle_best_query,
)

SEEDS = [701, 727, 751]


def _reset_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


@torch.no_grad()
def _eval_skill_core(
    model: CompositionalSkillCore | FlatContinualBaseline,
    skill_ids: list[int],
    seed: int,
    device: torch.device,
    *,
    perm: list[int] | None = None,
    allowed_xs: list[int] | None = None,
    use_bridge: bool = False,
    override_tables: dict[int, list[int]] | None = None,
) -> float:
    model.eval()
    batch = make_single_skill_batch(
        skill_ids, seed, 9999, 320, perm=perm, allowed_xs=allowed_xs, override_tables=override_tables, split="eval"
    )
    sids = torch.tensor(batch["skill_id"], dtype=torch.long, device=device)
    xs = torch.tensor(batch["x"], dtype=torch.long, device=device)
    ys = torch.tensor(batch["y"], dtype=torch.long, device=device)
    if isinstance(model, CompositionalSkillCore):
        lp = model.forward_single(sids, xs, use_bridge=use_bridge)
    else:
        lp = model.forward_single(sids, xs)
    return float((lp.argmax(dim=-1) == ys).float().mean().item())


def _train_skill_stage(
    model: CompositionalSkillCore | FlatContinualBaseline,
    opt: torch.optim.Optimizer,
    skill_ids: list[int],
    seed: int,
    max_steps: int,
    device: torch.device,
    *,
    replay_ids: list[int] | None = None,
    batch_size: int = 32,
    early_stop_acc: float | None = None,
    eval_every: int = 1,
    perm: list[int] | None = None,
    allowed_xs: list[int] | None = None,
    eval_xs: list[int] | None = None,
    use_bridge: bool = False,
    override_tables: dict[int, list[int]] | None = None,
) -> tuple[int, float]:
    steps_to_90 = max_steps
    reached = False
    last_acc = 0.0
    for step in range(max_steps):
        model.train()
        batch = make_single_skill_batch(
            skill_ids, seed, step, batch_size, perm=perm, allowed_xs=allowed_xs, override_tables=override_tables
        )
        if replay_ids:
            rb = make_single_skill_batch(replay_ids, seed + 500, step, max(8, batch_size // 2))
            for k in ("skill_id", "x", "y"):
                batch[k] = batch[k] + rb[k]
        sids = torch.tensor(batch["skill_id"], dtype=torch.long, device=device)
        xs = torch.tensor(batch["x"], dtype=torch.long, device=device)
        ys = torch.tensor(batch["y"], dtype=torch.long, device=device)
        opt.zero_grad(set_to_none=True)
        if isinstance(model, CompositionalSkillCore):
            lp = model.forward_single(sids, xs, use_bridge=use_bridge)
        else:
            lp = model.forward_single(sids, xs)
        loss = F.nll_loss(lp, ys)
        if use_bridge and isinstance(model, CompositionalSkillCore):
            u = model.bridge.matrix()
            ent = -(u * u.clamp_min(1e-8).log()).sum(dim=-1).mean()
            loss = loss + 0.05 * ent
        loss.backward()
        opt.step()

        if early_stop_acc is not None and ((step + 1) % eval_every == 0 or step == max_steps - 1):
            last_acc = _eval_skill_core(
                model, skill_ids, seed + 17, device, perm=perm, allowed_xs=eval_xs, use_bridge=use_bridge, override_tables=override_tables
            )
            if last_acc >= early_stop_acc and not reached:
                steps_to_90 = step + 1
                reached = True
                break
    if not reached:
        last_acc = _eval_skill_core(
            model, skill_ids, seed + 17, device, perm=perm, allowed_xs=eval_xs, use_bridge=use_bridge, override_tables=override_tables
        )
    return steps_to_90, last_acc


# ---------------------------------------------------------------------------
# F1: DIA-Transfer (MODULUS=23, unseen inputs 18..22, 2->16 zero-shot bridge!)
# ---------------------------------------------------------------------------
def run_f1_transfer(device: torch.device) -> dict[str, Any]:
    print("\n=== F1: DIA-Transfer Stage 0.5 (GF(23), unseen x=18..22, 2->16 zero-shot bridge) ===", flush=True)
    raw_runs: list[dict[str, Any]] = []
    agg: dict[str, dict[str, list[float]]] = {
        k: {
            "s4_steps_to_90": [],
            "s4_final_acc": [],
            "s4_unseen_x_acc": [],
            "retention_s1_s3": [],
            "s4_renamed_acc": [],
            "s4_reached_90": [],
        }
        for k in (
            "dia0",
            "dia0_canonical",
            "dia0_reversed",
            "from_scratch",
            "plain_continual",
            "replay_only",
            "flat_continual",
            "episodic_only",
            "extra_flops_control",
        )
    }

    for seed in SEEDS:
        perm = make_heldout_perm(seed, 0, mod=MODULUS)
        for order_name, order_stages in TASK_ORDERS.items():
            prior_names = order_stages[:3]
            prior_ids = [sid for sn in prior_names for sid in STAGE_MAP[sn]]
            s4_ids = STAGE_MAP["S4"]
            stage_steps = 220
            s4_max_steps = 180

            # 1. DIA-0: CompositionalSkillCore + consolidation + Sinkhorn InterfaceBridge
            torch.manual_seed(seed)
            m = CompositionalSkillCore(MODULUS, max_skills=32, compositional=True, consolidate=True).to(device)
            opt = torch.optim.Adam(m.parameters(), lr=0.45)
            for sn in prior_names:
                _train_skill_stage(m, opt, STAGE_MAP[sn], seed + hash(sn) % 97, stage_steps, device, batch_size=64)
                m.consolidate_skills(STAGE_MAP[sn])
            # Train S4 strictly on x in 0..17 (batch=8, eval_every=1); stop when full-acc >= 0.90!
            s4_opt = torch.optim.Adam(m.parameters(), lr=0.30)
            s4_u, s4_acc = _train_skill_stage(
                m, s4_opt, s4_ids, seed + 404, s4_max_steps, device, batch_size=8, allowed_xs=TRAIN_XS, eval_xs=None, early_stop_acc=0.90, eval_every=1
            )
            s4_ux = _eval_skill_core(m, s4_ids, seed + 405, device, allowed_xs=UNSEEN_EVAL_XS)
            m.consolidate_skills(s4_ids)
            ret = _eval_skill_core(m, prior_ids, seed + 777, device)

            # Adapt ONLY InterfaceBridge on 3 symmetry-breaking skills ([0,1,4]) -> ZERO-SHOT eval on 15 unseen skills!
            m.bridge.reset_for_new_alphabet(seed + 88)
            for p in m.parameters():
                p.requires_grad_(False)
            m.bridge.align_logits.requires_grad_(True)
            b_opt = torch.optim.Adam([m.bridge.align_logits], lr=0.40)
            _train_skill_stage(m, b_opt, [0, 1, 4], seed + 909, 280, device, perm=perm, use_bridge=True, batch_size=64)
            held_15 = [s for s in range(18) if s not in (0, 1, 4)]
            ren_acc = _eval_skill_core(m, held_15, seed + 910, device, perm=perm, use_bridge=True)
            m.bridge.reset_identity()
            for p in m.parameters():
                p.requires_grad_(True)

            agg["dia0"]["s4_steps_to_90"].append(float(s4_u))
            agg["dia0"]["s4_final_acc"].append(s4_acc)
            agg["dia0"]["s4_unseen_x_acc"].append(s4_ux)
            agg["dia0"]["retention_s1_s3"].append(ret)
            agg["dia0"]["s4_renamed_acc"].append(ren_acc)
            agg["dia0"]["s4_reached_90"].append(1.0 if s4_acc >= 0.90 else 0.0)
            ord_key = f"dia0_{order_name}"
            agg[ord_key]["s4_steps_to_90"].append(float(s4_u))
            agg[ord_key]["s4_final_acc"].append(s4_acc)
            agg[ord_key]["s4_unseen_x_acc"].append(s4_ux)
            agg[ord_key]["retention_s1_s3"].append(ret)
            agg[ord_key]["s4_renamed_acc"].append(ren_acc)
            raw_runs.append(
                {
                    "arm": "dia0",
                    "seed": seed,
                    "order": order_name,
                    "s4_steps_to_90": s4_u,
                    "s4_acc": round(s4_acc, 4),
                    "s4_unseen_x": round(s4_ux, 4),
                    "retention": round(ret, 4),
                    "renamed_2to16_zeroshot": round(ren_acc, 4),
                }
            )

            # 2. From-scratch identical core on S4 (0..17 ONLY!)
            torch.manual_seed(seed)
            ms = CompositionalSkillCore(MODULUS, max_skills=32, compositional=True, consolidate=True).to(device)
            os_ = torch.optim.Adam(ms.parameters(), lr=0.30)
            scr_u, scr_acc = _train_skill_stage(
                ms, os_, s4_ids, seed + 404, s4_max_steps, device, batch_size=8, allowed_xs=TRAIN_XS, eval_xs=None, early_stop_acc=0.90, eval_every=1
            )
            scr_ux = _eval_skill_core(ms, s4_ids, seed + 405, device, allowed_xs=UNSEEN_EVAL_XS)
            agg["from_scratch"]["s4_steps_to_90"].append(float(scr_u))
            agg["from_scratch"]["s4_final_acc"].append(scr_acc)
            agg["from_scratch"]["s4_unseen_x_acc"].append(scr_ux)

            # 3. Extra-FLOPs control (2x batch = 16 on 0..17 ONLY!)
            torch.manual_seed(seed)
            me = CompositionalSkillCore(MODULUS, max_skills=32, compositional=True, consolidate=True).to(device)
            oe = torch.optim.Adam(me.parameters(), lr=0.30)
            ext_u, ext_acc = _train_skill_stage(
                me, oe, s4_ids, seed + 404, s4_max_steps, device, batch_size=16, allowed_xs=TRAIN_XS, eval_xs=None, early_stop_acc=0.90, eval_every=1
            )
            ext_ux = _eval_skill_core(me, s4_ids, seed + 405, device, allowed_xs=UNSEEN_EVAL_XS)
            agg["extra_flops_control"]["s4_steps_to_90"].append(float(ext_u))
            agg["extra_flops_control"]["s4_final_acc"].append(ext_acc)
            agg["extra_flops_control"]["s4_unseen_x_acc"].append(ext_ux)

            # 4. Plain continual & 5. Replay-only (flat, no composition/consolidation)
            for arm_name, use_rep in (("plain_continual", False), ("replay_only", True)):
                torch.manual_seed(seed)
                mc = CompositionalSkillCore(MODULUS, max_skills=32, compositional=False, consolidate=False).to(device)
                oc = torch.optim.Adam(mc.parameters(), lr=0.14)
                seen_ids: list[int] = []
                for sn in prior_names:
                    _train_skill_stage(mc, oc, STAGE_MAP[sn], seed + hash(sn) % 97, stage_steps, device, replay_ids=(seen_ids if use_rep else None))
                    seen_ids.extend(STAGE_MAP[sn])
                cu, cacc = _train_skill_stage(
                    mc, oc, s4_ids, seed + 404, s4_max_steps, device, batch_size=8, allowed_xs=TRAIN_XS, replay_ids=(seen_ids if use_rep else None), early_stop_acc=0.90, eval_every=1
                )
                cret = _eval_skill_core(mc, prior_ids, seed + 777, device)
                agg[arm_name]["s4_steps_to_90"].append(float(cu))
                agg[arm_name]["s4_final_acc"].append(cacc)
                agg[arm_name]["retention_s1_s3"].append(cret)

            # 6. FlatContinualBaseline (MLP)
            torch.manual_seed(seed)
            mf = FlatContinualBaseline(MODULUS, max_skills=32, width=64).to(device)
            of = torch.optim.Adam(mf.parameters(), lr=3e-3)
            for sn in prior_names:
                _train_skill_stage(mf, of, STAGE_MAP[sn], seed + hash(sn) % 97, stage_steps, device)
            fu, facc = _train_skill_stage(
                mf, of, s4_ids, seed + 404, s4_max_steps, device, batch_size=8, allowed_xs=TRAIN_XS, early_stop_acc=0.90, eval_every=1
            )
            fret = _eval_skill_core(mf, prior_ids, seed + 777, device)
            f_ren_acc = _eval_skill_core(mf, list(range(2, 18)), seed + 910, device, perm=perm)
            agg["flat_continual"]["s4_steps_to_90"].append(float(fu))
            agg["flat_continual"]["s4_final_acc"].append(facc)
            agg["flat_continual"]["retention_s1_s3"].append(fret)
            agg["flat_continual"]["s4_renamed_acc"].append(f_ren_acc)

            # 7. EpisodicMemoryBaseline
            epi = EpisodicMemoryBaseline(MODULUS)
            for sn in prior_names:
                for step in range(4):
                    b = make_single_skill_batch(STAGE_MAP[sn], seed + step, step, 32)
                    epi.observe(b["skill_id"], b["x"], b["y"])
            eb_tr = make_single_skill_batch(s4_ids, seed + 404, 0, 32, allowed_xs=TRAIN_XS)
            epi.observe(eb_tr["skill_id"], eb_tr["x"], eb_tr["y"])
            eb_ev = make_single_skill_batch(s4_ids, seed + 777, 9999, 320, split="eval")
            agg["episodic_only"]["s4_final_acc"].append(epi.predict_acc(eb_ev["skill_id"], eb_ev["x"], eb_ev["y"]))

    summary = {
        k: {m: v for m, v in vals.items()}
        | ({"s4_reached_90_rate": sum(vals["s4_reached_90"]) / max(1, len(vals["s4_reached_90"]))} if vals["s4_reached_90"] else {})
        for k, vals in agg.items()
    }
    print(
        f"  DIA-0 s4_steps={sum(agg['dia0']['s4_steps_to_90'])/6:.1f} vs scr={sum(agg['from_scratch']['s4_steps_to_90'])/6:.1f} "
        f"vs ext={sum(agg['extra_flops_control']['s4_steps_to_90'])/6:.1f} | unseen_x={sum(agg['dia0']['s4_unseen_x_acc'])/6:.3f} "
        f"(scr={sum(agg['from_scratch']['s4_unseen_x_acc'])/6:.3f}) | ret={sum(agg['dia0']['retention_s1_s3'])/6:.3f} "
        f"| ren_2to16={sum(agg['dia0']['s4_renamed_acc'])/6:.3f} vs flat={sum(agg['flat_continual']['s4_renamed_acc'])/6:.3f}",
        flush=True,
    )
    return {"summary": summary, "runs": raw_runs}


# ---------------------------------------------------------------------------
# F2: DIA-ActiveTeacher (clean diagnostic vs low-information passive tail)
# ---------------------------------------------------------------------------
def run_f2_active_teacher(device: torch.device) -> dict[str, Any]:
    print("\n=== F2: DIA-ActiveTeacher Stage 0.5 (64 rules, low-info passive tail x=10..12) ===", flush=True)
    strategies = ("passive", "random", "naive_entropy", "bayesian_eig", "learning_progress", "oracle_teacher")
    budgets = (1, 2, 3, 4)
    all_scores: dict[str, dict[str, list[float]]] = {st: {str(k): [] for k in budgets} for st in strategies}
    xs_all = torch.arange(ACTIVE_MODULUS, dtype=torch.long, device=device)
    rule_tensor = torch.tensor(ACTIVE_QUERY_RULES, dtype=torch.long, device=device)

    for seed in SEEDS:
        torch.manual_seed(seed)
        learner = ActiveBayesLearner(ACTIVE_MODULUS, num_hypotheses=64).to(device)
        opt = torch.optim.Adam(learner.parameters(), lr=0.05)
        for _ in range(450):
            learner.train()
            idx = torch.randint(0, 64, (64,), device=device)
            ay = rule_tensor[idx]
            ax = xs_all.unsqueeze(0).expand_as(ay)
            opt.zero_grad(set_to_none=True)
            learner.em_discovery_loss(ax, ay).backward()
            opt.step()

        learner.eval()
        rng = random.Random(f"f2-eval-{seed}")
        for st in strategies:
            for k in budgets:
                correct = total = 0
                for rid in range(64):
                    tbl = ACTIVE_QUERY_RULES[rid]
                    obs_x: list[int] = []
                    obs_y: list[int] = []
                    for q_i in range(k):
                        if st == "passive":
                            qx = (ACTIVE_MODULUS - 1) - q_i  # Low-information tail: 12, 11, 10, ...
                        elif st == "random":
                            qx = rng.choice([x for x in range(ACTIVE_MODULUS) if x not in obs_x])
                        elif st == "naive_entropy":
                            qx = learner.select_query_naive_entropy(obs_x, obs_y, device)
                        elif st == "bayesian_eig":
                            qx = learner.select_query_eig(obs_x, obs_y, device)
                        elif st == "learning_progress":
                            qx = learner.select_query_learning_progress(obs_x, obs_y, device)
                        elif st == "oracle_teacher":
                            qx = oracle_best_query(rid, obs_x, ACTIVE_QUERY_RULES)
                        else:
                            raise ValueError(st)
                        obs_x.append(qx)
                        obs_y.append(tbl[qx])

                    bx = torch.tensor([obs_x], dtype=torch.long, device=device)
                    by = torch.tensor([obs_y], dtype=torch.long, device=device)
                    with torch.no_grad():
                        _, _, pred_mats = learner.posterior(bx, by)
                    preds = pred_mats[0].argmax(dim=-1).tolist()
                    obs_set = set(obs_x)
                    for tx in range(ACTIVE_MODULUS):
                        if tx not in obs_set:
                            correct += int(preds[tx] == tbl[tx])
                            total += 1
                all_scores[st][str(k)].append(correct / float(max(1, total)))

    summary = {
        st: {"by_budget": {str(k): round(sum(vals) / len(vals), 4) for k, vals in bdict.items()}}
        for st, bdict in all_scores.items()
    }
    print(
        f"  K=2 unqueried acc: eig={summary['bayesian_eig']['by_budget']['2']:.3f} "
        f"lp={summary['learning_progress']['by_budget']['2']:.3f} "
        f"ent={summary['naive_entropy']['by_budget']['2']:.3f} "
        f"rnd={summary['random']['by_budget']['2']:.3f} "
        f"pas={summary['passive']['by_budget']['2']:.3f} "
        f"oracle={summary['oracle_teacher']['by_budget']['2']:.3f}",
        flush=True,
    )
    return {"summary": summary, "raw": all_scores}


# ---------------------------------------------------------------------------
# F3: DIA-Growth (Capacity-bound 2-step multi-register GF(23) task!)
# ---------------------------------------------------------------------------
@torch.no_grad()
def _eval_growth_multi(model: ExpandableDIACore, skill_ids: list[int], seed: int, device: torch.device) -> float:
    model.eval()
    b = make_growth_multistep_batch(skill_ids, seed, 9999, 256, split="eval")
    lp = model.forward_multistep(
        torch.tensor(b["initial"], device=device),
        torch.tensor(b["sid1"], device=device),
        torch.tensor(b["src1"], device=device),
        torch.tensor(b["dst1"], device=device),
        torch.tensor(b["sid2"], device=device),
        torch.tensor(b["src2"], device=device),
        torch.tensor(b["dst2"], device=device),
    )
    tgt = torch.tensor(b["final"], device=device)
    return float((lp.argmax(dim=-1) == tgt).float().mean().item())


def run_f3_growth(device: torch.device) -> dict[str, Any]:
    print("\n=== F3: DIA-Growth Stage 0.5 (capacity-bound 2-step GF(23) register task) ===", flush=True)
    all_s12 = STAGE1_IDS + STAGE2_IDS
    all_s123 = STAGE1_IDS + STAGE2_IDS + STAGE3_IDS
    all_s1234 = STAGE1_IDS + STAGE2_IDS + STAGE3_IDS + STAGE4_IDS

    # d_model=32, 3 layers: ff=16 (~23K) -> ff=256 (~92K) -> ff=1280 (~387K)
    ff_small, ff_mid, ff_large = 16, 256, 1280
    stage_steps = 450

    res: dict[str, dict[str, list[float]]] = {
        "fixed_small": {"final_acc": [], "lifetime_gflops": [], "params": []},
        "fixed_large": {"final_acc": [], "lifetime_gflops": [], "params": []},
        "expanded": {"final_acc": [], "lifetime_gflops": [], "params": [], "max_preservation_diff": []},
    }

    for seed in SEEDS:
        for arm_name, ff in (("fixed_small", ff_small), ("fixed_large", ff_large)):
            torch.manual_seed(seed)
            m = ExpandableDIACore(MODULUS, max_skills=32, d_model=32, init_ff=ff, n_layers=3).to(device)
            opt = torch.optim.Adam(m.parameters(), lr=4e-3)
            for st_i, pool in enumerate((STAGE1_IDS, all_s12, all_s123, all_s1234)):
                for step in range(stage_steps):
                    m.train()
                    b = make_growth_multistep_batch(pool, seed + st_i * 100, step, 64)
                    opt.zero_grad(set_to_none=True)
                    lp = m.forward_multistep(
                        torch.tensor(b["initial"], device=device),
                        torch.tensor(b["sid1"], device=device),
                        torch.tensor(b["src1"], device=device),
                        torch.tensor(b["dst1"], device=device),
                        torch.tensor(b["sid2"], device=device),
                        torch.tensor(b["src2"], device=device),
                        torch.tensor(b["dst2"], device=device),
                        track_flops=True,
                    )
                    tgt = torch.tensor(b["final"], device=device)
                    loss = F.nll_loss(lp.transpose(1, 2), tgt)
                    loss.backward()
                    opt.step()
            res[arm_name]["final_acc"].append(_eval_growth_multi(m, all_s1234, seed + 555, device))
            res[arm_name]["lifetime_gflops"].append(m.lifetime_flops / 1e9)
            res[arm_name]["params"].append(float(m.param_count()))

        torch.manual_seed(seed)
        me = ExpandableDIACore(MODULUS, max_skills=32, d_model=32, init_ff=ff_small, n_layers=3).to(device)
        opt = torch.optim.Adam(me.parameters(), lr=4e-3)
        max_pres_diff = 0.0
        pb = make_growth_multistep_batch(STAGE1_IDS, seed + 7, 0, 16, split="probe")
        p_args = (
            torch.tensor(pb["initial"], device=device),
            torch.tensor(pb["sid1"], device=device),
            torch.tensor(pb["src1"], device=device),
            torch.tensor(pb["dst1"], device=device),
            torch.tensor(pb["sid2"], device=device),
            torch.tensor(pb["src2"], device=device),
            torch.tensor(pb["dst2"], device=device),
        )

        for st_i, pool in enumerate((STAGE1_IDS, all_s12, all_s123, all_s1234)):
            if st_i in (2, 3):
                target_ff = ff_mid if st_i == 2 else ff_large
                me.eval()
                with torch.no_grad():
                    before = me.forward_multistep(*p_args)
                me.expand_ff(target_ff, seed=seed + st_i * 10)
                with torch.no_grad():
                    after = me.forward_multistep(*p_args)
                max_pres_diff = max(max_pres_diff, float((before - after).abs().max().item()))
                opt = torch.optim.Adam(me.parameters(), lr=4e-3)

            for step in range(stage_steps):
                me.train()
                b = make_growth_multistep_batch(pool, seed + st_i * 100, step, 64)
                opt.zero_grad(set_to_none=True)
                lp = me.forward_multistep(
                    torch.tensor(b["initial"], device=device),
                    torch.tensor(b["sid1"], device=device),
                    torch.tensor(b["src1"], device=device),
                    torch.tensor(b["dst1"], device=device),
                    torch.tensor(b["sid2"], device=device),
                    torch.tensor(b["src2"], device=device),
                    torch.tensor(b["dst2"], device=device),
                    track_flops=True,
                )
                tgt = torch.tensor(b["final"], device=device)
                loss = F.nll_loss(lp.transpose(1, 2), tgt)
                loss.backward()
                opt.step()

        res["expanded"]["final_acc"].append(_eval_growth_multi(me, all_s1234, seed + 555, device))
        res["expanded"]["lifetime_gflops"].append(me.lifetime_flops / 1e9)
        res["expanded"]["params"].append(float(me.param_count()))
        res["expanded"]["max_preservation_diff"].append(max_pres_diff)

    summary = {
        k: {
            "final_mean_acc": round(sum(v["final_acc"]) / len(v["final_acc"]), 4),
            "lifetime_gflops": round(sum(v["lifetime_gflops"]) / len(v["lifetime_gflops"]), 4),
            "final_params": int(v["params"][0]),
        }
        | ({"max_preservation_diff": v["max_preservation_diff"]} if "max_preservation_diff" in v else {})
        for k, v in res.items()
    }
    print(
        f"  small={summary['fixed_small']['final_mean_acc']:.3f} ({summary['fixed_small']['lifetime_gflops']:.3f} GF, {summary['fixed_small']['final_params']}p) "
        f"| expanded={summary['expanded']['final_mean_acc']:.3f} ({summary['expanded']['lifetime_gflops']:.3f} GF, diff={max(summary['expanded']['max_preservation_diff']):.2e}) "
        f"| large={summary['fixed_large']['final_mean_acc']:.3f} ({summary['fixed_large']['lifetime_gflops']:.3f} GF, {summary['fixed_large']['final_params']}p)",
        flush=True,
    )
    return {"summary": summary, "raw": res}


# ---------------------------------------------------------------------------
# F4: DIA-Metacog (Normalized residual MLP + 1500 steps + per-pair breakdown)
# ---------------------------------------------------------------------------
def run_f4_metacog(device: torch.device) -> dict[str, Any]:
    print("\n=== F4: DIA-Metacog Stage 0.5 (96 counterfactuals, per-pair breakdown + belief rev) ===", flush=True)
    mc_pairs_ok, act_pairs_ok, mc_regrets, act_regrets = [], [], [], []
    rev_accs, rev_cols = [], []
    per_type: dict[str, list[float]] = {"ACT_vs_QUERY": [], "QUERY_vs_ABSTAIN": [], "ACT_vs_COMPUTE": []}

    for seed in SEEDS:
        train_pairs = make_metacog_counterfactual_pairs(seed + 1000, n_per_type=160, split="train")
        test_pairs = make_metacog_counterfactual_pairs(seed, n_per_type=32, split="test")
        tr_cases = [c for p in train_pairs for c in p]
        fx_tr = torch.tensor([c["features"] for c in tr_cases], dtype=torch.float32, device=device)
        ut_tr = torch.tensor([c["utilities"] for c in tr_cases], dtype=torch.float32, device=device)
        ba_tr = torch.tensor([c["best_action"] for c in tr_cases], dtype=torch.long, device=device)

        torch.manual_seed(seed)
        ctrl = MetacogControllerDIA(in_dim=8, hidden=64).to(device)
        opt = torch.optim.AdamW(ctrl.parameters(), lr=1e-2, weight_decay=1e-3)
        total_steps = 1500
        for step in range(total_steps):
            prog = step / float(max(1, total_steps - 1))
            lr_now = 1e-4 + (1e-2 - 1e-4) * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = lr_now
            ctrl.train()
            opt.zero_grad(set_to_none=True)
            logits = ctrl(fx_tr)
            probs = F.softmax(logits, dim=-1)
            regret_loss = (ut_tr.max(dim=-1).values - (probs * ut_tr).sum(dim=-1)).mean()
            loss = 12.0 * regret_loss + 0.5 * F.cross_entropy(logits, ba_tr)
            loss.backward()
            opt.step()

        ctrl.eval()
        both_ok = act_both_ok = 0
        reg_sum = act_reg_sum = 0.0
        pt_ok: dict[str, int] = {k: 0 for k in per_type}
        pt_tot: dict[str, int] = {k: 0 for k in per_type}
        with torch.no_grad():
            for ca, cb in test_pairs:
                pa = int(ctrl(torch.tensor([ca["features"]], dtype=torch.float32, device=device)).argmax(dim=-1).item())
                pb = int(ctrl(torch.tensor([cb["features"]], dtype=torch.float32, device=device)).argmax(dim=-1).item())
                ok = pa == ca["best_action"] and pb == cb["best_action"]
                both_ok += int(ok)
                pt_ok[ca["pair_type"]] += int(ok)
                pt_tot[ca["pair_type"]] += 1
                if 0 == ca["best_action"] and 0 == cb["best_action"]:
                    act_both_ok += 1
                reg_sum += (max(ca["utilities"]) - ca["utilities"][pa]) + (max(cb["utilities"]) - cb["utilities"][pb])
                act_reg_sum += (max(ca["utilities"]) - ca["utilities"][0]) + (max(cb["utilities"]) - cb["utilities"][0])

        n_p = len(test_pairs)
        mc_pairs_ok.append(both_ok / float(n_p))
        act_pairs_ok.append(act_both_ok / float(n_p))
        mc_regrets.append(reg_sum / float(2 * n_p))
        act_regrets.append(act_reg_sum / float(2 * n_p))
        for k in per_type:
            per_type[k].append(pt_ok[k] / float(max(1, pt_tot[k])))

        # Targeted belief revision on GF(23)
        corrupt = make_corrupted_skill_override(skill_id=8)
        torch.manual_seed(seed)
        core = CompositionalSkillCore(MODULUS, max_skills=32, compositional=True, consolidate=True).to(device)
        co = torch.optim.Adam(core.parameters(), lr=0.45)
        _train_skill_stage(core, co, STAGE1_IDS, seed + 1, 220, device, batch_size=64)
        core.consolidate_skills(STAGE1_IDS)
        _train_skill_stage(core, co, STAGE2_IDS, seed + 2, 220, device, batch_size=64, override_tables=corrupt)
        core.consolidate_skills(STAGE2_IDS)
        others = STAGE1_IDS + [sid for sid in STAGE2_IDS if sid != 8]
        before_others = _eval_skill_core(core, others, seed + 77, device)
        core.unlock_skill_for_revision(8)
        rev_opt = torch.optim.Adam(core.parameters(), lr=0.45)
        _train_skill_stage(core, rev_opt, [8], seed + 303, 120, device, batch_size=64)
        core.consolidate_skills([8])
        rev_accs.append(_eval_skill_core(core, [8], seed + 99, device))
        rev_cols.append(max(0.0, before_others - _eval_skill_core(core, others, seed + 77, device)))

    summary = {
        "metacog": {
            "paired_both_correct_mean": round(sum(mc_pairs_ok) / len(mc_pairs_ok), 4),
            "paired_both_correct_min": round(min(mc_pairs_ok), 4),
            "utility_regret_mean": round(sum(mc_regrets) / len(mc_regrets), 4),
            "per_pair_type_mean": {k: round(sum(v) / len(v), 4) for k, v in per_type.items()},
        },
        "always_act": {
            "paired_both_correct_mean": round(sum(act_pairs_ok) / len(act_pairs_ok), 4),
            "utility_regret_mean": round(sum(act_regrets) / len(act_regrets), 4),
        },
        "belief_revision": {
            "revised_skill_acc_mean": round(sum(rev_accs) / len(rev_accs), 4),
            "collateral_forgetting_mean": round(sum(rev_cols) / len(rev_cols), 4),
        },
    }
    print(
        f"  metacog paired={summary['metacog']['paired_both_correct_mean']:.3f} (min={summary['metacog']['paired_both_correct_min']:.3f}, "
        f"regret={summary['metacog']['utility_regret_mean']:.4f}, types={summary['metacog']['per_pair_type_mean']}) "
        f"| rev_acc={summary['belief_revision']['revised_skill_acc_mean']:.3f} coll={summary['belief_revision']['collateral_forgetting_mean']:.4f}",
        flush=True,
    )
    return {"summary": summary}


# ---------------------------------------------------------------------------
# F5: DIA-02 Unified 7-Stage Lifecycle (`AnRqUnifiedMind`)
# ---------------------------------------------------------------------------
def run_f5_unified_lifecycle(device: torch.device) -> dict[str, Any]:
    print("\n=== F5: DIA-02 Unified 7-Stage Lifecycle (AnRqUnifiedMind, 3 seeds) ===", flush=True)
    runs = []
    for seed in SEEDS:
        r = run_unified_7stage_lifecycle(seed, device)
        runs.append(r)
        print(
            f"  seed={seed}: birth={r['stage0_birth_acc']:.3f} s1={r['stage1_s1_acc']:.3f} s123={r['stage2_s123_acc']:.3f} "
            f"aq_k2={r['stage3_active_k2_eig_acc']:.3f} rev={r['stage4_revision_acc']:.3f}(col={r['stage4_collateral_forgetting']:.3f}) "
            f"ren_2to16={r['stage5_renamed_2to16_zeroshot_acc']:.3f} pol={r['stage6_polarity_flip_recovery_acc']:.3f} "
            f"s4_u={r['stage7_s4_steps_to_90']}(fresh={r['stage7_fresh_steps_to_90']}) "
            f"ux={r['stage7_s4_unseen_x_acc']:.3f}(fresh={r['stage7_fresh_unseen_x_acc']:.3f}) ret={r['stage7_final_retention_s1_s3']:.3f}",
            flush=True,
        )

    keys = [k for k in runs[0].keys() if k != "seed"]
    summary = {k: round(sum(float(r[k]) for r in runs) / len(runs), 4) for k in keys}
    return {"summary": summary, "runs": runs}


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA RTX 4050 required!")
    torch.cuda.set_per_process_memory_fraction(0.55)
    dev = torch.device("cuda:0")
    t0 = time.monotonic()
    print(f"[DIA-01/02 BALAH] Device={torch.cuda.get_device_name(0)} VRAM_cap=55% torch={torch.__version__}", flush=True)

    peaks: dict[str, float] = {}
    _reset_gpu()
    f1 = run_f1_transfer(dev)
    peaks["F1"] = round(torch.cuda.max_memory_allocated() / 1048576.0, 1)
    _reset_gpu()
    f2 = run_f2_active_teacher(dev)
    peaks["F2"] = round(torch.cuda.max_memory_allocated() / 1048576.0, 1)
    _reset_gpu()
    f3 = run_f3_growth(dev)
    peaks["F3"] = round(torch.cuda.max_memory_allocated() / 1048576.0, 1)
    _reset_gpu()
    f4 = run_f4_metacog(dev)
    peaks["F4"] = round(torch.cuda.max_memory_allocated() / 1048576.0, 1)
    _reset_gpu()
    f5 = run_f5_unified_lifecycle(dev)
    peaks["F5"] = round(torch.cuda.max_memory_allocated() / 1048576.0, 1)

    peak_mb = max(peaks.values())
    elapsed_s = round(time.monotonic() - t0, 2)
    raw = {"F1_transfer": f1, "F2_active_teacher": f2, "F3_growth": f3, "F4_metacog": f4, "F5_unified_lifecycle": f5}
    scorecard = score_gauntlet_dia(raw)

    out = {
        "protocol_id": DIA_PROTOCOL_ID,
        "branch": DIA_BRANCH,
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "seeds": SEEDS,
        "elapsed_s": elapsed_s,
        "peak_vram_mb": peak_mb,
        "peak_vram_by_family_mb": peaks,
        "gauntlet_dia": scorecard,
        "families": raw,
    }
    out_path = REPO_ROOT / "Experiment Result" / "BALAH" / "DIA01_STAGE05_AND_DIA02_PROOF.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"\n[DIA-01/02 BALAH] Done in {elapsed_s}s | peak_vram={peak_mb}MB | Saved -> {out_path}", flush=True)
    print("[DIA-01/02 BALAH] Gate Verdicts:", {k: v["verdict"] for k, v in scorecard["gates"].items()}, flush=True)


if __name__ == "__main__":
    main()
