"""Live RTX 4050 proof runner for ANRQ · DIA-01 Stage 0 (branch BALAH).

Runs all 4 experimental families sequentially under a strict 55% VRAM cap:
  - F1 DIA-Transfer (`3` seeds x `2` task orders, all 7 controls + `S4_RENAMED` bridge test)
  - F2 DIA-ActiveTeacher (`3` seeds, 6 query strategies across budgets K=1..4 on unqueried inputs)
  - F3 DIA-Growth (`3` seeds, `fixed_small` vs `fixed_large` vs `from_scratch` vs `expanded`)
  - F4 DIA-Metacog (`3` seeds, 96 held-out counterfactual pairs + targeted belief revision)

Saves full JSON report + GAUNTLET-DIA 10-metric scorecard to
`Experiment Result/BALAH/DIA01_STAGE0_PROOF.json`.
"""

from __future__ import annotations

import gc
import json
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
from experiments.dia.gauntlet_dia import score_gauntlet_dia
from experiments.dia.world_dia import (
    ACTIVE_QUERY_RULES,
    MODULUS,
    STAGE1_IDS,
    STAGE2_IDS,
    STAGE3_IDS,
    STAGE4_IDS,
    STAGE_MAP,
    TASK_ORDERS,
    make_corrupted_skill_override,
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
    use_bridge: bool = False,
    override_tables: dict[int, list[int]] | None = None,
) -> float:
    model.eval()
    batch = make_single_skill_batch(skill_ids, seed, 9999, 260, perm=perm, override_tables=override_tables, split="eval")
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
    eval_every: int = 10,
    perm: list[int] | None = None,
    use_bridge: bool = False,
    override_tables: dict[int, list[int]] | None = None,
) -> tuple[int, float]:
    steps_to_90 = max_steps
    reached = False
    last_acc = 0.0
    for step in range(max_steps):
        model.train()
        batch = make_single_skill_batch(skill_ids, seed, step, batch_size, perm=perm, override_tables=override_tables)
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
        loss.backward()
        opt.step()

        if early_stop_acc is not None and ((step + 1) % eval_every == 0 or step == max_steps - 1):
            last_acc = _eval_skill_core(model, skill_ids, seed + 17, device, perm=perm, use_bridge=use_bridge, override_tables=override_tables)
            if last_acc >= early_stop_acc and not reached:
                steps_to_90 = step + 1
                reached = True
                break
    if not reached:
        last_acc = _eval_skill_core(model, skill_ids, seed + 17, device, perm=perm, use_bridge=use_bridge, override_tables=override_tables)
    return steps_to_90, last_acc


# ---------------------------------------------------------------------------
# F1: DIA-Transfer (3 seeds x 2 task orders + all 7 controls + S4_RENAMED)
# ---------------------------------------------------------------------------
def run_f1_transfer(device: torch.device) -> dict[str, Any]:
    print("\n=== F1: DIA-Transfer (3 seeds x 2 orders x 7 controls + S4_RENAMED) ===", flush=True)
    raw_runs: list[dict[str, Any]] = []
    agg: dict[str, dict[str, list[float]]] = {
        k: {"s4_steps_to_90": [], "s4_final_acc": [], "retention_s1_s3": [], "s4_renamed_acc": [], "s4_reached_90": []}
        for k in ("dia0", "dia0_canonical", "dia0_reversed", "from_scratch", "plain_continual", "replay_only", "flat_continual", "episodic_only", "extra_flops_control")
    }

    for seed in SEEDS:
        perm = make_heldout_perm(seed, 0)
        for order_name, order_stages in TASK_ORDERS.items():
            prior_names = order_stages[:3]
            prior_ids = [sid for sn in prior_names for sid in STAGE_MAP[sn]]
            s4_ids = STAGE_MAP["S4"]
            stage_steps = 160
            s4_max_steps = 240

            # 1. DIA-0 (CompositionalSkillCore + consolidation + InterfaceBridge)
            torch.manual_seed(seed)
            m = CompositionalSkillCore(MODULUS, max_skills=32, compositional=True, consolidate=True).to(device)
            opt = torch.optim.Adam(m.parameters(), lr=0.12)
            for sn in prior_names:
                _train_skill_stage(m, opt, STAGE_MAP[sn], seed + hash(sn) % 97, stage_steps, device)
                m.consolidate_skills(STAGE_MAP[sn])
            s4_u, s4_acc = _train_skill_stage(m, opt, s4_ids, seed + 404, s4_max_steps, device, early_stop_acc=0.90, eval_every=4)
            m.consolidate_skills(s4_ids)
            ret = _eval_skill_core(m, prior_ids, seed + 777, device)

            # Adapt ONLY InterfaceBridge to unseen held-out permutation `perm` while freezing core!
            m.bridge.reset_for_new_alphabet(seed + 88)
            for p in m.parameters():
                p.requires_grad_(False)
            m.bridge.align_logits.requires_grad_(True)
            b_opt = torch.optim.Adam([m.bridge.align_logits], lr=0.25)
            _, ren_acc = _train_skill_stage(m, b_opt, s4_ids, seed + 909, 120, device, perm=perm, use_bridge=True, batch_size=32)
            m.bridge.reset_identity()
            for p in m.parameters():
                p.requires_grad_(True)

            agg["dia0"]["s4_steps_to_90"].append(float(s4_u))
            agg["dia0"]["s4_final_acc"].append(s4_acc)
            agg["dia0"]["retention_s1_s3"].append(ret)
            agg["dia0"]["s4_renamed_acc"].append(ren_acc)
            agg["dia0"]["s4_reached_90"].append(1.0 if s4_acc >= 0.90 else 0.0)
            ord_key = f"dia0_{order_name}"
            agg[ord_key]["s4_steps_to_90"].append(float(s4_u))
            agg[ord_key]["s4_final_acc"].append(s4_acc)
            agg[ord_key]["retention_s1_s3"].append(ret)
            agg[ord_key]["s4_renamed_acc"].append(ren_acc)
            raw_runs.append({"arm": "dia0", "seed": seed, "order": order_name, "s4_steps_to_90": s4_u, "s4_acc": round(s4_acc, 4), "retention": round(ret, 4), "s4_renamed": round(ren_acc, 4)})

            # 2. From-scratch identical CompositionalSkillCore on Stage 4 only (no prior consolidation)
            torch.manual_seed(seed)
            ms = CompositionalSkillCore(MODULUS, max_skills=32, compositional=True, consolidate=True).to(device)
            os_ = torch.optim.Adam(ms.parameters(), lr=0.12)
            scr_u, scr_acc = _train_skill_stage(ms, os_, s4_ids, seed + 404, s4_max_steps, device, early_stop_acc=0.90, eval_every=4)
            agg["from_scratch"]["s4_steps_to_90"].append(float(scr_u))
            agg["from_scratch"]["s4_final_acc"].append(scr_acc)

            # 3. Extra-FLOPs Stage-4-only control (2x batch = 64 -> 2x compute per update!)
            torch.manual_seed(seed)
            me = CompositionalSkillCore(MODULUS, max_skills=32, compositional=True, consolidate=True).to(device)
            oe = torch.optim.Adam(me.parameters(), lr=0.12)
            ext_u, ext_acc = _train_skill_stage(me, oe, s4_ids, seed + 404, s4_max_steps, device, batch_size=64, early_stop_acc=0.90, eval_every=4)
            agg["extra_flops_control"]["s4_steps_to_90"].append(float(ext_u))
            agg["extra_flops_control"]["s4_final_acc"].append(ext_acc)

            # 4. Plain continual (flat, no consolidation) & 5. Replay-only (flat + replay)
            for arm_name, use_rep in (("plain_continual", False), ("replay_only", True)):
                torch.manual_seed(seed)
                mc = CompositionalSkillCore(MODULUS, max_skills=32, compositional=False, consolidate=False).to(device)
                oc = torch.optim.Adam(mc.parameters(), lr=0.12)
                seen_ids: list[int] = []
                for sn in prior_names:
                    _train_skill_stage(mc, oc, STAGE_MAP[sn], seed + hash(sn) % 97, stage_steps, device, replay_ids=(seen_ids if use_rep else None))
                    seen_ids.extend(STAGE_MAP[sn])
                cu, cacc = _train_skill_stage(mc, oc, s4_ids, seed + 404, s4_max_steps, device, replay_ids=(seen_ids if use_rep else None), early_stop_acc=0.90, eval_every=4)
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
            fu, facc = _train_skill_stage(mf, of, s4_ids, seed + 404, s4_max_steps, device, early_stop_acc=0.90, eval_every=4)
            fret = _eval_skill_core(mf, prior_ids, seed + 777, device)
            f_ren_acc = _eval_skill_core(mf, s4_ids, seed + 909, device, perm=perm)
            agg["flat_continual"]["s4_steps_to_90"].append(float(fu))
            agg["flat_continual"]["s4_final_acc"].append(facc)
            agg["flat_continual"]["retention_s1_s3"].append(fret)
            agg["flat_continual"]["s4_renamed_acc"].append(f_ren_acc)

            # 7. EpisodicMemoryBaseline (lookup only, zero generalization)
            epi = EpisodicMemoryBaseline(MODULUS)
            for sn in prior_names:
                for step in range(4):
                    b = make_single_skill_batch(STAGE_MAP[sn], seed + step, step, 32)
                    epi.observe(b["skill_id"], b["x"], b["y"])
            eb_tr = make_single_skill_batch(s4_ids, seed + 404, 0, 24)
            epi.observe(eb_tr["skill_id"], eb_tr["x"], eb_tr["y"])
            eb_ev = make_single_skill_batch(s4_ids, seed + 777, 9999, 260, split="eval")
            e_acc = epi.predict_acc(eb_ev["skill_id"], eb_ev["x"], eb_ev["y"])
            agg["episodic_only"]["s4_final_acc"].append(e_acc)

    summary = {
        k: {
            m: v for m, v in vals.items()
        } | ({"s4_reached_90_rate": sum(vals["s4_reached_90"]) / max(1, len(vals["s4_reached_90"]))} if "s4_reached_90" in vals and vals["s4_reached_90"] else {})
        for k, vals in agg.items()
    }
    print(
        f"  DIA-0 s4_steps={sum(agg['dia0']['s4_steps_to_90'])/6:.1f} vs scratch={sum(agg['from_scratch']['s4_steps_to_90'])/6:.1f} "
        f"vs extra={sum(agg['extra_flops_control']['s4_steps_to_90'])/6:.1f} | ret={sum(agg['dia0']['retention_s1_s3'])/6:.3f} "
        f"| ren_dia={sum(agg['dia0']['s4_renamed_acc'])/6:.3f} vs flat={sum(agg['flat_continual']['s4_renamed_acc'])/6:.3f}",
        flush=True,
    )
    return {"summary": summary, "runs": raw_runs}


# ---------------------------------------------------------------------------
# F2: DIA-ActiveTeacher (learned [H, M, M] bank, 6 query strategies, K=1..4)
# ---------------------------------------------------------------------------
def run_f2_active_teacher(device: torch.device) -> dict[str, Any]:
    print("\n=== F2: DIA-ActiveTeacher (3 seeds, 6 strategies, budgets K=1..4) ===", flush=True)
    strategies = ("passive", "random", "naive_entropy", "bayesian_eig", "learning_progress", "oracle_teacher")
    budgets = (1, 2, 3, 4)
    all_scores: dict[str, dict[str, list[float]]] = {st: {str(k): [] for k in budgets} for st in strategies}
    xs_all = torch.arange(MODULUS, dtype=torch.long, device=device)

    for seed in SEEDS:
        torch.manual_seed(seed)
        learner = ActiveBayesLearner(MODULUS, num_hypotheses=64).to(device)
        opt = torch.optim.Adam(learner.parameters(), lr=0.05)

        # Learn the 64-rule hypothesis bank strictly from unlabeled full-table episodes via EM!
        rule_tensor = torch.tensor(ACTIVE_QUERY_RULES, dtype=torch.long, device=device)  # [64, 13]
        for step in range(450):
            learner.train()
            idx = torch.randint(0, 64, (64,), device=device)
            ay = rule_tensor[idx]  # [64, 13]
            ax = xs_all.unsqueeze(0).expand_as(ay)
            opt.zero_grad(set_to_none=True)
            loss = learner.em_discovery_loss(ax, ay)
            loss.backward()
            opt.step()

        learner.eval()
        rng = random.Random(f"f2-eval-{seed}")
        eval_rules = list(range(64))
        for st in strategies:
            for k in budgets:
                correct = 0
                total = 0
                for rid in eval_rules:
                    tbl = ACTIVE_QUERY_RULES[rid]
                    obs_x: list[int] = []
                    obs_y: list[int] = []
                    for q_i in range(k):
                        if st == "passive":
                            qx = (MODULUS - 1) - q_i  # Low-information high-index tail
                        elif st == "random":
                            avail = [x for x in range(MODULUS) if x not in obs_x]
                            qx = rng.choice(avail)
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

                    # Independent post-teacher evaluation strictly on UNQUERIED inputs!
                    bx = torch.tensor([obs_x], dtype=torch.long, device=device)
                    by = torch.tensor([obs_y], dtype=torch.long, device=device)
                    with torch.no_grad():
                        _, _, pred_mats = learner.posterior(bx, by)
                    preds = pred_mats[0].argmax(dim=-1).tolist()
                    obs_set = set(obs_x)
                    for tx in range(MODULUS):
                        if tx in obs_set:
                            continue
                        if preds[tx] == tbl[tx]:
                            correct += 1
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
# F3: DIA-Growth (Function-preserving 50K -> 250K -> 1M expansion!)
# ---------------------------------------------------------------------------
def _eval_expandable(model: ExpandableDIACore, skill_ids: list[int], seed: int, device: torch.device) -> float:
    model.eval()
    b = make_single_skill_batch(skill_ids, seed, 9999, 260, split="eval")
    sids = torch.tensor(b["skill_id"], dtype=torch.long, device=device)
    xs = torch.tensor(b["x"], dtype=torch.long, device=device)
    ys = torch.tensor(b["y"], dtype=torch.long, device=device)
    with torch.no_grad():
        lp = model.forward_single(sids, xs)
    return float((lp.argmax(dim=-1) == ys).float().mean().item())


def run_f3_growth(device: torch.device) -> dict[str, Any]:
    print("\n=== F3: DIA-Growth (3 seeds, fixed_small vs fixed_large vs expanded) ===", flush=True)
    # 3 progressive stages using ExpandableDIACore
    all_s12 = STAGE1_IDS + STAGE2_IDS
    all_s123 = STAGE1_IDS + STAGE2_IDS + STAGE3_IDS
    all_s1234 = STAGE1_IDS + STAGE2_IDS + STAGE3_IDS + STAGE4_IDS

    # Widths chosen for exact ~50K -> ~250K -> ~1M params (d_model=64, 3 layers)
    ff_small, ff_mid, ff_large = 80, 424, 1720
    stage_steps = 220

    res: dict[str, dict[str, list[float]]] = {
        "fixed_small": {"final_acc": [], "lifetime_gflops": [], "params": []},
        "fixed_large": {"final_acc": [], "lifetime_gflops": [], "params": []},
        "expanded": {"final_acc": [], "lifetime_gflops": [], "params": [], "max_preservation_diff": []},
    }

    for seed in SEEDS:
        # Fixed small & fixed large trained identically across S1 -> S1+S2 -> S1+S2+S3+S4
        for arm_name, ff in (("fixed_small", ff_small), ("fixed_large", ff_large)):
            torch.manual_seed(seed)
            m = ExpandableDIACore(MODULUS, max_skills=32, d_model=64, init_ff=ff, n_layers=3).to(device)
            opt = torch.optim.Adam(m.parameters(), lr=3e-3)
            for st_i, sids_pool in enumerate((STAGE1_IDS, all_s12, all_s123, all_s1234)):
                for step in range(stage_steps):
                    m.train()
                    b = make_single_skill_batch(sids_pool, seed + st_i * 100, step, 32)
                    opt.zero_grad(set_to_none=True)
                    lp = m.forward_single(
                        torch.tensor(b["skill_id"], device=device),
                        torch.tensor(b["x"], device=device),
                        track_flops=True,
                    )
                    loss = F.nll_loss(lp, torch.tensor(b["y"], device=device))
                    loss.backward()
                    opt.step()
            acc = _eval_expandable(m, all_s1234, seed + 555, device)
            res[arm_name]["final_acc"].append(acc)
            res[arm_name]["lifetime_gflops"].append(m.lifetime_flops / 1e9)
            res[arm_name]["params"].append(float(m.param_count()))

        # Function-preserving expanded: 50K (S1, S12) -> 250K (S123) -> 1M (S1234)
        torch.manual_seed(seed)
        me = ExpandableDIACore(MODULUS, max_skills=32, d_model=64, init_ff=ff_small, n_layers=3).to(device)
        opt = torch.optim.Adam(me.parameters(), lr=3e-3)
        max_pres_diff = 0.0
        probe_s = torch.arange(0, 6, device=device).repeat(4)
        probe_x = torch.arange(0, 12, device=device).repeat(2)

        for st_i, sids_pool in enumerate((STAGE1_IDS, all_s12, all_s123, all_s1234)):
            if st_i == 2:
                me.eval()
                with torch.no_grad():
                    before = me.forward_single(probe_s, probe_x)
                me.expand_ff(ff_mid, seed=seed + 10)
                with torch.no_grad():
                    after = me.forward_single(probe_s, probe_x)
                max_pres_diff = max(max_pres_diff, float((before - after).abs().max().item()))
                opt = torch.optim.Adam(me.parameters(), lr=3e-3)
            elif st_i == 3:
                me.eval()
                with torch.no_grad():
                    before = me.forward_single(probe_s, probe_x)
                me.expand_ff(ff_large, seed=seed + 20)
                with torch.no_grad():
                    after = me.forward_single(probe_s, probe_x)
                max_pres_diff = max(max_pres_diff, float((before - after).abs().max().item()))
                opt = torch.optim.Adam(me.parameters(), lr=3e-3)

            for step in range(stage_steps):
                me.train()
                b = make_single_skill_batch(sids_pool, seed + st_i * 100, step, 32)
                opt.zero_grad(set_to_none=True)
                lp = me.forward_single(
                    torch.tensor(b["skill_id"], device=device),
                    torch.tensor(b["x"], device=device),
                    track_flops=True,
                )
                loss = F.nll_loss(lp, torch.tensor(b["y"], device=device))
                loss.backward()
                opt.step()

        acc_e = _eval_expandable(me, all_s1234, seed + 555, device)
        res["expanded"]["final_acc"].append(acc_e)
        res["expanded"]["lifetime_gflops"].append(me.lifetime_flops / 1e9)
        res["expanded"]["params"].append(float(me.param_count()))
        res["expanded"]["max_preservation_diff"].append(max_pres_diff)

    summary = {
        k: {
            "final_mean_acc": round(sum(v["final_acc"]) / len(v["final_acc"]), 4),
            "lifetime_gflops": round(sum(v["lifetime_gflops"]) / len(v["lifetime_gflops"]), 4),
            "final_params": int(v["params"][0]),
        } | ({"max_preservation_diff": v["max_preservation_diff"]} if "max_preservation_diff" in v else {})
        for k, v in res.items()
    }
    print(
        f"  small={summary['fixed_small']['final_mean_acc']:.3f} ({summary['fixed_small']['lifetime_gflops']:.3f} GF) "
        f"| expanded={summary['expanded']['final_mean_acc']:.3f} ({summary['expanded']['lifetime_gflops']:.3f} GF, diff={max(summary['expanded']['max_preservation_diff']):.2e}) "
        f"| large={summary['fixed_large']['final_mean_acc']:.3f} ({summary['fixed_large']['lifetime_gflops']:.3f} GF)",
        flush=True,
    )
    return {"summary": summary, "raw": res}


# ---------------------------------------------------------------------------
# F4: DIA-Metacog (Utility-regret counterfactuals + targeted belief revision)
# ---------------------------------------------------------------------------
def run_f4_metacog(device: torch.device) -> dict[str, Any]:
    print("\n=== F4: DIA-Metacog (3 seeds, 96 counterfactual pairs + belief revision) ===", flush=True)
    mc_pairs_ok, act_pairs_ok, mc_regrets, act_regrets = [], [], [], []
    rev_accs, rev_cols = [], []

    for seed in SEEDS:
        train_pairs = make_metacog_counterfactual_pairs(seed + 1000, n_per_type=96, split="train")
        test_pairs = make_metacog_counterfactual_pairs(seed, n_per_type=32, split="test")
        tr_cases = [c for p in train_pairs for c in p]
        fx_tr = torch.tensor([c["features"] for c in tr_cases], dtype=torch.float32, device=device)
        ut_tr = torch.tensor([c["utilities"] for c in tr_cases], dtype=torch.float32, device=device)

        torch.manual_seed(seed)
        ctrl = MetacogControllerDIA(in_dim=8, hidden=48).to(device)
        opt = torch.optim.Adam(ctrl.parameters(), lr=5e-3)
        for _ in range(400):
            ctrl.train()
            opt.zero_grad(set_to_none=True)
            probs = F.softmax(ctrl(fx_tr), dim=-1)
            # Direct expected utility-regret loss (NO format-validity proxy!)
            exp_util = (probs * ut_tr).sum(dim=-1)
            max_util = ut_tr.max(dim=-1).values
            loss = (max_util - exp_util).mean()
            loss.backward()
            opt.step()

        ctrl.eval()
        both_ok = 0
        act_both_ok = 0
        reg_sum = 0.0
        act_reg_sum = 0.0
        with torch.no_grad():
            for ca, cb in test_pairs:
                fa = torch.tensor([ca["features"]], dtype=torch.float32, device=device)
                fb = torch.tensor([cb["features"]], dtype=torch.float32, device=device)
                pa = int(ctrl(fa).argmax(dim=-1).item())
                pb = int(ctrl(fb).argmax(dim=-1).item())
                if pa == ca["best_action"] and pb == cb["best_action"]:
                    both_ok += 1
                if 0 == ca["best_action"] and 0 == cb["best_action"]:
                    act_both_ok += 1
                reg_sum += (max(ca["utilities"]) - ca["utilities"][pa]) + (max(cb["utilities"]) - cb["utilities"][pb])
                act_reg_sum += (max(ca["utilities"]) - ca["utilities"][0]) + (max(cb["utilities"]) - cb["utilities"][0])

        n_p = len(test_pairs)
        mc_pairs_ok.append(both_ok / float(n_p))
        act_pairs_ok.append(act_both_ok / float(n_p))
        mc_regrets.append(reg_sum / float(2 * n_p))
        act_regrets.append(act_reg_sum / float(2 * n_p))

        # Targeted belief revision: corrupt skill 8, consolidate S1+S2, then revise ONLY skill 8!
        corrupt = make_corrupted_skill_override(skill_id=8)
        torch.manual_seed(seed)
        core = CompositionalSkillCore(MODULUS, max_skills=32, compositional=True, consolidate=True).to(device)
        co = torch.optim.Adam(core.parameters(), lr=0.12)
        _train_skill_stage(core, co, STAGE1_IDS, seed + 1, 140, device)
        core.consolidate_skills(STAGE1_IDS)
        _train_skill_stage(core, co, STAGE2_IDS, seed + 2, 140, device, override_tables=corrupt)
        core.consolidate_skills(STAGE2_IDS)

        others = STAGE1_IDS + [sid for sid in STAGE2_IDS if sid != 8]
        before_others = _eval_skill_core(core, others, seed + 77, device)

        core.unlock_skill_for_revision(8)
        rev_opt = torch.optim.Adam(core.parameters(), lr=0.18)
        _train_skill_stage(core, rev_opt, [8], seed + 303, 60, device, batch_size=32)
        core.consolidate_skills([8])

        after_8 = _eval_skill_core(core, [8], seed + 99, device)
        after_others = _eval_skill_core(core, others, seed + 77, device)
        rev_accs.append(after_8)
        rev_cols.append(max(0.0, before_others - after_others))

    summary = {
        "metacog": {
            "paired_both_correct_mean": round(sum(mc_pairs_ok) / len(mc_pairs_ok), 4),
            "paired_both_correct_min": round(min(mc_pairs_ok), 4),
            "utility_regret_mean": round(sum(mc_regrets) / len(mc_regrets), 4),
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
        f"  metacog paired={summary['metacog']['paired_both_correct_mean']:.3f} (regret={summary['metacog']['utility_regret_mean']:.4f}) "
        f"vs always_act={summary['always_act']['paired_both_correct_mean']:.3f} (regret={summary['always_act']['utility_regret_mean']:.4f}) "
        f"| rev_acc={summary['belief_revision']['revised_skill_acc_mean']:.3f} coll={summary['belief_revision']['collateral_forgetting_mean']:.4f}",
        flush=True,
    )
    return {"summary": summary}


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA RTX 4050 required!")
    torch.cuda.set_per_process_memory_fraction(0.55)
    dev = torch.device("cuda:0")
    t0 = time.monotonic()
    print(f"[DIA-01/BALAH] Device={torch.cuda.get_device_name(0)} VRAM_cap=55% torch={torch.__version__}", flush=True)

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

    peak_mb = max(peaks.values())
    elapsed_s = round(time.monotonic() - t0, 2)
    raw = {"F1_transfer": f1, "F2_active_teacher": f2, "F3_growth": f3, "F4_metacog": f4}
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
    out_path = REPO_ROOT / "Experiment Result" / "BALAH" / "DIA01_STAGE0_PROOF.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"\n[DIA-01/BALAH] Done in {elapsed_s}s | peak_vram={peak_mb}MB | Saved -> {out_path}", flush=True)
    print("[DIA-01/BALAH] Gate Verdicts:", {k: v["verdict"] for k, v in scorecard["gates"].items()}, flush=True)


if __name__ == "__main__":
    main()
