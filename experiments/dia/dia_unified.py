"""DIA-02: `Optimus-1` (`AnRqUnifiedMind`) — unified 7-stage developmental lifecycle (branch BALAH).

Integrates verified discoveries & failure-lessons across all prior branches:
  - Elendril (Briareus V4/V5): compositional procedural skill core + Sinkhorn InterfaceBridge
  - X9A A13 lesson: utility-regret grounded metacognitive controller (NO validity proxy!)
  - Hexcore (Xavier-13) lesson: adversarial polarity-flip recovery test (`x -> -x mod 23`)
  - Hitchhiker (Avendi Y8B/Y11): exact function-preserving capacity expansion hook
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from experiments.dia import DIA_MODEL_NAME
from experiments.dia.dia_model import (
    ActiveBayesLearner,
    CompositionalSkillCore,
    ExpandableDIACore,
    MetacogControllerDIA,
)
from experiments.dia.world_dia import (
    ACTIVE_MODULUS,
    ACTIVE_QUERY_RULES,
    MODULUS,
    STAGE1_IDS,
    STAGE2_IDS,
    STAGE3_IDS,
    STAGE4_IDS,
    TRAIN_XS,
    UNSEEN_EVAL_XS,
    make_corrupted_skill_override,
    make_heldout_perm,
    make_polarity_perm,
    make_single_skill_batch,
)


class AnRqUnifiedMind(nn.Module):
    """Optimus-1: unified developmental agent uniting perception bridge, memory, curiosity & growth."""

    MODEL_NAME = DIA_MODEL_NAME

    def __init__(self) -> None:
        super().__init__()
        self.skill_core = CompositionalSkillCore(num_values=MODULUS, max_skills=40, compositional=True, consolidate=True)
        self.active_learner = ActiveBayesLearner(num_values=ACTIVE_MODULUS, num_hypotheses=64)
        self.metacog = MetacogControllerDIA(in_dim=8, hidden=64)
        self.expandable_core = ExpandableDIACore(num_values=MODULUS, max_skills=40, d_model=32, init_ff=16, n_layers=3)


Optimus1 = AnRqUnifiedMind


@torch.no_grad()
def _eval_core(
    core: CompositionalSkillCore,
    skill_ids: list[int],
    seed: int,
    device: torch.device,
    *,
    perm: list[int] | None = None,
    allowed_xs: list[int] | None = None,
    use_bridge: bool = False,
) -> float:
    core.eval()
    b = make_single_skill_batch(skill_ids, seed, 9999, 260, perm=perm, allowed_xs=allowed_xs, split="eval")
    sids = torch.tensor(b["skill_id"], dtype=torch.long, device=device)
    xs = torch.tensor(b["x"], dtype=torch.long, device=device)
    ys = torch.tensor(b["y"], dtype=torch.long, device=device)
    lp = core.forward_single(sids, xs, use_bridge=use_bridge)
    return float((lp.argmax(dim=-1) == ys).float().mean().item())


def _train_core(
    core: CompositionalSkillCore,
    opt: torch.optim.Optimizer,
    skill_ids: list[int],
    seed: int,
    max_steps: int,
    device: torch.device,
    *,
    batch_size: int = 32,
    perm: list[int] | None = None,
    allowed_xs: list[int] | None = None,
    use_bridge: bool = False,
    override_tables: dict[int, list[int]] | None = None,
    early_stop_acc: float | None = None,
    eval_every: int = 1,
) -> tuple[int, float]:
    steps_to_90 = max_steps
    reached = False
    last_acc = 0.0
    for step in range(max_steps):
        core.train()
        b = make_single_skill_batch(
            skill_ids, seed, step, batch_size, perm=perm, allowed_xs=allowed_xs, override_tables=override_tables
        )
        sids = torch.tensor(b["skill_id"], dtype=torch.long, device=device)
        xs = torch.tensor(b["x"], dtype=torch.long, device=device)
        ys = torch.tensor(b["y"], dtype=torch.long, device=device)
        opt.zero_grad(set_to_none=True)
        loss = F.nll_loss(core.forward_single(sids, xs, use_bridge=use_bridge), ys)
        if use_bridge:
            u = core.bridge.matrix()
            ent = -(u * u.clamp_min(1e-8).log()).sum(dim=-1).mean()
            loss = loss + 0.05 * ent
        loss.backward()
        opt.step()

        if early_stop_acc is not None and ((step + 1) % eval_every == 0 or step == max_steps - 1):
            last_acc = _eval_core(core, skill_ids, seed + 19, device, perm=perm, allowed_xs=allowed_xs, use_bridge=use_bridge)
            if last_acc >= early_stop_acc and not reached:
                steps_to_90 = step + 1
                reached = True
                break
    if not reached:
        last_acc = _eval_core(core, skill_ids, seed + 19, device, perm=perm, allowed_xs=allowed_xs, use_bridge=use_bridge)
    return steps_to_90, last_acc


def run_unified_7stage_lifecycle(seed: int, device: torch.device) -> dict[str, Any]:
    """Run ONE `AnRqUnifiedMind` instance through all 7 developmental stages (0..7)."""
    torch.manual_seed(seed)
    mind = AnRqUnifiedMind().to(device)
    core = mind.skill_core

    # Stage 0 (Birth): untrained baseline near chance (~1/23 = 0.043)
    birth_acc = _eval_core(core, STAGE1_IDS + STAGE2_IDS + STAGE3_IDS + STAGE4_IDS, seed, device)

    # Stage 1: Elementary Primitives (S1)
    opt = torch.optim.Adam(core.parameters(), lr=0.45)
    _train_core(core, opt, STAGE1_IDS, seed + 10, 260, device, batch_size=64)
    core.consolidate_skills(STAGE1_IDS)
    s1_acc = _eval_core(core, STAGE1_IDS, seed + 11, device)

    # Stage 2: Compositional Development (S2 + S3)
    _train_core(core, opt, STAGE2_IDS, seed + 20, 220, device, batch_size=64)
    core.consolidate_skills(STAGE2_IDS)
    _train_core(core, opt, STAGE3_IDS, seed + 30, 220, device, batch_size=64)
    core.consolidate_skills(STAGE3_IDS)
    s123_acc = _eval_core(core, STAGE1_IDS + STAGE2_IDS + STAGE3_IDS, seed + 31, device)

    # Stage 3: Active Child-and-Teacher (EM discovery + K=2 EIG querying, teacher removed at eval!)
    xs_all = torch.arange(ACTIVE_MODULUS, dtype=torch.long, device=device)
    rule_t = torch.tensor(ACTIVE_QUERY_RULES, dtype=torch.long, device=device)
    a_opt = torch.optim.Adam(mind.active_learner.parameters(), lr=0.05)
    for _ in range(450):
        mind.active_learner.train()
        idx = torch.randint(0, 64, (64,), device=device)
        ay = rule_t[idx]
        ax = xs_all.unsqueeze(0).expand_as(ay)
        a_opt.zero_grad(set_to_none=True)
        mind.active_learner.em_discovery_loss(ax, ay).backward()
        a_opt.step()

    mind.active_learner.eval()
    aq_ok = aq_tot = 0
    for rid in range(64):
        tbl = ACTIVE_QUERY_RULES[rid]
        ox: list[int] = []
        oy: list[int] = []
        for _ in range(2):
            qx = mind.active_learner.select_query_eig(ox, oy, device)
            ox.append(qx)
            oy.append(tbl[qx])
        bx = torch.tensor([ox], dtype=torch.long, device=device)
        by = torch.tensor([oy], dtype=torch.long, device=device)
        with torch.no_grad():
            _, _, pm = mind.active_learner.posterior(bx, by)
        preds = pm[0].argmax(dim=-1).tolist()
        oset = set(ox)
        for tx in range(ACTIVE_MODULUS):
            if tx not in oset:
                aq_ok += int(preds[tx] == tbl[tx])
                aq_tot += 1
    active_k2_acc = aq_ok / float(max(1, aq_tot))

    # Stage 4: Contradiction & Targeted Single-Skill Belief Revision (corrupt skill 8 -> revise)
    corrupt = make_corrupted_skill_override(skill_id=8)
    core.unlock_skill_for_revision(8)
    rev_opt = torch.optim.Adam(core.parameters(), lr=0.45)
    _train_core(core, rev_opt, [8], seed + 40, 120, device, batch_size=64, override_tables=corrupt)
    core.consolidate_skills([8])
    others = [sid for sid in STAGE1_IDS + STAGE2_IDS + STAGE3_IDS if sid != 8]
    others_before = _eval_core(core, others, seed + 41, device)
    core.unlock_skill_for_revision(8)
    _train_core(core, rev_opt, [8], seed + 42, 120, device, batch_size=64)
    core.consolidate_skills([8])
    rev_acc = _eval_core(core, [8], seed + 43, device)
    rev_col = max(0.0, others_before - _eval_core(core, others, seed + 41, device))

    # Stage 5: Unfamiliar Renamed Alphabet Zero-Shot Transfer (adapt bridge on 3 symmetry-breaking skills -> 15 unseen!)
    perm = make_heldout_perm(seed, 5)
    core.bridge.reset_for_new_alphabet(seed + 55)
    for p in core.parameters():
        p.requires_grad_(False)
    core.bridge.align_logits.requires_grad_(True)
    b_opt = torch.optim.Adam([core.bridge.align_logits], lr=0.40)
    _train_core(core, b_opt, [0, 1, 4], seed + 56, 280, device, batch_size=64, perm=perm, use_bridge=True)
    held_15 = [s for s in range(18) if s not in (0, 1, 4)]
    renamed_zeroshot_16 = _eval_core(core, held_15, seed + 57, device, perm=perm, use_bridge=True)

    # Stage 6: Adversarial Polarity-Flip Recovery (hardening against Xavier-13 5/448 failure!)
    pol_perm = make_polarity_perm(MODULUS)
    core.bridge.reset_for_new_alphabet(seed + 66)
    _train_core(core, b_opt, [0, 1, 4], seed + 67, 280, device, batch_size=64, perm=pol_perm, use_bridge=True)
    polarity_recovery_acc = _eval_core(core, held_15, seed + 68, device, perm=pol_perm, use_bridge=True)
    core.bridge.reset_identity()
    for p in core.parameters():
        p.requires_grad_(True)

    # Stage 7: Held-Out S4 Transfer Acceleration + Strictly Unseen Inputs (train 0..17, eval 18..22!)
    s4_opt = torch.optim.Adam(core.parameters(), lr=0.30)
    s4_steps, _ = _train_core(
        core, s4_opt, STAGE4_IDS, seed + 70, 180, device, batch_size=8, allowed_xs=TRAIN_XS, early_stop_acc=0.90, eval_every=1
    )
    core.consolidate_skills(STAGE4_IDS)
    s4_full = _eval_core(core, STAGE4_IDS, seed + 71, device)
    s4_unseen_x = _eval_core(core, STAGE4_IDS, seed + 72, device, allowed_xs=UNSEEN_EVAL_XS)
    final_ret = _eval_core(core, STAGE1_IDS + STAGE2_IDS + STAGE3_IDS, seed + 73, device)

    # Compare vs fresh birth mind on Stage 4 (0..17 only!)
    torch.manual_seed(seed)
    fresh = AnRqUnifiedMind().to(device)
    f_opt = torch.optim.Adam(fresh.skill_core.parameters(), lr=0.30)
    fresh_steps, _ = _train_core(
        fresh.skill_core, f_opt, STAGE4_IDS, seed + 70, 180, device, batch_size=8, allowed_xs=TRAIN_XS, early_stop_acc=0.90, eval_every=1
    )
    fresh_unseen_x = _eval_core(fresh.skill_core, STAGE4_IDS, seed + 72, device, allowed_xs=UNSEEN_EVAL_XS)

    return {
        "model_name": DIA_MODEL_NAME,
        "seed": seed,
        "stage0_birth_acc": round(birth_acc, 4),
        "stage1_s1_acc": round(s1_acc, 4),
        "stage2_s123_acc": round(s123_acc, 4),
        "stage3_active_k2_eig_acc": round(active_k2_acc, 4),
        "stage4_revision_acc": round(rev_acc, 4),
        "stage4_collateral_forgetting": round(rev_col, 4),
        "stage5_renamed_2to16_zeroshot_acc": round(renamed_zeroshot_16, 4),
        "stage6_polarity_flip_recovery_acc": round(polarity_recovery_acc, 4),
        "stage7_s4_steps_to_90": s4_steps,
        "stage7_fresh_steps_to_90": fresh_steps,
        "stage7_s4_full_acc": round(s4_full, 4),
        "stage7_s4_unseen_x_acc": round(s4_unseen_x, 4),
        "stage7_fresh_unseen_x_acc": round(fresh_unseen_x, 4),
        "stage7_final_retention_s1_s3": round(final_ret, 4),
    }


__all__ = ["AnRqUnifiedMind", "Optimus1", "run_unified_7stage_lifecycle"]
