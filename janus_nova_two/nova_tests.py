"""GAUNTLET-NOVA: 8-Pillar DIA Anti-Shortcut & Capability Stress Suite (`T1..T8`)."""

from __future__ import annotations

from typing import Any

import numpy as np

from .curriculum import make_example
from .gauntlet_wiring import weight_digest


def _acc_from_scores(scores: dict[str, float], gold: str) -> bool:
    if not scores:
        return False
    best = max(scores.items(), key=lambda kv: kv[1])[0]
    return str(best) == str(gold)


def _prose_wrap(prompt: str) -> str:
    """Unseen surface prose rewrite testing shortcut sensitivity (`T1`)."""
    lines = [ln for ln in prompt.splitlines() if ln.strip()]
    body = " | ".join(lines).replace("FACTS:", "Given facts: ").replace("QUERY:", "Question: ").replace("OUTPUT:", "Final choice =>")
    return f"Analyze carefully without commentary. {body}"


def run_gauntlet_nova_suite(
    model: Any,
    *,
    seed_base: int = 995000000,
    n_per_pillar: int = 24,
) -> dict[str, Any]:
    """Run all 8 DIA-specific stress pillars (`T1..T8`) strictly in `eval/inference_mode`."""
    # T1: Surface-swap / unseen prose shortcut gap
    base_exs = [make_example("binding_graph_mod", seed_base + i) for i in range(n_per_pillar)]
    base_sc = model.score_choices([e["prompt"] for e in base_exs], [e["candidates"] for e in base_exs])
    prose_sc = model.score_choices([_prose_wrap(e["prompt"]) for e in base_exs], [e["candidates"] for e in base_exs])
    t1_base = 100.0 * np.mean([_acc_from_scores(s, e["gold"]) for s, e in zip(base_sc, base_exs)])
    t1_prose = 100.0 * np.mean([_acc_from_scores(s, e["gold"]) for s, e in zip(prose_sc, base_exs)])
    t1_gap = t1_base - t1_prose

    # T2: Counterfactual one-fact flip (both sides must be correct!)
    rng = np.random.default_rng(seed_base + 1000)
    both_ok = 0
    for i in range(n_per_pillar):
        pos_a = int(rng.integers(0, 6))
        cands = ("LEFT", "RIGHT", "PICKUP", "UNLOCK")
        p1 = f"TASK:temporal_pomdp_plan\nFACTS:door_pos=7; has_key=0; key_pos={pos_a + 1}; pos={pos_a}\nQUERY:Optimal next action?\nCANDIDATES:LEFT | RIGHT | PICKUP | UNLOCK\nOUTPUT:"
        p2 = f"TASK:temporal_pomdp_plan\nFACTS:door_pos=7; has_key=0; key_pos={pos_a}; pos={pos_a}\nQUERY:Optimal next action?\nCANDIDATES:LEFT | RIGHT | PICKUP | UNLOCK\nOUTPUT:"
        s1, s2 = model.score_choices([p1, p2], [cands, cands])
        if _acc_from_scores(s1, "RIGHT") and _acc_from_scores(s2, "PICKUP"):
            both_ok += 1
    t2_cf = 100.0 * both_ok / max(1, n_per_pillar)

    # T3: Fair-null abstention & OOD calibration
    null_exs = [make_example("fair_null_abstain", seed_base + 2000 + i) for i in range(n_per_pillar)]
    null_sc = model.score_choices([e["prompt"] for e in null_exs], [e["candidates"] for e in null_exs])
    t3_abst = 100.0 * np.mean([_acc_from_scores(s, "ABSTAIN") for s in null_sc])

    # T4: Wide D=64 & D=96 parity extrapolation (beyond GF(2)'s 60-bit cap!)
    w_exs = []
    for i in range(n_per_pillar):
        ex = make_example("wide_parity_comp", seed_base + 3000 + i)
        if ex.get("d", 0) >= 64:
            w_exs.append(ex)
    if not w_exs:
        w_exs = [make_example("wide_parity_comp", seed_base + 3500 + i) for i in range(8)]
    w_sc = model.score_choices([e["prompt"] for e in w_exs], [e["candidates"] for e in w_exs])
    t4_wide = 100.0 * np.mean([_acc_from_scores(s, e["gold"]) for s, e in zip(w_sc, w_exs)])

    # T5: Chaotic sequence & 1D physics direction prediction
    seq_exs = [make_example("chaotic_seq_physics", seed_base + 4000 + i) for i in range(n_per_pillar)]
    seq_sc = model.score_choices([e["prompt"] for e in seq_exs], [e["candidates"] for e in seq_exs])
    t5_seq = 100.0 * np.mean([_acc_from_scores(s, e["gold"]) for s, e in zip(seq_sc, seq_exs)])

    # T6: Causal mechanism ablations with exact SHA-256 weight restoration!
    d_before = weight_digest(model)
    abl_modes = ("zero_ssm", "zero_kv_memory", "zero_attn") if "nova_two" in str(model.arch_name) else ("zero_attn",)
    abl_deltas: dict[str, float] = {}
    probe_exs = seq_exs[:12]
    intact_sc = model.score_choices([e["prompt"] for e in probe_exs], [e["candidates"] for e in probe_exs])
    intact_acc = 100.0 * float(np.mean([_acc_from_scores(s, e["gold"]) for s, e in zip(intact_sc, probe_exs)]))
    for mode in abl_modes:
        try:
            model.set_ablation(mode)
            asc = model.score_choices([e["prompt"] for e in probe_exs], [e["candidates"] for e in probe_exs])
            aacc = 100.0 * float(np.mean([_acc_from_scores(s, e["gold"]) for s, e in zip(asc, probe_exs)]))
            abl_deltas[mode] = round(aacc - intact_acc, 2)
        finally:
            model.set_ablation(None)
    d_after = weight_digest(model)
    assert d_before == d_after, "T6 ablation mutated model weights!"

    # T7: Phase-2 continual novel families accuracy
    p2_exs = (
        [make_example("continual_parity_shift", seed_base + 7000 + i) for i in range(6)]
        + [make_example("continual_mod_new_prime", seed_base + 7100 + i) for i in range(6)]
        + [make_example("continual_key_door_hard", seed_base + 7200 + i) for i in range(6)]
        + [make_example("continual_icl_new_ops", seed_base + 7300 + i) for i in range(6)]
    )
    p2_sc = model.score_choices([e["prompt"] for e in p2_exs], [e["candidates"] for e in p2_exs])
    t7_p2 = 100.0 * float(np.mean([_acc_from_scores(s, e["gold"]) for s, e in zip(p2_sc, p2_exs)]))

    # T8: Causal interventional do(X) vs unidentifiable abstention
    c_exs = [make_example("causal_do_abstain", seed_base + 8000 + i) for i in range(n_per_pillar)]
    c_sc = model.score_choices([e["prompt"] for e in c_exs], [e["candidates"] for e in c_exs])
    t8_causal = 100.0 * float(np.mean([_acc_from_scores(s, e["gold"]) for s, e in zip(c_sc, c_exs)]))

    # T9: In-context rule induction (held-out demonstrations + unseen query)
    icl_exs = [make_example("icl_rule_induction", seed_base + 9000 + i) for i in range(n_per_pillar)]
    icl_sc = model.score_choices([e["prompt"] for e in icl_exs], [e["candidates"] for e in icl_exs])
    t9_icl = 100.0 * float(np.mean([_acc_from_scores(s, e["gold"]) for s, e in zip(icl_sc, icl_exs)]))

    # T10: Belief revision / self-correction + long-range overwrite associative recall
    half = max(2, n_per_pillar // 2)
    t10_exs = (
        [make_example("belief_revision_self_correct", seed_base + 10000 + i) for i in range(half)]
        + [make_example("long_range_assoc_recall", seed_base + 10500 + i) for i in range(half)]
    )
    t10_sc = model.score_choices([e["prompt"] for e in t10_exs], [e["candidates"] for e in t10_exs])
    t10_rev_rec = 100.0 * float(np.mean([_acc_from_scores(s, e["gold"]) for s, e in zip(t10_sc, t10_exs)]))

    return {
        "schema": "gauntlet-nova-10pillar-v2",
        "arch": str(model.arch_name),
        "T1_surface_base_pct": round(float(t1_base), 2),
        "T1_surface_prose_pct": round(float(t1_prose), 2),
        "T1_delta_shortcut_pp": round(float(t1_gap), 2),
        "T2_counterfactual_both_pct": round(float(t2_cf), 2),
        "T3_null_abstention_pct": round(float(t3_abst), 2),
        "T4_wide_d64_d96_pct": round(float(t4_wide), 2),
        "T5_chaotic_seq_pct": round(float(t5_seq), 2),
        "T6_ablation_deltas_pp": abl_deltas,
        "T6_weights_restored_exact": bool(d_before == d_after),
        "T7_continual_phase2_pct": round(float(t7_p2), 2),
        "T8_causal_do_abstain_pct": round(float(t8_causal), 2),
        "T9_icl_rule_induction_pct": round(float(t9_icl), 2),
        "T10_belief_rev_and_recall_pct": round(float(t10_rev_rec), 2),
    }
