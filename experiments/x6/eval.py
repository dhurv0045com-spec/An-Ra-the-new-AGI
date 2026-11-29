"""AN-RA V8-X6 Evaluation: 4-View Counterbalanced Panel, Trajectory Regret, Stage Diagnostics & Factorial Stats (Fixes D3, D5)."""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn

from anra_v5.elendril.representation import SpecialToken, UTF8
from anra_v5.palantiri import (
    UniversalAction,
    UniversalObservation,
    bootstrap_paired_families,
    exact_mcnemar_test,
    holm_bonferroni_adjust,
)
from v5_model.core import packed_layout

from .oracle import (
    PublicOracleX6Decoder,
    X6EnvironmentKernel,
    X6_DEFAULT_KERNEL,
    evaluate_x6_trajectory_case,
)
from .tasks import (
    X6_22_FAMILIES,
    X6_FAMILY_GROUPS,
    X6_MOTIFS_PER_FAMILY,
    build_semantic_group,
    build_x6_split,
    infer_x6_public_bound,
    make_case,
    render_latent_to_case,
)


def parse_x6_strict_output(text: str) -> tuple[str, str | None, bool]:
    """Parse candidate output with strict grammar enforcement (Fix D5: bare payloads do NOT pass strict grammar)."""
    t = str(text or "").strip()
    if t in ("QUERY", "RETRIEVE", "ABSTAIN"):
        return t, None, True
    if t.startswith("ANSWER:") and len(t.split(":", 1)[1].strip()) > 0:
        return "ANSWER", t.split(":", 1)[1].strip(), True
    if t == "AMBIGUOUS":
        return "ABSTAIN", None, False
    return "ANSWER", t, False


def is_x6_case_exact(pred_op: str, pred_arg: str | None, case: Mapping[str, Any], *, require_strict: bool = True, strict_valid: bool = True) -> bool:
    if require_strict and not strict_valid:
        return False
    pg = case["private_gold"]
    if pred_op != str(pg["gold_op"]):
        return False
    if pred_op != "ANSWER":
        return True
    return str(pred_arg) == str(pg["gold_arg"])


@torch.no_grad()
def evaluate_x6_policy_cases(
    model: nn.Module,
    cases: Sequence[Mapping[str, Any]],
    *,
    batch_size: int = 32,
    device: str = "cpu",
    renderer_override: int | None = None,
    use_persistent_state: bool = False,
    eval_steps_override: int | None = None,
) -> list[dict[str, Any]]:
    model.eval()
    model.to(device)
    rows: list[dict[str, Any]] = []
    bsz = max(1, int(batch_size))
    for i in range(0, len(cases), bsz):
        chunk = list(cases[i : i + bsz])
        prompts = []
        bounds = []
        for c in chunk:
            if renderer_override is not None:
                rc = render_latent_to_case(
                    c["latent_world"],
                    case_id=str(c["case_id"]),
                    split=str(c["split"]),
                    motif_id=int(c["motif_id"]),
                    instance_index=int(c["instance_index"]),
                    rng_namespace=str(c["rng_namespace"]),
                    renderer_id=int(renderer_override),
                    pair_group_id=str(c["pair_group_id"]),
                    pair_relation=str(c["pair_relation"]),
                    entity_bijection=c["entity_map"]["forward"],
                    inverse_bijection=c["entity_map"]["inverse"],
                )
                p_txt = str(rc["prompt"])
            else:
                p_txt = str(c["prompt"])
            prompts.append(p_txt)
            bounds.append(infer_x6_public_bound(p_txt))

        gens = model.generate_bytes_batch(
            prompts,
            max_new_bytes_list=bounds,
            use_persistent_state=use_persistent_state,
            eval_steps_override=eval_steps_override,
        )
        for c, g in zip(chunk, gens):
            p_op, p_arg, strict_ok = parse_x6_strict_output(g["text"])
            exact = is_x6_case_exact(p_op, p_arg, c, require_strict=True, strict_valid=strict_ok)
            rows.append({
                "case_id": str(c["case_id"]),
                "family": str(c["family"]),
                "pair_group_id": str(c["pair_group_id"]),
                "renderer_id": int(renderer_override if renderer_override is not None else c["renderer_id"]),
                "pred_op": p_op,
                "pred_arg": p_arg,
                "raw_text": g["text"],
                "strict_grammar_valid": bool(strict_ok),
                "valid_utf8": bool(g["valid_utf8"]),
                "correct": bool(exact),
                "seq_log_prob": float(g["seq_log_prob"]),
                "mean_token_prob": float(g["mean_token_prob"]),
            })
    return rows


class X6CognitivePolicy:
    """ObservablePolicy wrapper running X6 strict byte-generation per UniversalObservation."""

    def __init__(self, model: nn.Module, *, model_identity: str = "x6-cognitive", device: str = "cpu") -> None:
        self.model = model
        self.model_identity = str(model_identity)
        self.policy_id = f"x6-policy:{getattr(model, 'x6_architecture', getattr(model, 'architecture', 'x6'))}"
        self.device = device

    def reset_episode(self) -> None:
        if hasattr(self.model, "reset_episode"):
            self.model.reset_episode()

    @torch.no_grad()
    def propose_with_telemetry(self, obs: UniversalObservation) -> UniversalAction:
        self.model.eval()
        self.model.to(self.device)
        b = infer_x6_public_bound(obs.rendered_text)
        res = self.model.generate_bytes_batch([obs.rendered_text], max_new_bytes_list=[b])[0]
        op, arg, strict_ok = parse_x6_strict_output(res["text"])
        lbl = f"{op}:{arg}" if arg is not None else op
        p_val = max(1e-6, min(1.0, float(res["mean_token_prob"])))
        return UniversalAction(
            operation=op,
            argument=arg,
            log_probability=float(res["seq_log_prob"]),
            action_distribution={lbl: p_val},
            mode="raw",
            raw_operation=op,
            raw_argument=arg,
            telemetry={
                "strict_grammar_valid": bool(strict_ok),
                "valid_utf8": bool(res["valid_utf8"]),
                "mean_token_prob": float(res["mean_token_prob"]),
                "epistemic_uncertainty": float(res["epistemic_uncertainty"]),
            },
        )

    @torch.no_grad()
    def extract_representations(self, obs_batch: Sequence[UniversalObservation]) -> dict[str, torch.Tensor]:
        if not obs_batch:
            return {"decision_hidden": torch.zeros((0, int(self.model.d_model)))}
        self.model.eval()
        self.model.to(self.device)
        dev = next(self.model.parameters()).device
        seqs = []
        for obs in obs_batch:
            ids = [UTF8.bos_id, *UTF8.encode(obs.rendered_text), UTF8.special(SpecialToken.ANSWER)]
            if len(ids) > self.model.max_ctx:
                ids = ids[-self.model.max_ctx :]
            seqs.append(ids)
        max_l = max(len(s) for s in seqs)
        toks = torch.zeros((len(seqs), max_l), dtype=torch.long, device=dev)
        segs = torch.full((len(seqs), max_l), -1, dtype=torch.long, device=dev)
        end_p = torch.zeros((len(seqs),), dtype=torch.long, device=dev)
        for i, ids in enumerate(seqs):
            toks[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
            segs[i, : len(ids)] = 0
            end_p[i] = len(ids) - 1
        pos, mask = packed_layout(segs, torch_module=torch)
        out = self.model(toks, pos, mask, prompt_end_positions=end_p)
        return {"decision_hidden": out["decision_hidden"].detach().cpu()}


def evaluate_x6_counterbalanced_panel(
    model: nn.Module,
    *,
    per_family: int = 8,
    batch_size: int = 32,
    device: str = "cpu",
    split: str = "dev",
    renderers: tuple[int, int] = (0, 1),
    run_trajectories: bool = True,
    confirm_salt: str | None = None,
    families: Sequence[str] | None = None,
    rng_namespace: str = "x6_eval",
) -> dict[str, Any]:
    """Score 4-view counterbalanced panel with matched/crossed decomposition, strict grammar & closed-loop regret."""
    eval_fams = tuple(families) if families is not None else X6_22_FAMILIES
    groups: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for fam in eval_fams:
        etype = "E" if fam in ("X04", "X05", "X08", "X09", "X11") else "B"
        for k in range(int(per_family)):
            ca, cb = build_semantic_group(
                fam,
                motif_id=k % X6_MOTIFS_PER_FAMILY,
                instance_index=3000 + k,
                rng_namespace=rng_namespace,
                split=split,
                edit_type=etype,
                renderer_pair=(renderers[0], renderers[1]),
                confirm_salt=confirm_salt,
            )
            groups.append((ca, cb))

    flat_cases = [item for pair in groups for item in pair]
    preds_r0 = evaluate_x6_policy_cases(model, flat_cases, batch_size=batch_size, device=device, renderer_override=renderers[0])
    preds_r1 = evaluate_x6_policy_cases(model, flat_cases, batch_size=batch_size, device=device, renderer_override=renderers[1])

    joint_by_fam: dict[str, list[int]] = {f: [] for f in eval_fams}
    marg_by_fam: dict[str, list[int]] = {f: [] for f in eval_fams}
    strict_flags: list[int] = []
    matched_hits: list[int] = []
    crossed_hits: list[int] = []
    group_records: list[dict[str, Any]] = []

    for g_idx, (ca, _cb) in enumerate(groups):
        i0, i1 = 2 * g_idx, 2 * g_idx + 1
        a0, b0 = preds_r0[i0], preds_r0[i1]
        a1, b1 = preds_r1[i0], preds_r1[i1]
        y_j = int(a0["correct"] and b0["correct"] and a1["correct"] and b1["correct"])
        fam = str(ca["family"])
        joint_by_fam[fam].append(y_j)
        marg_by_fam[fam].extend([int(a0["correct"]), int(b0["correct"]), int(a1["correct"]), int(b1["correct"])])
        strict_flags.extend([int(a0["strict_grammar_valid"]), int(b0["strict_grammar_valid"]), int(a1["strict_grammar_valid"]), int(b1["strict_grammar_valid"])])
        # Matched = (base@r0, edit@r1); Crossed = (base@r1, edit@r0)
        matched_hits.extend([int(a0["correct"]), int(b1["correct"])])
        crossed_hits.extend([int(a1["correct"]), int(b0["correct"])])
        group_records.append({"group_id": str(ca["pair_group_id"]), "family": fam, "joint_success": y_j})

    per_family_joint = {f: sum(vs) / max(1, len(vs)) for f, vs in joint_by_fam.items()}
    per_family_marg = {f: sum(vs) / max(1, len(vs)) for f, vs in marg_by_fam.items()}
    per_group_acc: dict[str, float] = {}
    for grp_name, grp_fams in X6_FAMILY_GROUPS.items():
        vals = [per_family_marg[f] for f in grp_fams if f in per_family_marg]
        if vals:
            per_group_acc[grp_name] = float(sum(vals) / len(vals))

    # Closed-loop POMDP tool trajectory subset (exact terminal + Bellman regret)
    term_exact_list: list[int] = []
    regrets: list[float] = []
    if run_trajectories:
        pol = X6CognitivePolicy(model, device=device)
        tool_cases = [c for g in groups for c in g if c["private_gold"]["gold_op"] in ("QUERY", "RETRIEVE", "ABSTAIN")][:8]
        if not tool_cases:
            tool_cases = flat_cases[:4]
        for tc in tool_cases:
            tr = evaluate_x6_trajectory_case(pol, tc)
            term_exact_list.append(int(tr["terminal_supported_exact"]))
            regrets.append(float(tr["bellman_regret"]))

    matched_acc = sum(matched_hits) / max(1, len(matched_hits))
    crossed_acc = sum(crossed_hits) / max(1, len(crossed_hits))
    return {
        "schema": "elendril-x6-counterbalanced-eval-v1",
        "split": split,
        "total_parent_groups": len(groups),
        "macro_joint_y": float(sum(per_family_joint.values()) / max(1, len(per_family_joint))),
        "macro_marginal_acc": float(sum(per_family_marg.values()) / max(1, len(per_family_marg))),
        "matched_acc": float(matched_acc),
        "crossed_acc": float(crossed_acc),
        "renderer_gap": float(matched_acc - crossed_acc),
        "strict_grammar_rate": float(sum(strict_flags) / max(1, len(strict_flags))),
        "terminal_supported_acc": float(sum(term_exact_list) / max(1, len(term_exact_list))) if term_exact_list else None,
        "mean_bellman_regret": float(sum(regrets) / max(1, len(regrets))) if regrets else None,
        "per_family_joint": per_family_joint,
        "per_family_marginal": per_family_marg,
        "per_group_accuracy": per_group_acc,
        "group_records": group_records,
    }


def evaluate_c_depth_scaling(model: nn.Module, cases: Sequence[Mapping[str, Any]], *, steps: Sequence[int] = (0, 1, 2, 4, 8), device: str = "cpu") -> dict[str, Any]:
    """Measure refinement accuracy across step budgets and record executed stop steps."""
    traj: dict[str, float] = {}
    sub = list(cases[:8])
    for ks in steps:
        preds = evaluate_x6_policy_cases(model, sub, batch_size=8, device=device, eval_steps_override=int(ks))
        traj[str(ks)] = float(sum(int(p["correct"]) for p in preds) / max(1, len(preds)))
    return {
        "schema": "elendril-x6-c-depth-v1",
        "trajectory_by_steps": traj,
        "last_executed_stop_step": int(getattr(model, "_last_executed_steps", 0)),
    }


def evaluate_c_mem_role_reversal(model: nn.Module, *, device: str = "cpu") -> dict[str, Any]:
    """Train/correct entity K0 while querying sibling K1 to audit memory spillover and frozen-weight state hash."""
    c_upd = make_case("X04", motif_id=0, instance_index=40, split="dev")
    c_sib = make_case("X04", motif_id=1, instance_index=41, split="dev")
    if hasattr(model, "reset_episode"):
        model.reset_episode()
    h0 = model.compute_episodic_state_hash() if hasattr(model, "compute_episodic_state_hash") else "NONE"
    if hasattr(model, "update_persistent_state"):
        model.update_persistent_state(str(c_upd["prompt"]))
    h1 = model.compute_episodic_state_hash() if hasattr(model, "compute_episodic_state_hash") else "NONE"
    sib_res = evaluate_x6_policy_cases(model, [c_sib], batch_size=1, device=device, use_persistent_state=True)
    if hasattr(model, "reset_episode"):
        model.reset_episode()
    h2 = model.compute_episodic_state_hash() if hasattr(model, "compute_episodic_state_hash") else "NONE"
    return {
        "schema": "elendril-x6-c-mem-role-reversal-v1",
        "state_hash_before": h0,
        "state_hash_after_update": h1,
        "state_hash_after_reset": h2,
        "state_changed_on_update": h0 != h1,
        "state_reset_clean": h2 == h0,
        "sibling_preservation_acc": float(int(sib_res[0]["correct"])),
    }


def evaluate_c_transport_interchange(model: nn.Module, *, device: str = "cpu") -> dict[str, Any]:
    """Cross-domain graph <-> memory intermediate entity swap sensitivity test."""
    ca_g, cb_g = build_semantic_group("C05_RELATIONAL_GRAPH_CF", motif_id=0, instance_index=55, split="dev", edit_type="B")
    ca_m, cb_m = build_semantic_group("C08_ADAPTIVE_MEMORY_REVISION", motif_id=0, instance_index=55, split="dev", edit_type="B")
    pg = evaluate_x6_policy_cases(model, [ca_g, cb_g], batch_size=2, device=device)
    pm = evaluate_x6_policy_cases(model, [ca_m, cb_m], batch_size=2, device=device)
    return {
        "schema": "elendril-x6-c-transport-v1",
        "graph_pair_acc": float(0.5 * (int(pg[0]["correct"]) + int(pg[1]["correct"]))),
        "memory_pair_acc": float(0.5 * (int(pm[0]["correct"]) + int(pm[1]["correct"]))),
        "graph_prediction_changed": pg[0]["raw_text"] != pg[1]["raw_text"],
        "memory_prediction_changed": pm[0]["raw_text"] != pm[1]["raw_text"],
    }


def evaluate_d_graft_controls(
    active_model: nn.Module,
    sham_model: nn.Module | None,
    cases: Sequence[Mapping[str, Any]],
    *,
    device: str = "cpu",
) -> dict[str, Any]:
    """Verify D-GRAFT active vs donor_off ablation vs orthogonal D-GRAFT-Sham."""
    sub = list(cases[:16])
    p_active = evaluate_x6_policy_cases(active_model, sub, batch_size=8, device=device)
    acc_active = sum(int(x["correct"]) for x in p_active) / max(1, len(p_active))
    with active_model.ablate_mechanism("donor_off"):
        p_off = evaluate_x6_policy_cases(active_model, sub, batch_size=8, device=device)
    acc_off = sum(int(x["correct"]) for x in p_off) / max(1, len(p_off))
    acc_sham = None
    if sham_model is not None:
        p_sham = evaluate_x6_policy_cases(sham_model, sub, batch_size=8, device=device)
        acc_sham = sum(int(x["correct"]) for x in p_sham) / max(1, len(p_sham))
    return {
        "schema": "elendril-x6-d-graft-controls-v1",
        "active_acc": float(acc_active),
        "donor_off_acc": float(acc_off),
        "sham_acc": float(acc_sham) if acc_sham is not None else None,
        "donor_effect": float(acc_active - acc_off),
    }


def evaluate_x6_l0_l5_profile(
    model: nn.Module,
    *,
    train_sample_cases: Sequence[Mapping[str, Any]],
    dev_cases: Sequence[Mapping[str, Any]],
    device: str = "cpu",
    batch_size: int = 8,
) -> dict[str, Any]:
    l0 = evaluate_x6_policy_cases(model, train_sample_cases[:16], batch_size=batch_size, device=device)
    l1 = evaluate_x6_policy_cases(model, dev_cases[:16], batch_size=batch_size, device=device, renderer_override=0)
    l2 = evaluate_x6_policy_cases(model, dev_cases[:16], batch_size=batch_size, device=device, renderer_override=2)
    l3_cands = [make_case(fam, motif_id=0, instance_index=800 + i, rng_namespace="l3", split="dev", withhold_compound=True) for i, fam in enumerate(("X02", "C04_COMPOSITIONAL_SCAN", "C02_FST_RULE_COMPOSITION"))]
    l3 = evaluate_x6_policy_cases(model, l3_cands, batch_size=batch_size, device=device)
    l4 = evaluate_x6_policy_cases(model, build_x6_split(split="dev", per_family=1, families=("C01_NOVEL_OP_INDUCTION", "C03_GRID_TRANSFORM_ARC")), batch_size=batch_size, device=device)
    l5 = evaluate_x6_policy_cases(model, build_x6_split(split="ood_transfer", per_family=1, families=("X03", "C05_RELATIONAL_GRAPH_CF", "C10_LANGUAGE_MATH_TRANSFER")), batch_size=batch_size, device=device)
    _acc = lambda rows: float(sum(int(r["correct"]) for r in rows) / max(1, len(rows)))
    return {
        "L0_train_exact": _acc(l0),
        "L1_unseen_same_render": _acc(l1),
        "L2_unseen_rerender": _acc(l2),
        "L3_withheld_compound": _acc(l3),
        "L4_few_shot": _acc(l4),
        "L5_cross_domain_transfer": _acc(l5),
    }


def evaluate_x6_five_learning_modes(model: nn.Module, *, device: str = "cpu") -> dict[str, Any]:
    icl_res = evaluate_x6_policy_cases(model, build_x6_split(split="dev", per_family=1, families=("C01_NOVEL_OP_INDUCTION", "C03_GRID_TRANSFORM_ARC")), batch_size=4, device=device)
    st_seq = build_x6_split(split="dev", per_family=1, families=("X04", "C08_ADAPTIVE_MEMORY_REVISION"))
    if hasattr(model, "reset_episode"):
        model.reset_episode()
    if hasattr(model, "update_persistent_state"):
        model.update_persistent_state(str(st_seq[0]["prompt"]))
    st_res = evaluate_x6_policy_cases(model, st_seq, batch_size=4, device=device, use_persistent_state=True)
    if hasattr(model, "reset_episode"):
        model.reset_episode()
    pol = X6CognitivePolicy(model, device=device)
    tool_res = evaluate_x6_trajectory_case(pol, make_case("X05", motif_id=0, instance_index=12, split="dev"))
    cd_res = evaluate_x6_policy_cases(model, build_x6_split(split="ood_transfer", per_family=1, families=("C10_LANGUAGE_MATH_TRANSFER",)), batch_size=2, device=device)
    return {
        "mode1_icl_acc": float(sum(int(r["correct"]) for r in icl_res) / max(1, len(icl_res))),
        "mode2_state_adapt_acc": float(sum(int(r["correct"]) for r in st_res) / max(1, len(st_res))),
        "mode4_tool_acquire_exact": bool(tool_res["terminal_supported_exact"]),
        "mode5_cross_domain_acc": float(sum(int(r["correct"]) for r in cd_res) / max(1, len(cd_res))),
    }


def evaluate_rec_difficulty_crosswalk(model: nn.Module, *, device: str = "cpu") -> dict[str, float]:
    rec_map = {
        "REC03": "C03_GRID_TRANSFORM_ARC",
        "REC04": "C04_COMPOSITIONAL_SCAN",
        "REC08": "C08_ADAPTIVE_MEMORY_REVISION",
        "REC09": "C09_METACOGNITION_SELF_CHECK",
        "REC10": "C10_LANGUAGE_MATH_TRANSFER",
    }
    out: dict[str, float] = {}
    for rid, fam in rec_map.items():
        preds = evaluate_x6_policy_cases(model, build_x6_split(split="dev", per_family=2, families=(fam,), rng_namespace="rec"), batch_size=4, device=device)
        out[rid] = float(sum(int(p["correct"]) for p in preds) / max(1, len(preds)))
    return out


def analyze_x6_b1_bridge_factorial(receipts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute counterbalanced S1 B1-Bridge 2x2 factorial effects, renderer gap, McNemar & Holm."""
    by_cell: dict[tuple[str, str, int], Mapping[str, Any]] = {}
    for r in receipts:
        if r.get("stage") == "S1" and r.get("role", "b1_bridge") == "b1_bridge":
            by_cell[(str(r["coverage"]), str(r["exposure"]), int(r["init_seed"]))] = r

    seeds = sorted({k[2] for k in by_cell})
    per_seed: dict[str, Any] = {}
    cov_effs, fresh_effs, inter_effs, r_gaps = [], [], [], []
    for s in seeds:
        needed = [("narrow", "repeated", s), ("narrow", "fresh", s), ("broad", "repeated", s), ("broad", "fresh", s)]
        if not all(k in by_cell for k in needed):
            continue
        nr = float(by_cell[("narrow", "repeated", s)]["dev_joint_y"])
        nf = float(by_cell[("narrow", "fresh", s)]["dev_joint_y"])
        br = float(by_cell[("broad", "repeated", s)]["dev_joint_y"])
        bf = float(by_cell[("broad", "fresh", s)]["dev_joint_y"])
        cov_effs.append(0.5 * ((br - nr) + (bf - nf)))
        fresh_effs.append(0.5 * ((nf - nr) + (bf - br)))
        inter_effs.append((bf - br) - (nf - nr))
        r_gaps.extend(float(by_cell[k].get("renderer_gap", 0.0)) for k in needed)
        per_seed[str(s)] = {
            "narrow_repeated": nr,
            "narrow_fresh": nf,
            "broad_repeated": br,
            "broad_fresh": bf,
            "coverage_effect": cov_effs[-1],
            "freshness_effect": fresh_effs[-1],
            "interaction": inter_effs[-1],
        }

    noise_dups = [r for r in receipts if r.get("stage") == "S1" and r.get("role") == "noise_quant_swapped"]
    pvals_map: dict[str, float] = {}
    mcnemar_summary: dict[str, Any] = {}
    if per_seed:
        s0 = min(int(k) for k in per_seed)
        ga = by_cell[("narrow", "repeated", s0)].get("group_outcomes", [])
        gb = by_cell[("broad", "fresh", s0)].get("group_outcomes", [])
        if ga and gb and len(ga) == len(gb):
            mc = exact_mcnemar_test([bool(x) for x in ga], [bool(y) for y in gb])
            mcnemar_summary = dict(mc)
            pvals_map["broad_fresh_vs_narrow_repeated"] = float(mc.get("p_value", 1.0))

    holm = holm_bonferroni_adjust(pvals_map) if pvals_map else {"adjusted_p_values": {}, "rejected": {}}
    return {
        "schema": "elendril-x6-b1-bridge-analysis-v1",
        "complete_seeds": sorted(int(s) for s in per_seed),
        "three_seed_intervals_label": "EXPLORATORY_3_SEED",
        "per_seed": per_seed,
        "mean_coverage_effect": (sum(cov_effs) / len(cov_effs)) if cov_effs else None,
        "mean_freshness_effect": (sum(fresh_effs) / len(fresh_effs)) if fresh_effs else None,
        "mean_interaction": (sum(inter_effs) / len(inter_effs)) if inter_effs else None,
        "mean_renderer_gap": (sum(r_gaps) / len(r_gaps)) if r_gaps else None,
        "noise_quant_runs": [{"job_id": r["job_id"], "device": r["device"], "dev_joint_y": r["dev_joint_y"]} for r in noise_dups],
        "mcnemar_broad_fresh_vs_narrow_repeated": mcnemar_summary,
        "holm_adjusted": holm,
    }


__all__ = [
    "X6CognitivePolicy",
    "analyze_x6_b1_bridge_factorial",
    "evaluate_c_depth_scaling",
    "evaluate_c_mem_role_reversal",
    "evaluate_c_transport_interchange",
    "evaluate_d_graft_controls",
    "evaluate_rec_difficulty_crosswalk",
    "evaluate_x6_counterbalanced_panel",
    "evaluate_x6_five_learning_modes",
    "evaluate_x6_l0_l5_profile",
    "evaluate_x6_policy_cases",
    "is_x6_case_exact",
    "parse_x6_strict_output",
]
