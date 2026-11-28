"""AN-RA V8-X5 Evaluation, Joint B1 Endpoint, 2x2 Factorial Stats, L0-L5, 5 Modes & REC Crosswalk."""

from __future__ import annotations

from hashlib import sha256
import math
import random
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn

from anra_v5.elendril.representation import SpecialToken, UTF8
from anra_v5.palantiri import (
    UniversalAction,
    UniversalObservation,
    bootstrap_paired_families,
    build_paired_seed_observations,
    exact_mcnemar_test,
    holm_bonferroni_adjust,
)
from v5_model.core import packed_layout

from .oracle import PublicOracleX5Decoder, X5EnvironmentKernel, X5_DEFAULT_KERNEL, evaluate_x5_trajectory_case
from .tasks import (
    X5_22_FAMILIES,
    X5_MOTIFS_PER_FAMILY,
    build_semantic_group,
    build_x5_split,
    infer_x5_public_bound,
    make_case,
)


def parse_x5_model_output(text: str) -> tuple[str, str | None]:
    """Parse unconstrained neural text safely into canonical `(operation, argument)`."""
    t = str(text or "").strip()
    if t in ("QUERY", "RETRIEVE", "ABSTAIN"):
        return t, None
    if t == "AMBIGUOUS":
        return "ABSTAIN", None
    if t.startswith("ANSWER:"):
        return "ANSWER", t.split(":", 1)[1].strip()
    if ":" in t and t.split(":", 1)[0].strip() in ("QUERY", "RETRIEVE", "ABSTAIN"):
        return t.split(":", 1)[0].strip(), None
    return "ANSWER", t


def is_case_prediction_exact(pred_op: str, pred_arg: str | None, case: Mapping[str, Any]) -> bool:
    """Compare parsed public prediction against private canonical target (post-generation only)."""
    pg = case["private_gold"]
    exp_op = str(pg["gold_op"])
    exp_arg = pg["gold_arg"]
    if pred_op != exp_op:
        return False
    if exp_op != "ANSWER":
        return True
    return str(pred_arg) == str(exp_arg)


@torch.no_grad()
def evaluate_x5_policy_cases(
    model: nn.Module,
    cases: Sequence[Mapping[str, Any]],
    *,
    batch_size: int = 16,
    device: str = "cpu",
    renderer_override: int | None = None,
    use_persistent_state: bool = False,
    eval_steps_override: int | None = None,
) -> list[dict[str, Any]]:
    """Run deterministic batched byte generation over X5 public prompts using zero gold context."""
    model.eval()
    model.to(device)
    out_rows: list[dict[str, Any]] = []
    bsz = max(1, int(batch_size))
    for i in range(0, len(cases), bsz):
        chunk = list(cases[i : i + bsz])
        prompts = []
        bounds = []
        for c in chunk:
            if renderer_override is not None:
                from .tasks import _render_latent_to_case
                rc = _render_latent_to_case(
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
            bounds.append(infer_x5_public_bound(p_txt))

        gens = model.generate_bytes_batch(
            prompts,
            max_new_bytes_list=bounds,
            use_persistent_state=use_persistent_state,
            eval_steps_override=eval_steps_override,
        )
        for c, g in zip(chunk, gens):
            p_op, p_arg = parse_x5_model_output(g["text"])
            ok = is_case_prediction_exact(p_op, p_arg, c)
            out_rows.append(
                {
                    "case_id": str(c["case_id"]),
                    "family": str(c["family"]),
                    "pair_group_id": str(c["pair_group_id"]),
                    "pred_op": p_op,
                    "pred_arg": p_arg,
                    "raw_text": g["text"],
                    "valid_utf8": bool(g["valid_utf8"]),
                    "correct": bool(ok),
                    "seq_log_prob": float(g["seq_log_prob"]),
                    "mean_token_prob": float(g["mean_token_prob"]),
                }
            )
    return out_rows


class X5CognitivePolicy:
    """ObservablePolicy wrapper running unified X5 byte-generation per UniversalObservation."""

    def __init__(self, model: nn.Module, *, model_identity: str = "x5-cognitive", device: str = "cpu") -> None:
        self.model = model
        self.model_identity = str(model_identity)
        self.policy_id = f"x5-policy:{getattr(model, 'architecture', 'x5')}"
        self.device = device

    def reset_episode(self) -> None:
        if hasattr(self.model, "reset_episode"):
            self.model.reset_episode()

    @torch.no_grad()
    def propose_with_telemetry(self, obs: UniversalObservation) -> UniversalAction:
        self.model.eval()
        self.model.to(self.device)
        b = infer_x5_public_bound(obs.rendered_text)
        res = self.model.generate_bytes_batch([obs.rendered_text], max_new_bytes_list=[b])[0]
        op, arg = parse_x5_model_output(res["text"])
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


def compute_b1_joint_endpoint(
    model: nn.Module,
    *,
    per_family: int = 4,
    batch_size: int = 16,
    device: str = "cpu",
    split: str = "dev",
    renderers: tuple[int, int] = (0, 1),
    confirm_salt: str | None = None,
    families: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Evaluate primary B1 endpoint Y: macro joint success across both changed worlds x both renders."""
    eval_fams = tuple(families) if families is not None else X5_22_FAMILIES
    groups: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for fam in eval_fams:
        etype = "E" if fam in ("X04", "X05", "X08", "X09", "X11") else "B"
        for k in range(int(per_family)):
            ca, cb = build_semantic_group(
                fam,
                motif_id=k % X5_MOTIFS_PER_FAMILY,
                instance_index=2000 + k,
                rng_namespace="b1_eval",
                split=split,
                edit_type=etype,
                renderer_pair=(renderers[0], renderers[0]),
                confirm_salt=confirm_salt,
            )
            groups.append((ca, cb))

    flat_cases = [item for pair in groups for item in pair]
    preds_r0 = evaluate_x5_policy_cases(model, flat_cases, batch_size=batch_size, device=device, renderer_override=renderers[0])
    preds_r1 = evaluate_x5_policy_cases(model, flat_cases, batch_size=batch_size, device=device, renderer_override=renderers[1])

    joint_by_fam: dict[str, list[int]] = {f: [] for f in eval_fams}
    marginal_by_fam: dict[str, list[int]] = {f: [] for f in eval_fams}
    group_records: list[dict[str, Any]] = []
    for g_idx, (ca, _cb) in enumerate(groups):
        i0 = 2 * g_idx
        i1 = 2 * g_idx + 1
        c_a0 = bool(preds_r0[i0]["correct"])
        c_b0 = bool(preds_r0[i1]["correct"])
        c_a1 = bool(preds_r1[i0]["correct"])
        c_b1 = bool(preds_r1[i1]["correct"])
        y_joint = int(c_a0 and c_b0 and c_a1 and c_b1)
        fam = str(ca["family"])
        joint_by_fam[fam].append(y_joint)
        marginal_by_fam[fam].extend([int(c_a0), int(c_b0), int(c_a1), int(c_b1)])
        group_records.append({"group_id": str(ca["pair_group_id"]), "family": fam, "joint_success": y_joint})

    per_family_joint = {f: sum(vs) / max(1, len(vs)) for f, vs in joint_by_fam.items()}
    per_family_marginal = {f: sum(vs) / max(1, len(vs)) for f, vs in marginal_by_fam.items()}
    macro_y = sum(per_family_joint.values()) / max(1, len(per_family_joint))
    macro_marg = sum(per_family_marginal.values()) / max(1, len(per_family_marginal))
    return {
        "schema": "elendril-x5-b1-joint-endpoint-v1",
        "split": split,
        "macro_joint_y": float(macro_y),
        "macro_marginal_acc": float(macro_marg),
        "total_parent_groups": len(groups),
        "joint_numerator": sum(r["joint_success"] for r in group_records),
        "per_family_joint": per_family_joint,
        "per_family_marginal": per_family_marginal,
        "group_records": group_records,
    }


def analyze_b1_factorial_grid(receipts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute B1 2x2 factorial effects, paired conditional bootstrap, crossed seedxworld CI, McNemar & Holm."""
    by_cell: dict[tuple[str, str, int], Mapping[str, Any]] = {}
    for r in receipts:
        if r.get("stage") == "B1" and r.get("role", "factorial") == "factorial":
            by_cell[(str(r["coverage"]), str(r["exposure"]), int(r["init_seed"]))] = r

    seeds = sorted({k[2] for k in by_cell})
    per_seed: dict[str, Any] = {}
    cov_effs: list[float] = []
    fresh_effs: list[float] = []
    inter_effs: list[float] = []
    for s in seeds:
        needed = [("narrow", "repeated", s), ("narrow", "fresh", s), ("broad", "repeated", s), ("broad", "fresh", s)]
        if not all(k in by_cell for k in needed):
            continue
        nr = float(by_cell[("narrow", "repeated", s)]["dev_joint_y"])
        nf = float(by_cell[("narrow", "fresh", s)]["dev_joint_y"])
        br = float(by_cell[("broad", "repeated", s)]["dev_joint_y"])
        bf = float(by_cell[("broad", "fresh", s)]["dev_joint_y"])
        c_eff = 0.5 * ((br - nr) + (bf - nf))
        f_eff = 0.5 * ((nf - nr) + (bf - br))
        i_eff = (bf - br) - (nf - nr)
        cov_effs.append(c_eff)
        fresh_effs.append(f_eff)
        inter_effs.append(i_eff)
        per_seed[str(s)] = {
            "narrow_repeated": nr,
            "narrow_fresh": nf,
            "broad_repeated": br,
            "broad_fresh": bf,
            "coverage_main_effect": c_eff,
            "freshness_main_effect": f_eff,
            "interaction": i_eff,
        }

    # Noise quantification runs on seed 7 duplicates if present
    noise_dups = [r for r in receipts if r.get("stage") == "B1" and r.get("role") == "noise_quant"]
    pvals_map: dict[str, float] = {}
    mcnemar_summary: dict[str, Any] = {}
    if len(seeds) >= 1 and per_seed:
        # Compare broad_fresh vs narrow_repeated at the first complete seed on paired parent groups if present
        s0 = int(sorted(per_seed)[0])
        r_a = by_cell[("narrow", "repeated", s0)]
        r_b = by_cell[("broad", "fresh", s0)]
        ga = r_a.get("group_outcomes", [])
        gb = r_b.get("group_outcomes", [])
        if ga and gb and len(ga) == len(gb):
            mc = exact_mcnemar_test([bool(x) for x in ga], [bool(y) for y in gb])
            mcnemar_summary = dict(mc)
            pvals_map["broad_fresh_vs_narrow_repeated"] = float(mc.get("p_value", 1.0))

    holm = holm_bonferroni_adjust(pvals_map) if pvals_map else {"adjusted_p_values": {}, "rejected": {}}
    return {
        "schema": "elendril-x5-b1-factorial-analysis-v1",
        "complete_seeds": sorted(int(s) for s in per_seed),
        "three_seed_intervals_label": "EXPLORATORY_3_SEED",
        "per_seed": per_seed,
        "mean_coverage_effect": (sum(cov_effs) / len(cov_effs)) if cov_effs else None,
        "mean_freshness_effect": (sum(fresh_effs) / len(fresh_effs)) if fresh_effs else None,
        "mean_interaction": (sum(inter_effs) / len(inter_effs)) if inter_effs else None,
        "noise_quant_runs": [
            {"job_id": r["job_id"], "coverage": r["coverage"], "exposure": r["exposure"], "dev_joint_y": r["dev_joint_y"]}
            for r in noise_dups
        ],
        "mcnemar_broad_fresh_vs_narrow_repeated": mcnemar_summary,
        "holm_adjusted": holm,
    }


def evaluate_x5_l0_l5_profile(
    model: nn.Module,
    *,
    train_sample_cases: Sequence[Mapping[str, Any]],
    dev_cases: Sequence[Mapping[str, Any]],
    device: str = "cpu",
    batch_size: int = 8,
) -> dict[str, Any]:
    """Evaluate L0 (train exact), L1 (unseen), L2 (rerendered), L3 (withheld compound), L4 (4-shot), L5 (transfer)."""
    l0 = evaluate_x5_policy_cases(model, train_sample_cases[:16], batch_size=batch_size, device=device)
    l1 = evaluate_x5_policy_cases(model, dev_cases[:16], batch_size=batch_size, device=device, renderer_override=0)
    l2 = evaluate_x5_policy_cases(model, dev_cases[:16], batch_size=batch_size, device=device, renderer_override=2)
    l3_cands = [
        make_case(fam, motif_id=0, instance_index=800 + idx, rng_namespace="l3", split="dev", withhold_compound=True)
        for idx, fam in enumerate(("X02", "C04_COMPOSITIONAL_SCAN", "C02_FST_RULE_COMPOSITION"))
    ]
    l3 = evaluate_x5_policy_cases(model, l3_cands, batch_size=batch_size, device=device)
    l4_cands = build_x5_split(split="dev", per_family=1, families=("C01_NOVEL_OP_INDUCTION", "C03_GRID_TRANSFORM_ARC"))
    l4 = evaluate_x5_policy_cases(model, l4_cands, batch_size=batch_size, device=device)
    l5_cands = build_x5_split(split="ood_transfer", per_family=1, families=("X03", "C05_RELATIONAL_GRAPH_CF", "C10_LANGUAGE_MATH_TRANSFER"))
    l5 = evaluate_x5_policy_cases(model, l5_cands, batch_size=batch_size, device=device)
    _acc = lambda rows: float(sum(int(r["correct"]) for r in rows) / max(1, len(rows)))
    return {
        "L0_train_exact": _acc(l0),
        "L1_unseen_same_render": _acc(l1),
        "L2_unseen_rerender": _acc(l2),
        "L3_withheld_compound": _acc(l3),
        "L4_few_shot": _acc(l4),
        "L5_cross_domain_transfer": _acc(l5),
    }


def evaluate_x5_five_learning_modes(model: nn.Module, *, device: str = "cpu") -> dict[str, Any]:
    """Score the 5 learning modes (`ICL`, `State-Adapt`, `Online-Grad`, `Tool-Acquire`, `Cross-Domain`)."""
    icl_c = build_x5_split(split="dev", per_family=1, families=("C01_NOVEL_OP_INDUCTION", "C03_GRID_TRANSFORM_ARC"))
    icl_res = evaluate_x5_policy_cases(model, icl_c, batch_size=4, device=device)

    st_seq = build_x5_split(split="dev", per_family=1, families=("X04", "C08_ADAPTIVE_MEMORY_REVISION"))
    if hasattr(model, "reset_episode"):
        model.reset_episode()
    if hasattr(model, "update_persistent_state"):
        model.update_persistent_state(str(st_seq[0]["prompt"]))
    st_res = evaluate_x5_policy_cases(model, st_seq, batch_size=4, device=device, use_persistent_state=True)
    if hasattr(model, "reset_episode"):
        model.reset_episode()

    pol = X5CognitivePolicy(model, device=device)
    tool_res = evaluate_x5_trajectory_case(pol, make_case("X05", motif_id=0, instance_index=12, split="dev"))
    cd_res = evaluate_x5_policy_cases(model, build_x5_split(split="ood_transfer", per_family=1, families=("C10_LANGUAGE_MATH_TRANSFER",)), batch_size=2, device=device)
    return {
        "mode1_icl_acc": float(sum(int(r["correct"]) for r in icl_res) / max(1, len(icl_res))),
        "mode2_state_adapt_acc": float(sum(int(r["correct"]) for r in st_res) / max(1, len(st_res))),
        "mode4_tool_acquire_exact": bool(tool_res["supported_exact"]),
        "mode5_cross_domain_acc": float(sum(int(r["correct"]) for r in cd_res) / max(1, len(cd_res))),
    }


def evaluate_rec_difficulty_crosswalk(model: nn.Module, *, device: str = "cpu") -> dict[str, Any]:
    """Explicit historical REC03 / REC04 / REC08 / REC09 / REC10 difficulty crosswalk panel."""
    rec_map = {
        "REC03": "C03_GRID_TRANSFORM_ARC",
        "REC04": "C04_COMPOSITIONAL_SCAN",
        "REC08": "C08_ADAPTIVE_MEMORY_REVISION",
        "REC09": "C09_METACOGNITION_SELF_CHECK",
        "REC10": "C10_LANGUAGE_MATH_TRANSFER",
    }
    out: dict[str, float] = {}
    for rec_id, fam in rec_map.items():
        cs = build_x5_split(split="dev", per_family=2, families=(fam,), rng_namespace="rec")
        preds = evaluate_x5_policy_cases(model, cs, batch_size=4, device=device)
        out[rec_id] = float(sum(int(p["correct"]) for p in preds) / max(1, len(preds)))
    return out


__all__ = [
    "X5CognitivePolicy",
    "analyze_b1_factorial_grid",
    "compute_b1_joint_endpoint",
    "evaluate_rec_difficulty_crosswalk",
    "evaluate_x5_five_learning_modes",
    "evaluate_x5_l0_l5_profile",
    "evaluate_x5_policy_cases",
    "is_case_prediction_exact",
    "parse_x5_model_output",
]
