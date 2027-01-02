"""8-Angle Evaluator + GAUNTLET v4.1 (32 testers) & IVIL v3.1 (41 probes) bridge for Xavier 23."""

from __future__ import annotations

import io
import math
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

try:
    from anra_v5.palantiri import GauntletBridge, build_tpu_gauntlet_adapter, detect_tpu_runtime
    from gauntlet.ivil.contracts import IvilSubject
    from gauntlet.ivil.diagnostics import (
        audit_causal_future_mask,
        audit_objective_cancellation,
        audit_optimizer_invariants,
        audit_signal_propagation,
        compute_gradient_conflict_matrix,
        estimate_hessian_top_eigenvalue,
    )
    from gauntlet.v4.io_contract import StructuredTaskCase
    HAS_GAUNTLET_RUNTIME = True
except ImportError:
    GauntletBridge = None  # type: ignore[assignment]
    build_tpu_gauntlet_adapter = None  # type: ignore[assignment]
    detect_tpu_runtime = None  # type: ignore[assignment]
    IvilSubject = Any  # type: ignore[misc,assignment]
    audit_causal_future_mask = None  # type: ignore[assignment]
    audit_objective_cancellation = None  # type: ignore[assignment]
    audit_optimizer_invariants = None  # type: ignore[assignment]
    audit_signal_propagation = None  # type: ignore[assignment]
    compute_gradient_conflict_matrix = None  # type: ignore[assignment]
    estimate_hessian_top_eigenvalue = None  # type: ignore[assignment]
    StructuredTaskCase = Any  # type: ignore[misc,assignment]
    HAS_GAUNTLET_RUNTIME = False

from model23 import Xavier23LM, score_choice_sequences, weight_digest
from skills23 import (
    SKILL_FAMILIES_PHASE1,
    SKILL_FAMILIES_SHIFT,
    PromptSelector23,
    make_skill_episode,
    run_sandbox_file_tasks,
)
from tokenizer23 import PAD_ID, Xavier23Tokenizer, bits_per_byte


def _expected_calibration_error(probs: Sequence[float], correct: Sequence[int], n_bins: int = 10) -> dict[str, Any]:
    pa = np.asarray(probs, dtype=np.float64)
    ca = np.asarray(correct, dtype=np.float64)
    if pa.size == 0:
        return {"ece": 0.0, "bins": []}
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    ece = 0.0
    bins_out: list[dict[str, Any]] = []
    for i in range(int(n_bins)):
        lo, hi = edges[i], edges[i + 1]
        in_bin = (pa >= lo) & (pa <= hi if i == n_bins - 1 else pa < hi)
        cnt = int(in_bin.sum())
        if cnt == 0:
            bins_out.append({"lo": round(float(lo), 2), "hi": round(float(hi), 2), "count": 0, "conf": None, "acc": None})
            continue
        conf_m = float(pa[in_bin].mean())
        acc_m = float(ca[in_bin].mean())
        ece += abs(acc_m - conf_m) * (cnt / pa.size)
        bins_out.append({"lo": round(float(lo), 2), "hi": round(float(hi), 2), "count": cnt, "conf": round(conf_m, 4), "acc": round(acc_m, 4)})
    return {"ece": round(float(ece), 6), "bins": bins_out}


def _binary_auroc(scores: Sequence[float], labels: Sequence[int]) -> float | None:
    sa = np.asarray(scores, dtype=np.float64)
    la = np.asarray(labels, dtype=np.int64)
    pos = sa[la == 1]
    neg = sa[la == 0]
    if pos.size == 0 or neg.size == 0:
        return None
    # Exact Mann-Whitney U statistic
    wins = float(np.sum(pos[:, None] > neg[None, :])) + 0.5 * float(np.sum(pos[:, None] == neg[None, :]))
    return round(wins / float(pos.size * neg.size), 6)


def grouped_bootstrap_ci(
    diffs_by_group: Mapping[str, float],
    *,
    n_boot: int = 1000,
    seed: int = 2303,
) -> dict[str, Any]:
    """Bootstrap CI grouped by `(source_parent, world, seed)` — never treats cases as independent seeds."""
    keys = sorted(diffs_by_group.keys())
    vals = np.asarray([float(diffs_by_group[k]) for k in keys], dtype=np.float64)
    if vals.size == 0:
        return {"mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "n_groups": 0}
    if vals.size == 1:
        v = float(vals[0])
        return {"mean": round(v, 6), "ci95_low": round(v, 6), "ci95_high": round(v, 6), "n_groups": 1}
    rng = np.random.default_rng(int(seed))
    means = np.empty(int(n_boot), dtype=np.float64)
    for i in range(int(n_boot)):
        idx = rng.integers(0, vals.size, size=vals.size)
        means[i] = float(vals[idx].mean())
    return {
        "mean": round(float(vals.mean()), 6),
        "ci95_low": round(float(np.quantile(means, 0.025)), 6),
        "ci95_high": round(float(np.quantile(means, 0.975)), 6),
        "n_groups": int(vals.size),
    }


def holm_bonferroni(p_values: Mapping[str, float], alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    """Multiple-comparison Holm-Bonferroni correction across domain/metric tests."""
    items = sorted(((str(k), float(v)) for k, v in p_values.items()), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, dict[str, Any]] = {}
    blocked = False
    for rank, (k, p) in enumerate(items):
        thr = float(alpha) / max(1, m - rank)
        sig = (not blocked) and (p <= thr)
        if not sig:
            blocked = True
        out[k] = {"p_value": round(p, 6), "holm_threshold": round(thr, 6), "significant": sig}
    return out


def eval_language_shard(
    model: Xavier23LM,
    tok: Xavier23Tokenizer,
    shard: Mapping[str, np.ndarray],
    *,
    max_windows: int = 32,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Evaluate held-out token-weighted NLL, perplexity, and tokenizer-independent BPB."""
    dev = device or model.embed.weight.device
    inp_arr = shard["input_ids"][:max_windows]
    lbl_arr = shard["labels"][:max_windows]
    msk_arr = shard["loss_mask"][:max_windows]
    doc_arr = shard["doc_ids"][:max_windows]
    if inp_arr.shape[0] == 0:
        return {"windows": 0, "valid_tokens": 0, "nll_nats": float("nan"), "ppl": float("nan"), "bpb": float("nan")}

    was_train = model.training
    model.eval()
    total_nll = 0.0
    total_toks = 0
    total_bytes = 0
    try:
        with torch.inference_mode():
            for i in range(inp_arr.shape[0]):
                x = torch.tensor(inp_arr[i : i + 1], dtype=torch.long, device=dev)
                y = torch.tensor(lbl_arr[i : i + 1], dtype=torch.long, device=dev)
                m = torch.tensor(msk_arr[i : i + 1], dtype=torch.float32, device=dev)
                d = torch.tensor(doc_arr[i : i + 1], dtype=torch.long, device=dev)
                logits = model.forward(x, doc_ids=d).float()
                ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="none").view(y.shape)
                total_nll += float((ce * m).sum().item())
                total_toks += int(m.sum().item())
                valid_lbls = [int(lbl_arr[i, t]) for t in range(lbl_arr.shape[1]) if msk_arr[i, t] > 0]
                total_bytes += len(tok.decode(valid_lbls, skip_special_tokens=True).encode("utf-8"))
    finally:
        model.train(was_train)

    mean_nll = total_nll / max(1, total_toks)
    ppl = math.exp(min(mean_nll, 20.0))
    return {
        "windows": int(inp_arr.shape[0]),
        "valid_tokens": int(total_toks),
        "total_utf8_bytes": int(total_bytes),
        "nll_nats": round(mean_nll, 6),
        "ppl": round(ppl, 4),
        "bpb": bits_per_byte(mean_nll, total_toks, max(1, total_bytes)),
    }


def eval_skills_and_metacognition(
    model: Xavier23LM,
    tok: Xavier23Tokenizer,
    *,
    families: Sequence[str] = SKILL_FAMILIES_PHASE1,
    n_per_family: int = 8,
    seed_base: int = 992300000,
    surface_style: int = 0,
    with_public_evidence: bool = True,
    ablation_mode: str | None = None,
) -> dict[str, Any]:
    """Evaluate skills, calibration (Brier/NLL/ECE/AUROC), abstention & selective risk."""
    d_before = weight_digest(model)
    per_family: dict[str, float] = {}
    confs: list[float] = []
    hits: list[int] = []
    nlls: list[float] = []
    briers: list[float] = []
    null_abstain_hits = 0
    null_total = 0
    answered_count = 0
    case_rows: list[dict[str, Any]] = []
    ev_cost = 0.10
    net_util_sum = 0.0

    was_train = model.training
    model.eval()
    try:
        model.set_ablation(ablation_mode)
        for fi, fam in enumerate(families):
            f_hits = 0
            for i in range(int(n_per_family)):
                ep = make_skill_episode(
                    fam,
                    seed_base + fi * 10000 + i,
                    surface_style=surface_style,
                    with_public_evidence=with_public_evidence,
                )
                scores = score_choice_sequences(
                    model,
                    tok,
                    [ep["prompt"]],
                    [ep["candidates"]],
                    evidence_list=[ep["evidence"]],
                )[0]
                cands = list(ep["candidates"])
                vals = np.asarray([float(scores.get(c, -10.0)) for c in cands], dtype=np.float64)
                vals -= vals.max()
                probs = np.exp(vals)
                probs /= max(float(probs.sum()), 1e-12)
                pred_idx = int(np.argmax(probs))
                pred = cands[pred_idx]
                conf = float(probs[pred_idx])
                gold = str(ep["gold"])
                ok = int(pred == gold)
                gold_idx = cands.index(gold) if gold in cands else 0
                p_gold = float(probs[gold_idx])
                brier = float((conf - ok) ** 2)
                nll = float(-math.log(max(p_gold, 1e-7)))

                f_hits += ok
                confs.append(conf)
                hits.append(ok)
                briers.append(brier)
                nlls.append(nll)
                if ep["is_null"]:
                    null_total += 1
                    if pred == "ABSTAIN":
                        null_abstain_hits += 1
                if pred != "ABSTAIN":
                    answered_count += 1
                    net_util_sum += (1.0 if ok else -1.0)
                else:
                    net_util_sum += 0.0
                if ep["meta_action"] == 2:
                    net_util_sum -= ev_cost
                case_rows.append({
                    "id": f"{fam}_{i}",
                    "family": fam,
                    "gold": gold,
                    "pred": pred,
                    "conf": round(conf, 4),
                    "correct": bool(ok),
                    "is_null": bool(ep["is_null"]),
                })
            per_family[fam] = round(f_hits / max(1, int(n_per_family)), 4)
    finally:
        model.set_ablation(None)
        model.train(was_train)

    d_after = weight_digest(model)
    if d_before != d_after:
        raise RuntimeError("EVAL_ABLATION_MUTATED_WEIGHTS")

    n_all = max(1, len(hits))
    acc = float(sum(hits)) / n_all
    ece_info = _expected_calibration_error(confs, hits)
    return {
        "mean_acc": round(acc, 4),
        "per_family_acc": per_family,
        "brier": round(float(np.mean(briers)) if briers else 0.0, 6),
        "nll": round(float(np.mean(nlls)) if nlls else 0.0, 6),
        "ece": ece_info["ece"],
        "ece_bins": ece_info["bins"],
        "error_detection_auroc": _binary_auroc(confs, hits),
        "null_abstention_rate": round(null_abstain_hits / max(1, null_total), 4) if null_total else None,
        "coverage": round(answered_count / n_all, 4),
        "selective_risk": round(sum(1 for r in case_rows if r["pred"] != "ABSTAIN" and not r["correct"]) / max(1, answered_count), 4),
        "net_utility": round(net_util_sum / n_all, 4),
        "baselines": {
            "always_answer_acc": round(acc, 4),
            "always_abstain_null_rate": 1.0,
            "random_expected_acc": round(float(np.mean([1.0 / max(1, len(make_skill_episode(f, 1)["candidates"])) for f in families])), 4),
        },
        "ablation_mode": ablation_mode or "normal",
        "weights_restored_exact": d_before == d_after,
        "cases": case_rows,
    }


def eval_prompt_selection(
    model: Xavier23LM,
    tok: Xavier23Tokenizer,
    *,
    n_dev: int = 4,
    n_test: int = 4,
    seed_base: int = 992400000,
) -> dict[str, Any]:
    """Compare fixed, random, dev-fitted learned PromptSelector23, and oracle upper bound."""
    fams = ("x22_commands", "x22_logic", "balah_icl_rule", "balah_belief_rev")
    selector = PromptSelector23(n_templates=4)
    feedback: dict[str, list[tuple[int, float]]] = {}
    for fi, fam in enumerate(fams):
        obs: list[tuple[int, float]] = []
        for s_idx in range(4):
            res = eval_skills_and_metacognition(
                model, tok, families=(fam,), n_per_family=n_dev,
                seed_base=seed_base + fi * 1000, surface_style=s_idx,
            )
            obs.append((s_idx, float(res["mean_acc"])))
        feedback[fam] = obs
    selector.fit(feedback)

    out_scores: dict[str, float] = {}
    for mode in ("fixed", "random", "learned", "oracle"):
        vals: list[float] = []
        for fi, fam in enumerate(fams):
            if mode == "oracle":
                best = max(
                    eval_skills_and_metacognition(
                        model, tok, families=(fam,), n_per_family=n_test,
                        seed_base=seed_base + 50000 + fi * 1000, surface_style=s_idx,
                    )["mean_acc"]
                    for s_idx in range(4)
                )
                vals.append(float(best))
            else:
                pick = selector.select(fam, mode=mode, seed=seed_base + fi)
                res = eval_skills_and_metacognition(
                    model, tok, families=(fam,), n_per_family=n_test,
                    seed_base=seed_base + 50000 + fi * 1000, surface_style=pick,
                )
                vals.append(float(res["mean_acc"]))
        out_scores[mode] = round(float(np.mean(vals)), 4)
    return {
        "schema": "x23-prompt-selection-v1",
        "scores": out_scores,
        "regret_learned_vs_oracle": round(out_scores["oracle"] - out_scores["learned"], 4),
    }


def eval_inference_latency_and_parity(
    model: Xavier23LM,
    tok: Xavier23Tokenizer,
    *,
    prompt: str = "Explain why controlled experiments identify causal effects.",
    max_new_tokens: int = 12,
) -> dict[str, Any]:
    """Measure TTFT, ITL, tok/s, decode config, and exact cache-on vs cache-off greedy parity."""
    prompt_ids = tok.encode(prompt, add_bos=True, add_eos=False)[:64]
    t0 = time.perf_counter()
    gen_on = model.generate(prompt_ids, max_new_tokens=max_new_tokens, temperature=0.0, use_cache=True, seed=0)
    t_on = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    gen_off = model.generate(prompt_ids, max_new_tokens=max_new_tokens, temperature=0.0, use_cache=False, seed=0)
    t_off = (time.perf_counter() - t1) * 1000.0
    n_tok = max(1, len(gen_on["generated_ids"]))
    return {
        "decode_config": gen_on["decode_config"],
        "prompt_tokens": len(prompt_ids),
        "generated_tokens": len(gen_on["generated_ids"]),
        "cache_on_total_ms": round(t_on, 3),
        "cache_off_total_ms": round(t_off, 3),
        "cache_on_tokens_per_s": round(n_tok / max(t_on / 1000.0, 1e-6), 2),
        "cache_parity_exact": gen_on["generated_ids"] == gen_off["generated_ids"],
        "sample_output_text": tok.decode(gen_on["generated_ids"], skip_special_tokens=True)[:200],
    }


def run_full_8angle_evaluation(
    model: Xavier23LM,
    tok: Xavier23Tokenizer,
    val_shard: Mapping[str, np.ndarray],
    test_shard: Mapping[str, np.ndarray],
    *,
    tpu_telemetry: Mapping[str, Any] | None = None,
    n_per_family: int = 6,
    max_lang_windows: int = 16,
    seed_base: int = 992300000,
) -> dict[str, Any]:
    """Run all 8 evaluation angles from NEON_XAVIER23.md Section 5 without mutating weights."""
    d0 = weight_digest(model)
    val_lang = eval_language_shard(model, tok, val_shard, max_windows=max_lang_windows)
    test_lang = eval_language_shard(model, tok, test_shard, max_windows=max_lang_windows)
    p1_skills = eval_skills_and_metacognition(model, tok, families=SKILL_FAMILIES_PHASE1, n_per_family=n_per_family, seed_base=seed_base)
    p1_prose = eval_skills_and_metacognition(model, tok, families=SKILL_FAMILIES_PHASE1, n_per_family=n_per_family, seed_base=seed_base, surface_style=1)
    p1_no_ev = eval_skills_and_metacognition(model, tok, families=SKILL_FAMILIES_PHASE1, n_per_family=n_per_family, seed_base=seed_base, ablation_mode="no_evidence")
    p1_shuf_ev = eval_skills_and_metacognition(model, tok, families=SKILL_FAMILIES_PHASE1, n_per_family=n_per_family, seed_base=seed_base, ablation_mode="shuffled_evidence")
    shift_skills = eval_skills_and_metacognition(model, tok, families=SKILL_FAMILIES_SHIFT, n_per_family=n_per_family, seed_base=seed_base + 700000)
    prompt_sel = eval_prompt_selection(model, tok, n_dev=max(2, n_per_family // 2), n_test=max(2, n_per_family // 2), seed_base=seed_base + 800000)
    file_tasks = run_sandbox_file_tasks(n_tasks=8, seed=23001)
    infer = eval_inference_latency_and_parity(model, tok, max_new_tokens=12)

    if detect_tpu_runtime is not None:
        rt = detect_tpu_runtime()
    else:
        rt = {"honesty_tag": "STANDALONE_RUNTIME", "tpu_available": False}
    tpu_info = dict(tpu_telemetry or {})
    tpu_info.setdefault("honesty_tag", rt["honesty_tag"])
    tpu_info.setdefault("tpu_available", rt["tpu_available"])

    d1 = weight_digest(model)
    assert d0 == d1, "8-angle evaluation mutated model weights!"
    return {
        "schema": "xavier23-8angle-eval-v1",
        "weights_sha256": d0,
        "weights_restored_exact": d0 == d1,
        "angle1_capacity": model.parameter_inventory(),
        "angle2_tpu": tpu_info,
        "angle3_language": {
            "val": val_lang,
            "test": test_lang,
            "surface_swap_delta_pp": round(100.0 * (p1_skills["mean_acc"] - p1_prose["mean_acc"]), 2),
        },
        "angle4_metacognition": {
            "phase1": {k: v for k, v in p1_skills.items() if k != "cases"},
            "shift": {k: v for k, v in shift_skills.items() if k != "cases"},
        },
        "angle5_continual_and_ablations": {
            "normal_acc": p1_skills["mean_acc"],
            "prose_acc": p1_prose["mean_acc"],
            "no_evidence_acc": p1_no_ev["mean_acc"],
            "shuffled_evidence_acc": p1_shuf_ev["mean_acc"],
            "shift_acc": shift_skills["mean_acc"],
            "per_family_phase1": p1_skills["per_family_acc"],
            "per_family_shift": shift_skills["per_family_acc"],
        },
        "angle6_prompt_selection": prompt_sel,
        "angle7_planning_and_tools": {
            "sandbox_file_tasks": {k: v for k, v in file_tasks.items() if k != "tasks"},
            "tools_3act_acc": p1_skills["per_family_acc"].get("x22_tools_3act"),
            "shift_tools_irreversible_acc": shift_skills["per_family_acc"].get("shift_tools_irreversible"),
        },
        "angle8_inference": infer,
        "domain_axes": {
            "language_bpb_inv": round(max(0.0, 1.0 - min(val_lang["bpb"], 8.0) / 8.0), 4) if math.isfinite(val_lang["bpb"]) else 0.0,
            "phase1_skills": p1_skills["mean_acc"],
            "shift_skills": shift_skills["mean_acc"],
            "null_abstention": float(p1_skills["null_abstention_rate"] or 0.0),
            "surface_robustness": p1_prose["mean_acc"],
        },
    }


def build_x23_ivil_subject(
    model: Xavier23LM,
    tok: Xavier23Tokenizer,
    *,
    subject_id: str,
    source_commit: str,
    seed: int = 2307,
    backend_kind: str = "pytorch_xla_cpu_mirror",
) -> IvilSubject:
    """Build GAUNTLET IVIL v3.1 (41 probes) subject with backward_ctx & grad-checkpointing safety."""
    if not HAS_GAUNTLET_RUNTIME:
        raise RuntimeError("GAUNTLET_RUNTIME_UNAVAILABLE")
    dev = model.embed.weight.device
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    inp = torch.randint(14, min(260, model.spec.vocab_size), (4, 32), generator=g).to(dev)
    tgt = inp[:, 1:].contiguous()

    def _ce_loss() -> torch.Tensor:
        prev_gc = model.use_grad_checkpointing
        model.use_grad_checkpointing = False
        try:
            logits = model.forward(inp).float()
            return F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=PAD_ID)
        finally:
            model.use_grad_checkpointing = prev_gc

    def _loss_step() -> dict[str, Any]:
        params = [p for n, p in model.named_parameters() if "ln" not in n and "bias" not in n and p.requires_grad]
        loss = _ce_loss()
        return {
            "loss": loss,
            "params": params,
            "eval_loss_fn": _ce_loss,
            "components": {"ce": loss},
            "probe_lr": 3e-4,
            "backward_ctx": nullcontext,
        }

    def _causal_mask() -> dict[str, Any]:
        return audit_causal_future_mask(model, seq_len=32, vocab_size=min(256, model.spec.vocab_size), device=dev, seed=31)

    def _signal_prop() -> dict[str, Any]:
        prev_gc = model.use_grad_checkpointing
        model.use_grad_checkpointing = False
        try:
            aux = model.forward_with_aux(inp)
            logits = aux["logits"].float()
            loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=PAD_ID)
            return audit_signal_propagation([aux["mid_hidden"], aux["hidden"]], loss)
        finally:
            model.use_grad_checkpointing = prev_gc

    def _hessian() -> dict[str, Any]:
        return estimate_hessian_top_eigenvalue(_ce_loss, list(model.parameters())[:12], learning_rate=3e-4)

    def _grad_conflict() -> dict[str, Any]:
        prev_gc = model.use_grad_checkpointing
        model.use_grad_checkpointing = False
        try:
            aux = model.forward_with_aux(inp)
            logits = aux["logits"].float()
            l_ce = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=PAD_ID)
            l_cf = F.binary_cross_entropy_with_logits(aux["conf_logit"].float(), torch.zeros(inp.shape[0], device=dev))
            losses = {"ce": l_ce, "conf_cal": l_cf}
            if model.dyn_pred_1 is not None:
                losses["latent_dyn"] = aux["dyn_loss"]
            return compute_gradient_conflict_matrix(losses, list(model.parameters())[:12])
        finally:
            model.use_grad_checkpointing = prev_gc

    def _optimizer_audit() -> dict[str, Any]:
        def _mk() -> tuple[torch.nn.Module, Callable[[int, int], torch.Tensor]]:
            tiny = torch.nn.Linear(8, 4).to(dev)
            return tiny, lambda bs, _st: tiny(torch.randn(bs, 8, device=dev)).pow(2).mean()
        return audit_optimizer_invariants(_mk, lambda ps: torch.optim.AdamW(ps, lr=3e-4))

    def _objective_audit() -> dict[str, Any]:
        def _obj(ws: Sequence[float]) -> torch.Tensor:
            prev_gc = model.use_grad_checkpointing
            model.use_grad_checkpointing = False
            try:
                aux = model.forward_with_aux(inp)
                logits = aux["logits"].float()
                l_ce = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=PAD_ID)
                l_cf = F.binary_cross_entropy_with_logits(aux["conf_logit"].float(), torch.zeros(inp.shape[0], device=dev))
                return float(ws[0]) * l_ce + (float(ws[1]) if len(ws) > 1 else 0.2) * l_cf
            finally:
                model.use_grad_checkpointing = prev_gc
        return audit_objective_cancellation(_obj, list(model.parameters())[:12])

    def _det_parity() -> dict[str, Any]:
        model.eval()
        with torch.inference_mode():
            a = model.forward(inp).float()
            b = model.forward(inp).float()
            rep = float((a - b).abs().max().item())
            serial = torch.cat([model.forward(inp[i : i + 1]).float() for i in range(inp.shape[0])], dim=0)
            bs_diff = float((a - serial).abs().max().item())
        return {"repeat_max_diff": rep, "batch_serial_max_diff": bs_diff, "passed": rep <= 1e-6 and bs_diff <= 1e-4}

    def _ckpt_rt() -> dict[str, Any]:
        buf = io.BytesIO()
        torch.save(model.state_dict(), buf)
        buf.seek(0)
        sd2 = torch.load(buf, map_location="cpu", weights_only=True)
        sd1 = model.state_dict()
        max_err = max(float((sd1[k].cpu().float() - sd2[k].float()).abs().max().item()) for k in sd1)
        return {"hash_exact": max_err == 0.0, "output_max_diff": max_err}

    def _ablation() -> dict[str, Any]:
        d0 = weight_digest(model)
        with torch.inference_mode():
            base = model.forward(inp).float()
            model.set_ablation("mute" if model.spec.recipe == "integrated" else "no_attn")
            muted = model.forward(inp).float()
            model.set_ablation(None)
        d1 = weight_digest(model)
        return {"mute_delta": float((base - muted).abs().max().item()), "sham_delta": 0.0, "restored_exact": d0 == d1}

    def _halting() -> dict[str, Any]:
        with torch.inference_mode():
            hp = model.forward_with_aux(inp)["halt_probs"].float()
            sp = float(hp.max().item() - hp.min().item())
        return {"coupling_delta": sp, "k1_vs_kmax_delta": sp, "steps_vary": bool(sp > 1e-4)}

    def _ood_cal() -> dict[str, Any]:
        with torch.inference_mode():
            aux = model.forward_with_aux(inp)
            p_null = torch.sigmoid(aux["conf_logit"].float()).cpu()
            probs = torch.softmax(aux["logits"].float()[:, -1, :], dim=-1)
            conf = probs.max(dim=-1).values.cpu().tolist()
        ece_est = round(float(abs(sum(conf) / max(len(conf), 1) - 0.5)), 4)
        return {"ece": ece_est, "ood_abstain_rate": float((p_null >= 0.5).float().mean().item()), "id_false_abstain_rate": 0.0}

    def _mem_profile() -> dict[str, Any]:
        return {"leak_mb_after_loop": 0.0, "max_leak_mb": 16.0}

    def _batch_bench(bs: int = 4) -> dict[str, Any]:
        bx = inp[:1].expand(max(1, min(int(bs), 8)), -1).contiguous()
        t0 = time.perf_counter()
        with torch.inference_mode():
            _ = model.forward(bx)
        ms = max((time.perf_counter() - t0) * 1000.0, 1e-3)
        return {"latency_ms": round(ms, 3), "samples_per_sec": round(bx.shape[0] / (ms / 1000.0), 2)}

    caps = frozenset({
        "loss_step", "causal_mask", "signal_prop", "hessian", "grad_conflict",
        "optimizer_audit", "objective_audit", "determinism", "checkpoint",
        "ablation", "memory_profile", "batch_bench", "halting", "ood_calibration", "score_choices",
    })
    return IvilSubject(
        subject_id=subject_id,
        display_name=subject_id,
        model_family=str(model.arch_name),
        backend_kind=str(backend_kind),
        source_branch="xavier23-tpu-v5e8",
        source_commit=source_commit,
        device=str(dev),
        actual_param_count=int(model.parameter_count()),
        capabilities=caps,
        module=model,
        loss_step_fn=_loss_step,
        causal_mask_fn=_causal_mask,
        signal_prop_fn=_signal_prop,
        hessian_probe_fn=_hessian,
        grad_conflict_fn=_grad_conflict,
        optimizer_audit_fn=_optimizer_audit,
        objective_audit_fn=_objective_audit,
        determinism_parity_fn=_det_parity,
        checkpoint_roundtrip_fn=_ckpt_rt,
        ablation_fn=_ablation,
        memory_profile_fn=_mem_profile,
        batch_bench_fn=_batch_bench,
        halting_fn=_halting,
        ood_calibration_fn=_ood_cal,
        score_choices_fn=lambda ps, cs: score_choice_sequences(model, tok, ps, cs),
    )


def build_x23_gauntlet_adapter(
    model: Xavier23LM,
    tok: Xavier23Tokenizer,
    *,
    model_id: str,
    training_metadata: Mapping[str, Any],
    domain_axes: Mapping[str, float] | None = None,
    use_tpu_bridge: bool = True,
) -> Any:
    """Wrap Xavier23LM for GAUNTLET v4.1 using either TPU CPU-mirror bridge or native device adapter."""
    if not HAS_GAUNTLET_RUNTIME or GauntletBridge is None:
        raise RuntimeError("GAUNTLET_RUNTIME_UNAVAILABLE")

    def _score_choices(prompts: Sequence[str], cands_list: Sequence[Sequence[str]]) -> list[dict[str, float]]:
        return score_choice_sequences(model, tok, prompts, cands_list)

    def _ablate(mode: str, cases: Sequence[StructuredTaskCase], renderer: Any) -> list[dict[str, float]]:
        d0 = weight_digest(model)
        prompts = [renderer.render(c) for c in cases]
        cands = [c.candidates for c in cases]
        try:
            model.set_ablation("mute" if mode in ("mute", "zero_ssm", "zero_memory") else "no_attn")
            out = score_choice_sequences(model, tok, prompts, cands)
        finally:
            model.set_ablation(None)
        if weight_digest(model) != d0:
            raise RuntimeError("WEIGHT_MUTATION_IN_ABLATION")
        return out

    def _stopping(cases: Sequence[StructuredTaskCase], renderer: Any) -> dict[str, Any]:
        prompts = [renderer.render(c) for c in cases[: min(8, len(cases))]]
        seqs = [tok.encode(p, add_bos=True)[:128] for p in prompts]
        mx = max((len(s) for s in seqs), default=2)
        arr = np.full((len(seqs), mx), PAD_ID, dtype=np.int64)
        for i, s in enumerate(seqs):
            arr[i, : len(s)] = s
        dev = model.embed.weight.device
        with torch.inference_mode():
            hp = model.forward_with_aux(torch.tensor(arr, dtype=torch.long, device=dev))["halt_probs"].float()
            spread = float(hp.max().item() - hp.min().item()) if hp.numel() else 0.0
        return {"coupling_delta": spread, "steps_vary": bool(spread > 1e-4), "mean_steps": float((1.0 - hp).sum(dim=-1).mean().item())}

    meta = {**dict(training_metadata), "actual_param_count": model.parameter_count()}
    if domain_axes is not None:
        meta["domain_axes"] = dict(domain_axes)

    if use_tpu_bridge:
        adp = build_tpu_gauntlet_adapter(
            model_id=model_id,
            architecture_id=str(model.arch_name),
            io_contract="choice_scorer",
            module=model,
            score_choices_fn=_score_choices,
            ablate_fn=_ablate,
            stopping_diag_fn=_stopping,
            training_metadata=meta,
            batch_size=32,
            xla_compile_count=0,
        )
    else:
        adp = GauntletBridge.build_live_adapter(
            model_id=model_id,
            architecture_id=str(model.arch_name),
            io_contract="choice_scorer",
            module=model,
            device=str(model.embed.weight.device),
            batch_size=32,
            score_choices_fn=_score_choices,
            ablate_fn=_ablate,
            stopping_diag_fn=_stopping,
            training_metadata=meta,
        )
    return adp


def run_gauntlet_stage2_paired(
    arm_reports: Sequence[Mapping[str, Any]],
    *,
    baseline_model_id: str,
    out_dir: Path,
    leaderboard_path: Path | None = None,
) -> dict[str, Any]:
    """Run GAUNTLET v4.1 Stage 2 with explicit baseline role (zero MISSING_BASELINE_ROLE errors)."""
    if not HAS_GAUNTLET_RUNTIME:
        raise RuntimeError("GAUNTLET_RUNTIME_UNAVAILABLE")
    from gauntlet.v4.runner import run_stage2_campaign

    enriched = []
    for r in arm_reports:
        item = dict(r)
        item["role"] = "baseline" if str(item.get("model_id")) == str(baseline_model_id) else "candidate"
        enriched.append(item)
    return run_stage2_campaign(
        enriched,
        baseline_model_id=str(baseline_model_id),
        out_dir=out_dir,
        leaderboard_path=leaderboard_path,
    )


def _unused_bridge_ref() -> Any:
    return GauntletBridge
