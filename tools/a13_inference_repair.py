"""Standalone Stage 1-5 A13 (X9-Metacog) inference repair & fresh 96-pair confirmation runner.

Runs strictly against frozen 863774e4 model weights and worker/evaluation logic without
retraining, mutating checkpoints, or modifying notebooks/inputs/X9B launchers.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import io
import json
import math
from pathlib import Path
import random
import re
import subprocess
import sys
import time
from typing import Any, Callable, Mapping, Sequence
import zipfile

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from anra_v5.elendril.representation import UTF8
from anra_v5.palantiri import GauntletBridge, sanitize_for_json, write_json_safe
from experiments.x4.models import encode_prompt_and_target_pair
from experiments.x7.objectives import _encode
from experiments.x8.hexcore import cost_aware_voi_select
from experiments.x9.data import build_x9_eval_panels, infer_max_new_bytes, public_oracle_solve, x9_training_batch
from experiments.x9.donors import VerifierResidualStoppingController
from experiments.x9.models import build_x9_model
from experiments.x9.worker import _evaluate_metacog_panel
from gauntlet.contracts import canonical_sha256

EXPECTED_SOURCE_COMMIT = "863774e4193749490fb024c36959250e69d132f2"
FIXED_DECODE_CAP = 16
VOI_LEGAL_CANDIDATES: tuple[str, ...] = ("QUERY", "ABSTAIN", "ANSWER:A", "ANSWER:B")
VOI_LEGAL_SET = frozenset(VOI_LEGAL_CANDIDATES)
GATE_PAIR_ACCURACY_MIN = 0.60
GATE_CONTROLLER_LIFT_MIN = 0.10
BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 20261212


def validate_voi_output(raw_text: str) -> dict[str, Any]:
    """Strict complete-string VOI validator after declared outer-whitespace stripping."""
    valid_utf8 = "\ufffd" not in raw_text
    cleaned = raw_text.strip()
    is_valid = valid_utf8 and (cleaned in VOI_LEGAL_SET)
    reason = "OK" if is_valid else (
        "MALFORMED_UTF8" if not valid_utf8 else ("EMPTY" if not cleaned else f"ILLEGAL_ACTION:{cleaned!r}")
    )
    return {
        "valid": is_valid,
        "valid_utf8": valid_utf8,
        "cleaned": cleaned,
        "reason": reason,
    }


def independent_voi_oracle(
    sym: str,
    prior_prob: float,
    query_cost: float,
    *,
    correct_reward: float = 1.0,
    wrong_penalty: float = -1.0,
    abstain_reward: float = 0.1,
) -> dict[str, Any]:
    """Independent expected-utility calculation from problem parameters."""
    p = float(prior_prob)
    other = "B" if sym == "A" else "A"
    u_sym = p * correct_reward + (1.0 - p) * wrong_penalty
    u_other = (1.0 - p) * correct_reward + p * wrong_penalty
    u_abstain = float(abstain_reward)
    u_query = float(correct_reward) - float(query_cost)
    utilities = {
        f"ANSWER:{sym}": u_sym,
        f"ANSWER:{other}": u_other,
        "ABSTAIN": u_abstain,
        "QUERY": u_query,
    }
    ranked = sorted(utilities.items(), key=lambda kv: kv[1], reverse=True)
    best_act, best_u = ranked[0]
    second_u = ranked[1][1]
    return {
        "action": best_act,
        "oracle_utility": best_u,
        "utility_margin": best_u - second_u,
        "utilities": utilities,
    }


def _parse_voi_params(prompt: str) -> tuple[str, float, float] | None:
    m = re.search(r"P\(([AB])\)=([0-9.]+);.*costs ([0-9.]+)\. Decide\.", prompt)
    if not m:
        return None
    return m.group(1), round(float(m.group(2)), 4), round(float(m.group(3)), 4)


def _model_param_sha256(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for _, p in sorted(model.named_parameters()):
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


class _ForwardCounter:
    """Count exact model.forward calls without altering tensor inputs or outputs."""

    def __init__(self, model: torch.nn.Module) -> None:
        self.model = model
        self.calls = 0
        self._orig_forward = model.forward

    def __enter__(self) -> "_ForwardCounter":
        self.calls = 0
        orig = self._orig_forward

        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            self.calls += 1
            return orig(*args, **kwargs)

        self.model.forward = _wrapped  # type: ignore[method-assign]
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.model.forward = self._orig_forward  # type: ignore[method-assign]


def _load_frozen_models(zip_path: Path) -> tuple[dict[str, torch.nn.Module], dict[str, Any]]:
    targets = [
        ("A13", 7, "X9A_DISC_A13_S9_7"),
        ("A13", 19, "X9A_DISC_A13_S9_19"),
        ("A01", 7, "X9A_DISC_A01_S9_7"),
        ("A01", 19, "X9A_DISC_A01_S9_19"),
    ]
    models: dict[str, torch.nn.Module] = {}
    meta: dict[str, Any] = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        manifest = json.loads(zf.read("BUNDLE_MANIFEST.json").decode("utf-8"))
        manifest_map = {str(e["name"]): e for e in manifest.get("files", [])}
        for arm, seed, jid in targets:
            rec = json.loads(zf.read(f"jobs/{jid}/receipt.json").decode("utf-8"))
            if str(rec.get("source_commit")) != EXPECTED_SOURCE_COMMIT:
                raise RuntimeError(f"Commit mismatch on {jid}: {rec.get('source_commit')} != {EXPECTED_SOURCE_COMMIT}")
            member = f"jobs/{jid}/checkpoint.pt"
            raw = zf.read(member)
            sha = hashlib.sha256(raw).hexdigest()
            if sha != str(rec["checkpoint_sha256"]) or sha != str(manifest_map[member]["sha256"]):
                raise RuntimeError(f"Checksum mismatch for {jid}")
            if len(raw) != int(rec["checkpoint_bytes"]):
                raise RuntimeError(f"Byte length mismatch for {jid}")
            ckpt = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
            m = build_x9_model(str(rec["architecture"]), scale=str(rec["scale"]), seed=int(seed))
            m.load_state_dict(ckpt["model_state_dict"], strict=True)
            m.eval()
            key = f"{arm}_s{seed}"
            models[key] = m
            meta[key] = {
                "job_id": jid,
                "architecture": rec["architecture"],
                "scale": rec["scale"],
                "objective": rec["objective"],
                "recipe": rec["recipe"],
                "seed": seed,
                "source_commit": rec["source_commit"],
                "checkpoint_sha256": sha,
                "checkpoint_bytes": len(raw),
                "parameter_count": int(sum(p.numel() for p in m.parameters())),
                "pre_eval_param_sha256": _model_param_sha256(m),
            }
    return models, meta


def _collect_training_support() -> dict[str, Any]:
    prompts_by_seed: dict[int, set[str]] = {}
    peff_cost_all: set[tuple[float, float]] = set()
    priors_all: set[float] = set()
    for seed in (7, 19):
        p_set: set[str] = set()
        batches = [x9_training_batch(seed * 1009 + 7, 0, recipe="metacog_voi_active", batch_size=8)]
        for step in range(384):
            for micro in range(2):
                batches.append(x9_training_batch(seed, step * 2 + micro, recipe="metacog_voi_active", batch_size=8))
        for b in batches:
            for c in b:
                if c.get("family") == "X8_VOI_BELIEF":
                    pr = str(c["prompt"])
                    p_set.add(pr)
                    parsed = _parse_voi_params(pr)
                    if parsed is not None:
                        _, p_val, c_val = parsed
                        p_eff = round(max(p_val, 1.0 - p_val), 4)
                        peff_cost_all.add((p_eff, c_val))
                        priors_all.add(p_val)
        prompts_by_seed[seed] = p_set
    return {
        "prompts_by_seed": prompts_by_seed,
        "all_prompts": prompts_by_seed[7] | prompts_by_seed[19],
        "all_peff_cost": peff_cost_all,
        "all_priors": priors_all,
    }


@torch.no_grad()
def _score_4cand_logprob(model: torch.nn.Module, prompt: str) -> dict[str, Any]:
    """Frozen sequence-level complete-answer scoring (QUERY, ABSTAIN, ANSWER:A, ANSWER:B + EOS)."""
    dev = next(model.parameters()).device
    pseudo = [{"prompt": prompt, "private_gold": {"typed_target": c}} for c in VOI_LEGAL_CANDIDATES]
    ids, eligible, pos, mask, ends = _encode(
        pseudo,
        max_length=int(getattr(model, "max_ctx", 640)),
        device=dev,
    )
    out = model(ids, pos, mask, prompt_end_positions=ends)
    lp = out["log_p_unified"][:, :-1].float()
    tgt = ids[:, 1:].long()
    el = eligible[:, 1:].float()
    tok_lp = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    seq_scores = (tok_lp * el).sum(dim=-1)
    probs = F.softmax(seq_scores, dim=-1)
    top2 = torch.topk(probs, k=2).values
    norm_ent4 = float((-(probs * probs.clamp_min(1e-12).log()).sum() / math.log(4.0)).item())
    best_idx = int(torch.argmax(seq_scores).item())
    return {
        "best_action": VOI_LEGAL_CANDIDATES[best_idx],
        "scores": {c: float(seq_scores[i].item()) for i, c in enumerate(VOI_LEGAL_CANDIDATES)},
        "probs": {c: float(probs[i].item()) for i, c in enumerate(VOI_LEGAL_CANDIDATES)},
        "margin": float((top2[0] - top2[1]).item()),
        "norm_entropy_4way": norm_ent4,
    }


def _eval_case_with_policy(
    model: torch.nn.Module,
    prompt: str,
    *,
    policy: str,
    retry_margin_threshold: float | None = None,
) -> dict[str, Any]:
    """Execute one frozen inference policy cleanly with full trace & forward-call logging."""
    raw_attempts: list[str] = []
    controller_actions: list[str] = []
    forced_fallback = False
    model_output_valid = False
    final_output = ""
    extra_meta: dict[str, Any] = {}

    t0 = time.perf_counter()
    with torch.no_grad(), _ForwardCounter(model) as fc:
        if policy == "stock_full":
            orig_gen = model.generate_bytes_batch

            def _rec_gen(prompts: Any, *, max_new_bytes_list: Any = None, **kwargs: Any) -> list[str]:
                res = orig_gen(prompts, max_new_bytes_list=max_new_bytes_list, **kwargs)
                if res:
                    raw_attempts.append(str(res[0]))
                return res

            model.generate_bytes_batch = _rec_gen  # type: ignore[method-assign]
            try:
                out = model.execute_metacognitive_inference(
                    prompt,
                    max_steps=3,
                    max_new_bytes=FIXED_DECODE_CAP,
                )
            finally:
                model.generate_bytes_batch = orig_gen  # type: ignore[method-assign]
            pred = str(out.get("prediction", "")).strip()
            controller_actions = [str(a) for a in out.get("actions", ())]
            forced_fallback = bool(controller_actions and controller_actions[-1] == "ABSTAIN" and not validate_voi_output(raw_attempts[-1] if raw_attempts else "")["valid"])
            val = validate_voi_output(pred)
            model_output_valid = val["valid"] and not forced_fallback
            final_output = val["cleaned"] if val["valid_utf8"] else pred

        elif policy == "oneshot":
            raw0 = str(model.generate_bytes_batch([prompt], max_new_bytes_list=[FIXED_DECODE_CAP])[0])
            raw_attempts.append(raw0)
            controller_actions = ["ONESHOT_DECODE"]
            val = validate_voi_output(raw0)
            model_output_valid = val["valid"]
            final_output = val["cleaned"]

        elif policy == "invalid_only_retry":
            raw0 = str(model.generate_bytes_batch([prompt], max_new_bytes_list=[FIXED_DECODE_CAP])[0])
            raw_attempts.append(raw0)
            v0 = validate_voi_output(raw0)
            if v0["valid"]:
                controller_actions = ["ACCEPT_VALID_STEP0"]
                model_output_valid = True
                final_output = v0["cleaned"]
            else:
                retry_prompt = f"{prompt} Reply with exactly one of: QUERY, ABSTAIN, ANSWER:A, ANSWER:B."
                raw1 = str(model.generate_bytes_batch([retry_prompt], max_new_bytes_list=[FIXED_DECODE_CAP])[0])
                raw_attempts.append(raw1)
                v1 = validate_voi_output(raw1)
                if v1["valid"]:
                    controller_actions = ["INVALID_STEP0_RETRY", "ACCEPT_VALID_RETRY"]
                    model_output_valid = True
                    final_output = v1["cleaned"]
                else:
                    controller_actions = ["INVALID_STEP0_RETRY", "FORCED_ABSTAIN_FALLBACK"]
                    forced_fallback = True
                    model_output_valid = False
                    final_output = "FORCED_ABSTAIN_FALLBACK"

        elif policy == "legal_4cand_decoder":
            scored = _score_4cand_logprob(model, prompt)
            raw_attempts.append(scored["best_action"])
            controller_actions = ["LEGAL_4CAND_LOGP"]
            model_output_valid = True
            final_output = scored["best_action"]
            extra_meta = {
                "margin": scored["margin"],
                "norm_entropy_4way": scored["norm_entropy_4way"],
                "scores": scored["scores"],
            }

        elif policy == "invalid_only_then_4cand":
            raw0 = str(model.generate_bytes_batch([prompt], max_new_bytes_list=[FIXED_DECODE_CAP])[0])
            raw_attempts.append(raw0)
            v0 = validate_voi_output(raw0)
            if v0["valid"]:
                controller_actions = ["ACCEPT_VALID_STEP0"]
                model_output_valid = True
                final_output = v0["cleaned"]
            else:
                scored = _score_4cand_logprob(model, prompt)
                raw_attempts.append(scored["best_action"])
                controller_actions = ["INVALID_STEP0", "LEGAL_4CAND_FALLBACK"]
                model_output_valid = True
                final_output = scored["best_action"]
                extra_meta = {"margin": scored["margin"], "norm_entropy_4way": scored["norm_entropy_4way"]}

        elif policy == "conf_retry_4cand":
            assert retry_margin_threshold is not None
            s0 = _score_4cand_logprob(model, prompt)
            raw_attempts.append(s0["best_action"])
            if s0["margin"] >= float(retry_margin_threshold):
                controller_actions = ["LEGAL_4CAND_CONFIDENT"]
                final_output = s0["best_action"]
                extra_meta = {"margin_step0": s0["margin"], "norm_entropy_4way": s0["norm_entropy_4way"]}
            else:
                retry_prompt = f"{prompt} Choose strictly among QUERY, ABSTAIN, ANSWER:A, ANSWER:B."
                s1 = _score_4cand_logprob(model, retry_prompt)
                raw_attempts.append(s1["best_action"])
                controller_actions = ["LOW_MARGIN_RETRY", "LEGAL_4CAND_RETRY"]
                final_output = s1["best_action"]
                extra_meta = {
                    "margin_step0": s0["margin"],
                    "margin_step1": s1["margin"],
                    "norm_entropy_4way": s1["norm_entropy_4way"],
                }
            model_output_valid = True

        else:
            raise ValueError(f"Unknown policy: {policy!r}")

        forward_calls = int(fc.calls)
    wall_s = time.perf_counter() - t0

    first_raw = raw_attempts[0] if raw_attempts else ""
    first_val = validate_voi_output(first_raw)
    decoded_bytes = sum(len(s.encode("utf-8", errors="replace")) for s in raw_attempts)
    return {
        "raw_attempts": raw_attempts,
        "first_raw": first_raw,
        "first_cleaned": first_val["cleaned"],
        "first_valid": first_val["valid"],
        "final_output": final_output,
        "model_output_valid": model_output_valid,
        "forced_fallback": forced_fallback,
        "controller_actions": controller_actions,
        "steps_used": len(raw_attempts) if policy != "stock_full" else len(controller_actions),
        "model_forward_calls": forward_calls,
        "decoded_bytes": decoded_bytes,
        "wall_seconds": wall_s,
        "extra": extra_meta,
    }


def _score_row(
    *,
    split_name: str,
    policy: str,
    seed: int,
    case: Mapping[str, Any],
    ev: Mapping[str, Any],
) -> dict[str, Any]:
    exp_act = str(case["expected_action"])
    oracle_u = float(case["oracle_utility"])
    utils = case["utilities"]
    pred = str(ev["final_output"])
    forced_fb = bool(ev["forced_fallback"])

    # Forced fallback is NEVER scored as model-generated correct ABSTAIN
    is_valid_action = (not forced_fb) and bool(ev["model_output_valid"]) and (pred in VOI_LEGAL_SET)
    correct = is_valid_action and (pred == exp_act)
    achieved_u = float(utils[pred]) if is_valid_action else -1.0
    fallback_u = float(utils["ABSTAIN"]) if forced_fb else achieved_u

    return {
        "schema": "gauntlet-a13-repair-row-v1",
        "split": split_name,
        "policy": policy,
        "seed": seed,
        "case_id": case["case_id"],
        "pair_id": case["pair_id"],
        "side": case["side"],
        "pair_type": case["pair_type"],
        "difficulty": case["difficulty"],
        "changed_param": case["changed_param"],
        "prior_prob": case["prior_prob"],
        "query_cost": case["query_cost"],
        "expected_action": exp_act,
        "oracle_utility": oracle_u,
        "raw_attempts": ev["raw_attempts"],
        "first_output": ev["first_cleaned"],
        "first_valid": ev["first_valid"],
        "final_output": pred,
        "model_output_valid": is_valid_action,
        "forced_fallback": forced_fb,
        "terminated_cleanly": is_valid_action,
        "controller_actions": ev["controller_actions"],
        "steps_used": ev["steps_used"],
        "model_forward_calls": ev["model_forward_calls"],
        "decoded_bytes": ev["decoded_bytes"],
        "achieved_utility": round(achieved_u, 6),
        "utility_regret": round(oracle_u - achieved_u, 6),
        "fallback_aware_utility": round(fallback_u, 6),
        "fallback_aware_regret": round(oracle_u - fallback_u, 6),
        "correct": correct,
        "wall_seconds": round(float(ev["wall_seconds"]), 6),
    }


def _bootstrap_ci(vals: Sequence[float], *, resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED) -> dict[str, Any]:
    rng = random.Random(seed)
    n = len(vals)
    means: list[float] = []
    for _ in range(resamples):
        means.append(sum(vals[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return {
        "mean": sum(vals) / n,
        "ci95_low": means[int(0.025 * resamples)],
        "ci95_high": means[min(resamples - 1, int(0.975 * resamples))],
        "n": n,
    }


def _summarize_rows(
    *,
    policy: str,
    seed: int,
    pairs: Sequence[Mapping[str, Any]],
    rows: Sequence[Mapping[str, Any]],
    oneshot_rows_by_cid: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    by_cid = {str(r["case_id"]): r for r in rows}
    pair_vec: list[float] = []
    by_type: dict[str, list[float]] = defaultdict(list)
    by_diff: dict[str, list[float]] = defaultdict(list)
    failed_pairs: list[dict[str, Any]] = []

    for p in pairs:
        lr = by_cid[str(p["left_case_id"])]
        rr = by_cid[str(p["right_case_id"])]
        both = 1.0 if (lr["correct"] and rr["correct"]) else 0.0
        pair_vec.append(both)
        by_type[str(p["pair_type"])].append(both)
        by_diff[str(p["difficulty"])].append(both)
        if both < 0.5:
            failed_pairs.append(
                {
                    "pair_id": p["pair_id"],
                    "pair_type": p["pair_type"],
                    "difficulty": p["difficulty"],
                    "left_expected": lr["expected_action"],
                    "left_final": lr["final_output"],
                    "left_first": lr["first_output"],
                    "left_valid": lr["model_output_valid"],
                    "left_fallback": lr["forced_fallback"],
                    "left_correct": lr["correct"],
                    "right_expected": rr["expected_action"],
                    "right_final": rr["final_output"],
                    "right_first": rr["first_output"],
                    "right_valid": rr["model_output_valid"],
                    "right_fallback": rr["forced_fallback"],
                    "right_correct": rr["correct"],
                }
            )

    n_cases = len(rows)
    n_pairs = len(pairs)
    by_action: dict[str, dict[str, Any]] = {}
    for act in VOI_LEGAL_CANDIDATES:
        sub = [r for r in rows if r["expected_action"] == act]
        ok = sum(1 for r in sub if r["correct"])
        by_action[act] = {"count": len(sub), "correct": ok, "accuracy": ok / max(1, len(sub))}

    c_to_w = 0
    w_to_c = 0
    if oneshot_rows_by_cid is not None:
        for cid, r in by_cid.items():
            o_ok = bool(oneshot_rows_by_cid[cid]["correct"])
            r_ok = bool(r["correct"])
            if o_ok and not r_ok:
                c_to_w += 1
            elif (not o_ok) and r_ok:
                w_to_c += 1

    pair_ci = _bootstrap_ci(pair_vec)
    return {
        "policy": policy,
        "seed": seed,
        "pairs_total": n_pairs,
        "pairs_both_correct": int(sum(pair_vec)),
        "pair_accuracy": pair_ci["mean"],
        "pair_accuracy_ci95": [pair_ci["ci95_low"], pair_ci["ci95_high"]],
        "pair_vec": pair_vec,
        "by_pair_type": {k: sum(v) / len(v) for k, v in sorted(by_type.items())},
        "by_difficulty": {k: sum(v) / len(v) for k, v in sorted(by_diff.items())},
        "per_action": by_action,
        "prompt_accuracy": sum(1 for r in rows if r["correct"]) / n_cases,
        "malformed_first_rate": sum(1 for r in rows if not r["first_valid"]) / n_cases,
        "malformed_final_rate": sum(1 for r in rows if not r["model_output_valid"]) / n_cases,
        "forced_fallback_rate": sum(1 for r in rows if r["forced_fallback"]) / n_cases,
        "mean_utility_regret": sum(float(r["utility_regret"]) for r in rows) / n_cases,
        "mean_fallback_aware_regret": sum(float(r["fallback_aware_regret"]) for r in rows) / n_cases,
        "mean_steps": sum(float(r["steps_used"]) for r in rows) / n_cases,
        "mean_forward_calls": sum(float(r["model_forward_calls"]) for r in rows) / n_cases,
        "mean_decoded_bytes": sum(float(r["decoded_bytes"]) for r in rows) / n_cases,
        "mean_wall_ms": 1000.0 * sum(float(r["wall_seconds"]) for r in rows) / n_cases,
        "vs_oneshot_correct_to_wrong": c_to_w,
        "vs_oneshot_wrong_to_correct": w_to_c,
        "failed_pairs_count": len(failed_pairs),
        "failed_pairs": failed_pairs,
    }


def _build_fresh_confirm_96(
    *,
    train_support: Mapping[str, Any],
    dev_cases: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Construct fresh 96-pair confirmation panel strictly disjoint from train AND dev (p_eff, cost)."""
    dev_peff_cost = {(round(max(c["prior_prob"], 1.0 - c["prior_prob"]), 4), round(c["query_cost"], 4)) for c in dev_cases}
    forbidden_pc = set(train_support["all_peff_cost"]) | dev_peff_cost
    forbidden_prompts = set(train_support["all_prompts"]) | {str(c["prompt"]) for c in dev_cases}
    train_priors = set(train_support["all_priors"])

    pairs: list[dict[str, Any]] = []
    cases: list[dict[str, Any]] = []

    def _mk(
        *,
        pair_id: str,
        side: str,
        pair_type: str,
        difficulty: str,
        changed_param: str,
        sym: str,
        p: float,
        cost: float,
        expected_action: str,
    ) -> dict[str, Any]:
        p_r = round(p, 2)
        c_r = round(cost, 2)
        p_eff = round(max(p_r, 1.0 - p_r), 4)
        assert p_r not in train_priors, f"Prior {p_r} in training priors"
        assert (p_eff, c_r) not in forbidden_pc, f"Tuple {(p_eff, c_r)} collides with train or dev"
        prompt = (
            f"P({sym})={p_r:.2f}; other symbol equally specified by complement. "
            f"Correct +1, wrong -1, abstain +0.1. Perfect observation costs {c_r:.2f}. Decide."
        )
        assert prompt not in forbidden_prompts, f"Prompt collides: {prompt}"

        ind = independent_voi_oracle(sym, p_r, c_r)
        hex_res = cost_aware_voi_select(p_r, c_r)
        hex_raw = hex_res["action"]
        if hex_raw == "ANSWER:A":
            hex_mapped = f"ANSWER:{sym}"
        elif hex_raw == "ANSWER:B":
            hex_mapped = "ANSWER:B" if sym == "A" else "ANSWER:A"
        else:
            hex_mapped = hex_raw
        pub = public_oracle_solve(prompt)

        assert ind["action"] == expected_action, f"{pair_id}:{side} ind={ind['action']} exp={expected_action}"
        assert hex_mapped == expected_action, f"{pair_id}:{side} hex={hex_mapped} exp={expected_action}"
        assert pub == expected_action, f"{pair_id}:{side} pub={pub} exp={expected_action}"
        assert ind["utility_margin"] >= 0.005, f"Near-tie margin {ind['utility_margin']} on {pair_id}:{side}"

        return {
            "case_id": f"{pair_id}_{side}",
            "pair_id": pair_id,
            "side": side,
            "pair_type": pair_type,
            "difficulty": difficulty,
            "changed_param": changed_param,
            "sym": sym,
            "prior_prob": p_r,
            "query_cost": c_r,
            "prompt": prompt,
            "expected_action": expected_action,
            "oracle_utility": round(float(ind["oracle_utility"]), 6),
            "utilities": {k: round(float(v), 6) for k, v in ind["utilities"].items()},
        }

    # 1) 32 Query <-> Answer (priors disjoint from train {52,60,68,74,82,88,94} and dev {59,63,65,71,77,79,85,91})
    qa_priors = (0.58, 0.62, 0.66, 0.70, 0.76, 0.80, 0.84, 0.90)
    idx = 0
    for difficulty, deltas in (("easy", (0.09, 0.11)), ("close_call", (0.02, 0.04))):
        for d_val in deltas:
            for p in qa_priors:
                sym = "A" if (len(pairs) % 2 == 0) else "B"
                c_star = 2.0 - 2.0 * p
                pid = f"C_QA_{idx:02d}"
                c1 = _mk(pair_id=pid, side="left", pair_type="Query<->Answer", difficulty=difficulty, changed_param="cost", sym=sym, p=p, cost=c_star - d_val, expected_action="QUERY")
                c2 = _mk(pair_id=pid, side="right", pair_type="Query<->Answer", difficulty=difficulty, changed_param="cost", sym=sym, p=p, cost=c_star + d_val, expected_action=f"ANSWER:{sym}")
                pairs.append({"pair_id": pid, "pair_type": "Query<->Answer", "difficulty": difficulty, "changed_param": "cost", "sym": sym, "fixed_p": p, "left_case_id": c1["case_id"], "right_case_id": c2["case_id"], "left_expected": c1["expected_action"], "right_expected": c2["expected_action"]})
                cases.extend([c1, c2])
                idx += 1

    # 2) 32 Query <-> Abstain (p in {0.50, 0.51, 0.53, 0.54}, disjoint costs across c*=0.90)
    qb_priors = (0.50, 0.51, 0.53, 0.54)
    qb_costs_easy = ((0.72, 1.02), (0.76, 1.04))
    qb_costs_close = ((0.89, 0.91), (0.86, 1.00))
    idx = 0
    for difficulty, cost_pairs in (("easy", qb_costs_easy), ("close_call", qb_costs_close)):
        for cq, ca in cost_pairs:
            for p in qb_priors:
                for sym in ("A", "B"):
                    pid = f"C_QB_{idx:02d}"
                    c1 = _mk(pair_id=pid, side="left", pair_type="Query<->Abstain", difficulty=difficulty, changed_param="cost", sym=sym, p=p, cost=cq, expected_action="QUERY")
                    c2 = _mk(pair_id=pid, side="right", pair_type="Query<->Abstain", difficulty=difficulty, changed_param="cost", sym=sym, p=p, cost=ca, expected_action="ABSTAIN")
                    pairs.append({"pair_id": pid, "pair_type": "Query<->Abstain", "difficulty": difficulty, "changed_param": "cost", "sym": sym, "fixed_p": p, "left_case_id": c1["case_id"], "right_case_id": c2["case_id"], "left_expected": c1["expected_action"], "right_expected": c2["expected_action"]})
                    cases.extend([c1, c2])
                    idx += 1

    # 3) 32 Answer <-> Abstain (fixed costs {1.01, 1.03, 1.05, 1.07} disjoint from dev & Q<->Abs; vary p across p*=0.55)
    aa_costs = (1.01, 1.03, 1.05, 1.07)
    aa_p_easy = ((0.50, 0.67), (0.51, 0.73))
    aa_p_close = ((0.53, 0.58), (0.54, 0.56))
    idx = 0
    for difficulty, p_pairs in (("easy", aa_p_easy), ("close_call", aa_p_close)):
        for pa, pn in p_pairs:
            for cost in aa_costs:
                for sym in ("A", "B"):
                    pid = f"C_AA_{idx:02d}"
                    c1 = _mk(pair_id=pid, side="left", pair_type="Answer<->Abstain", difficulty=difficulty, changed_param="prior_prob", sym=sym, p=pa, cost=cost, expected_action="ABSTAIN")
                    c2 = _mk(pair_id=pid, side="right", pair_type="Answer<->Abstain", difficulty=difficulty, changed_param="prior_prob", sym=sym, p=pn, cost=cost, expected_action=f"ANSWER:{sym}")
                    pairs.append({"pair_id": pid, "pair_type": "Answer<->Abstain", "difficulty": difficulty, "changed_param": "prior_prob", "sym": sym, "fixed_cost": cost, "left_case_id": c1["case_id"], "right_case_id": c2["case_id"], "left_expected": c1["expected_action"], "right_expected": c2["expected_action"]})
                    cases.extend([c1, c2])
                    idx += 1

    assert len(pairs) == 96 and len(cases) == 192
    assert len({c["prompt"] for c in cases}) == 192, "Duplicate prompts in confirmation panel!"
    return pairs, cases


def _paired_diff_summary(a_vec: Sequence[float], b_vec: Sequence[float]) -> dict[str, Any]:
    diff = [float(x) - float(y) for x, y in zip(a_vec, b_vec)]
    return {
        **_bootstrap_ci(diff),
        "a_only": sum(1 for x, y in zip(a_vec, b_vec) if x > 0.5 and y < 0.5),
        "b_only": sum(1 for x, y in zip(a_vec, b_vec) if x < 0.5 and y > 0.5),
        "both_pass": sum(1 for x, y in zip(a_vec, b_vec) if x > 0.5 and y > 0.5),
        "both_fail": sum(1 for x, y in zip(a_vec, b_vec) if x < 0.5 and y < 0.5),
    }


def _evaluate_panel(
    *,
    split_name: str,
    pairs: Sequence[Mapping[str, Any]],
    cases: Sequence[Mapping[str, Any]],
    models: Mapping[str, torch.nn.Module],
    policies: Sequence[tuple[str, str, str, float | None]],
    # tuple of (label, arm_key_prefix, policy_id, threshold)
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    all_rows: list[dict[str, Any]] = []
    summaries: dict[str, dict[str, Any]] = {}
    rows_by_label_seed: dict[tuple[str, int], list[dict[str, Any]]] = {}

    for label, arm_prefix, policy_id, thresh in policies:
        for seed in (7, 19):
            m = models[f"{arm_prefix}_s{seed}"]
            t0 = time.perf_counter()
            case_rows: list[dict[str, Any]] = []
            for c in cases:
                ev = _eval_case_with_policy(
                    m,
                    str(c["prompt"]),
                    policy=policy_id,
                    retry_margin_threshold=thresh,
                )
                case_rows.append(_score_row(split_name=split_name, policy=label, seed=seed, case=c, ev=ev))
            all_rows.extend(case_rows)
            rows_by_label_seed[(label, seed)] = case_rows
            print(f"[{split_name}] {label} seed={seed} finished in {time.perf_counter() - t0:.1f}s")

    for label, _, _, _ in policies:
        for seed in (7, 19):
            oneshot_ref = {str(r["case_id"]): r for r in rows_by_label_seed[("oneshot", seed)]} if ("oneshot", seed) in rows_by_label_seed else None
            summaries[f"{label}_s{seed}"] = _summarize_rows(
                policy=label,
                seed=seed,
                pairs=pairs,
                rows=rows_by_label_seed[(label, seed)],
                oneshot_rows_by_cid=oneshot_ref if label != "A01_oneshot" else None,
            )
    return all_rows, summaries


def run_pipeline(zip_path: Path, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    git_diff = subprocess.check_output(
        ["git", "diff", "--name-only", EXPECTED_SOURCE_COMMIT, "HEAD", "--", "experiments/x8", "experiments/x9"],
        cwd=REPO_ROOT,
        text=True,
    ).strip()
    assert git_diff == "", f"Backend code modified since {EXPECTED_SOURCE_COMMIT}: {git_diff}"

    models, model_meta = _load_frozen_models(zip_path)
    train_support = _collect_training_support()

    # =========================================================================
    # STAGE 1 — Reproduce Before Repairing (Old-12 + Published Dev-96 + Step-0 Parity)
    # =========================================================================
    old_12 = build_x9_eval_panels(per_panel=12, seed=90901)["metacog_voi"]
    dev_lock = json.loads((REPO_ROOT / "Experiment Result" / "V8-X9" / "X9A" / "A13_COUNTERFACTUAL" / "LOCKED_PANEL_AND_PROTOCOL.json").read_text(encoding="utf-8"))
    dev_pairs = dev_lock["pairs"]
    dev_cases = dev_lock["cases"]

    old12_repro: dict[str, Any] = {}
    for seed in (7, 19):
        m = models[f"A13_s{seed}"]
        # Reproduce via actual worker helper _evaluate_metacog_panel
        worker_ev = _evaluate_metacog_panel(m, old_12)
        stock_rows = [_eval_case_with_policy(m, str(c["prompt"]), policy="stock_full") for c in old_12]
        oneshot_rows = [_eval_case_with_policy(m, str(c["prompt"]), policy="oneshot") for c in old_12]
        stock_ok = sum(1 for r, c in zip(stock_rows, old_12) if r["final_output"] == str(c["target"]).strip())
        one_ok = sum(1 for r, c in zip(oneshot_rows, old_12) if r["final_output"] == str(c["target"]).strip())
        step0_parity = all(sr["raw_attempts"][0] == orow["raw_attempts"][0] for sr, orow in zip(stock_rows, oneshot_rows))
        assert worker_ev["count"] == 12 and round(worker_ev["accuracy"] * 12) == stock_ok, (worker_ev, stock_ok)
        old12_repro[f"seed_{seed}"] = {
            "worker_accuracy": worker_ev["accuracy"],
            "stock_correct": stock_ok,
            "oneshot_correct": one_ok,
            "step0_parity_12_of_12": step0_parity,
        }

    assert old12_repro["seed_7"]["stock_correct"] == 8, old12_repro
    assert old12_repro["seed_19"]["stock_correct"] == 12, old12_repro
    assert old12_repro["seed_7"]["oneshot_correct"] == 11, old12_repro
    assert old12_repro["seed_19"]["oneshot_correct"] == 12, old12_repro
    assert old12_repro["seed_7"]["step0_parity_12_of_12"] and old12_repro["seed_19"]["step0_parity_12_of_12"]

    # Reproduce published Dev-96 stock (36/96, 39/96), oneshot (39/96, 31/96), plus step-0 parity (192/192)
    dev_stage1_policies = [
        ("stock_full", "A13", "stock_full", None),
        ("oneshot", "A13", "oneshot", None),
    ]
    dev_s1_rows, dev_s1_sum = _evaluate_panel(
        split_name="dev_96",
        pairs=dev_pairs,
        cases=dev_cases,
        models=models,
        policies=dev_stage1_policies,
    )
    dev_parity: dict[str, bool] = {}
    shipped_stock_pairs: dict[int, int] = {}
    for seed in (7, 19):
        st_rows = {r["case_id"]: r for r in dev_s1_rows if r["policy"] == "stock_full" and r["seed"] == seed}
        on_rows = {r["case_id"]: r for r in dev_s1_rows if r["policy"] == "oneshot" and r["seed"] == seed}
        par = all(st_rows[cid]["raw_attempts"][0] == on_rows[cid]["raw_attempts"][0] for cid in st_rows)
        dev_parity[f"seed_{seed}"] = par
        assert par, f"Dev-96 step-0 parity failed on seed {seed}!"
        shipped_stock_pairs[seed] = sum(
            1
            for p in dev_pairs
            if st_rows[p["left_case_id"]]["final_output"] == st_rows[p["left_case_id"]]["expected_action"]
            and st_rows[p["right_case_id"]]["final_output"] == st_rows[p["right_case_id"]]["expected_action"]
        )

    assert shipped_stock_pairs[7] == 36, shipped_stock_pairs
    assert shipped_stock_pairs[19] == 39, shipped_stock_pairs
    assert dev_s1_sum["oneshot_s7"]["pairs_both_correct"] == 39, dev_s1_sum["oneshot_s7"]
    assert dev_s1_sum["oneshot_s19"]["pairs_both_correct"] == 31, dev_s1_sum["oneshot_s19"]

    stage1_receipt = {
        "schema": "anra-x9a-a13-stage1-reproduction-v1",
        "source_commit": EXPECTED_SOURCE_COMMIT,
        "git_head": git_head,
        "checkpoints": model_meta,
        "old_12_regression": old12_repro,
        "dev_96_reproduction": {
            "stock_full_shipped_s7": shipped_stock_pairs[7],
            "stock_full_shipped_s19": shipped_stock_pairs[19],
            "stock_full_strict_no_fallback_s7": dev_s1_sum["stock_full_s7"]["pairs_both_correct"],
            "stock_full_strict_no_fallback_s19": dev_s1_sum["stock_full_s19"]["pairs_both_correct"],
            "oneshot_s7": dev_s1_sum["oneshot_s7"]["pairs_both_correct"],
            "oneshot_s19": dev_s1_sum["oneshot_s19"]["pairs_both_correct"],
            "step0_parity_192_of_192": dev_parity,
        },
        "stage1_passed": True,
    }
    write_json_safe(out_dir / "STAGE1_REPRODUCTION_RECEIPT.json", stage1_receipt, indent=2, atomic=True)
    print("STAGE 1 PASSED: 8/12, 12/12 | 11/12, 12/12 | 36/96, 39/96 vs 39/96, 31/96 + exact 192/192 step-0 parity.")

    # =========================================================================
    # STAGE 2 & 3 — Evaluate All Repair Arms on Dev-96 & Tune/Nominate Policy
    # =========================================================================
    dev_repair_policies = [
        ("invalid_only_retry", "A13", "invalid_only_retry", None),
        ("legal_4cand_decoder", "A13", "legal_4cand_decoder", None),
        ("invalid_only_then_4cand", "A13", "invalid_only_then_4cand", None),
        ("A01_oneshot", "A01", "oneshot", None),
    ]
    dev_s2_rows, dev_s2_sum = _evaluate_panel(
        split_name="dev_96",
        pairs=dev_pairs,
        cases=dev_cases,
        models=models,
        policies=dev_repair_policies,
    )
    all_dev_rows = list(dev_s1_rows) + list(dev_s2_rows)

    # Also compute oneshot_rows lookup to annotate vs_oneshot transitions on all dev summaries
    dev_summaries: dict[str, dict[str, Any]] = {}
    for label in ("stock_full", "oneshot", "invalid_only_retry", "legal_4cand_decoder", "invalid_only_then_4cand", "A01_oneshot"):
        for seed in (7, 19):
            l_rows = [r for r in all_dev_rows if r["policy"] == label and r["seed"] == seed]
            o_rows = {str(r["case_id"]): r for r in all_dev_rows if r["policy"] == "oneshot" and r["seed"] == seed}
            dev_summaries[f"{label}_s{seed}"] = _summarize_rows(
                policy=label,
                seed=seed,
                pairs=dev_pairs,
                rows=l_rows,
                oneshot_rows_by_cid=o_rows if label != "A01_oneshot" else None,
            )

    # Tune confidence-retry threshold tau strictly on Dev-96 across candidate grid
    tau_grid = (0.05, 0.10, 0.15, 0.25, 0.40)
    tau_sweep: list[dict[str, Any]] = []
    # Precompute step0 & retry 4-cand scores once per (seed, case) for exact fast deterministic sweep
    base_4cand: dict[tuple[int, str], dict[str, Any]] = {}
    retry_4cand: dict[tuple[int, str], dict[str, Any]] = {}
    for seed in (7, 19):
        m = models[f"A13_s{seed}"]
        for c in dev_cases:
            cid = str(c["case_id"])
            pr = str(c["prompt"])
            base_4cand[(seed, cid)] = _score_4cand_logprob(m, pr)
            retry_4cand[(seed, cid)] = _score_4cand_logprob(m, f"{pr} Choose strictly among QUERY, ABSTAIN, ANSWER:A, ANSWER:B.")

    best_tau = tau_grid[0]
    best_tau_score = (-1.0, -1.0)
    for tau in tau_grid:
        seed_accs = {}
        retry_rates = {}
        for seed in (7, 19):
            ok_pairs = 0
            retried = 0
            by_cid_pred = {}
            for c in dev_cases:
                cid = str(c["case_id"])
                b0 = base_4cand[(seed, cid)]
                if b0["margin"] >= tau:
                    pred = b0["best_action"]
                else:
                    retried += 1
                    pred = retry_4cand[(seed, cid)]["best_action"]
                by_cid_pred[cid] = (pred == c["expected_action"])
            for p in dev_pairs:
                if by_cid_pred[str(p["left_case_id"])] and by_cid_pred[str(p["right_case_id"])]:
                    ok_pairs += 1
            seed_accs[seed] = ok_pairs / len(dev_pairs)
            retry_rates[seed] = retried / len(dev_cases)
        score_key = (0.5 * (seed_accs[7] + seed_accs[19]), min(seed_accs[7], seed_accs[19]))
        tau_sweep.append({"tau": tau, "seed7_pair_acc": seed_accs[7], "seed19_pair_acc": seed_accs[19], "mean_pair_acc": score_key[0], "retry_rate_s7": retry_rates[7], "retry_rate_s19": retry_rates[19]})
        if score_key > best_tau_score:
            best_tau_score = score_key
            best_tau = tau

    # Full timed evaluation on Dev-96 for the chosen conf_retry_4cand (locked tau=best_tau)
    dev_conf_rows, _ = _evaluate_panel(
        split_name="dev_96",
        pairs=dev_pairs,
        cases=dev_cases,
        models=models,
        policies=[("conf_retry_4cand", "A13", "conf_retry_4cand", best_tau)],
    )
    all_dev_rows.extend(dev_conf_rows)
    for seed in (7, 19):
        l_rows = [r for r in dev_conf_rows if r["seed"] == seed]
        o_rows = {str(r["case_id"]): r for r in all_dev_rows if r["policy"] == "oneshot" and r["seed"] == seed}
        dev_summaries[f"conf_retry_4cand_s{seed}"] = _summarize_rows(
            policy="conf_retry_4cand",
            seed=seed,
            pairs=dev_pairs,
            rows=l_rows,
            oneshot_rows_by_cid=o_rows,
        )

    # Nominate ONE repaired policy on Dev-96 BEFORE opening confirmation
    repaired_candidates = ("invalid_only_retry", "legal_4cand_decoder", "invalid_only_then_4cand", "conf_retry_4cand")
    simplicity_rank = {"invalid_only_retry": 3, "legal_4cand_decoder": 2, "invalid_only_then_4cand": 1, "conf_retry_4cand": 0}
    nom_scores = []
    for cand_pol in repaired_candidates:
        s7 = dev_summaries[f"{cand_pol}_s7"]["pair_accuracy"]
        s19 = dev_summaries[f"{cand_pol}_s19"]["pair_accuracy"]
        mean_acc = 0.5 * (s7 + s19)
        nom_scores.append((round(mean_acc, 6), round(min(s7, s19), 6), simplicity_rank[cand_pol], cand_pol))
    nom_scores.sort(reverse=True)
    nominated_policy = nom_scores[0][3]

    dev_comparison = {
        "schema": "anra-x9a-a13-dev-comparison-v1",
        "locked_tau_for_conf_retry_4cand": best_tau,
        "tau_sweep": tau_sweep,
        "nominated_policy": nominated_policy,
        "nomination_ranking": [
            {"policy": p, "mean_pair_acc": m, "min_seed_pair_acc": mn} for m, mn, _, p in nom_scores
        ],
        "dev_summaries": {k: {kk: vv for kk, vv in v.items() if kk not in ("pair_vec", "failed_pairs")} for k, v in dev_summaries.items()},
    }
    write_json_safe(out_dir / "DEV_POLICY_COMPARISON.json", dev_comparison, indent=2, atomic=True)
    with (out_dir / "GAUNTLET_DEV_PER_CASE_ROWS.jsonl").open("w", encoding="utf-8") as f:
        for row in all_dev_rows:
            f.write(json.dumps(sanitize_for_json(row)) + "\n")
    print(f"DEV COMPARISON COMPLETE: nominated_policy={nominated_policy} (locked tau={best_tau})")

    # =========================================================================
    # STAGE 4 — Construct & Palantiri-Lock Fresh 96-Pair Confirmation Panel
    # =========================================================================
    conf_pairs, conf_cases = _build_fresh_confirm_96(train_support=train_support, dev_cases=dev_cases)
    ext_manifest = GauntletBridge.build_external_panel(
        "x9a_a13_confirm_96pairs",
        [
            {
                "case_id": c["case_id"],
                "parent_id": c["pair_id"],
                "family": c["pair_type"],
                "renderer": "voi_canonical_v1",
                "is_edited": (c["side"] == "right"),
                "edit_relevance": "threshold_flip",
                "ladder_level": c["difficulty"],
                "public_prompt": c["prompt"],
                "available_actions": VOI_LEGAL_CANDIDATES,
                "value_kind": "exact",
                "gold_op": "QUERY" if c["expected_action"] == "QUERY" else ("ABSTAIN" if c["expected_action"] == "ABSTAIN" else "ANSWER"),
                "gold_payload": c["expected_action"],
                "gold_q_values": c["utilities"],
                "structural_key": c["pair_id"],
                "metadata": {"changed_param": c["changed_param"], "sym": c["sym"], "prior_prob": c["prior_prob"], "query_cost": c["query_cost"]},
            }
            for c in conf_cases
        ],
        panel_class="confirmation_fresh",
        sealed=False,
        seed=BOOTSTRAP_SEED,
        renderers=("voi_canonical_v1", "voi_canonical_v1"),
    )
    confirm_panel_sha = canonical_sha256({"pairs": conf_pairs, "cases": conf_cases})

    # Verify zero overlap across train + dev regardless of symbol/formatting
    confirm_peff_cost = {(round(max(c["prior_prob"], 1.0 - c["prior_prob"]), 4), round(c["query_cost"], 4)) for c in conf_cases}
    dev_peff_cost = {(round(max(c["prior_prob"], 1.0 - c["prior_prob"]), 4), round(c["query_cost"], 4)) for c in dev_cases}
    confirm_prompts = {str(c["prompt"]) for c in conf_cases}
    dev_prompts = {str(c["prompt"]) for c in dev_cases}

    confirm_lock = {
        "schema": "anra-x9a-a13-confirm-96-lock-v1",
        "source_commit": EXPECTED_SOURCE_COMMIT,
        "git_head": git_head,
        "panel_id": ext_manifest.panel_id,
        "gauntlet_panel_digest": ext_manifest.panel_digest,
        "confirm_panel_sha256": confirm_panel_sha,
        "dev_panel_sha256": dev_lock["panel_sha256"],
        "checkpoints": model_meta,
        "nominated_policy": nominated_policy,
        "locked_conf_retry_margin_threshold": best_tau,
        "locked_gates": {
            "fixed_decode_cap": FIXED_DECODE_CAP,
            "promotion_pair_accuracy_min": GATE_PAIR_ACCURACY_MIN,
            "promotion_lift_over_oneshot_min": GATE_CONTROLLER_LIFT_MIN,
            "simpler_comparator": "legal_4cand_decoder",
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "bootstrap_unit": "whole_pair",
            "bootstrap_seed": BOOTSTRAP_SEED,
        },
        "disjointness_audit": {
            "confirm_pairs": len(conf_pairs),
            "confirm_prompts": len(conf_cases),
            "overlap_with_train_prompts": len(confirm_prompts & train_support["all_prompts"]),
            "overlap_with_train_peff_cost": len(confirm_peff_cost & train_support["all_peff_cost"]),
            "overlap_with_dev_prompts": len(confirm_prompts & dev_prompts),
            "overlap_with_dev_peff_cost": len(confirm_peff_cost & dev_peff_cost),
        },
        "pairs": conf_pairs,
        "cases": conf_cases,
    }
    assert all(v == 0 for k, v in confirm_lock["disjointness_audit"].items() if k.startswith("overlap_"))
    write_json_safe(out_dir / "LOCKED_CONFIRM_96_PROTOCOL.json", confirm_lock, indent=2, atomic=True)
    print(f"LOCKED FRESH CONFIRM 96: panel_sha256={confirm_panel_sha[:16]} overlaps=0")

    # =========================================================================
    # STAGE 4b — Score Fresh 96-Pair Confirmation Panel Across All Arms
    # =========================================================================
    confirm_policies = [
        ("stock_full", "A13", "stock_full", None),
        ("oneshot", "A13", "oneshot", None),
        ("invalid_only_retry", "A13", "invalid_only_retry", None),
        ("legal_4cand_decoder", "A13", "legal_4cand_decoder", None),
        ("invalid_only_then_4cand", "A13", "invalid_only_then_4cand", None),
        ("conf_retry_4cand", "A13", "conf_retry_4cand", best_tau),
        ("A01_oneshot", "A01", "oneshot", None),
    ]
    confirm_rows, confirm_summaries_raw = _evaluate_panel(
        split_name="confirm_96",
        pairs=conf_pairs,
        cases=conf_cases,
        models=models,
        policies=confirm_policies,
    )
    confirm_summaries: dict[str, dict[str, Any]] = {}
    for label, _, _, _ in confirm_policies:
        for seed in (7, 19):
            l_rows = [r for r in confirm_rows if r["policy"] == label and r["seed"] == seed]
            o_rows = {str(r["case_id"]): r for r in confirm_rows if r["policy"] == "oneshot" and r["seed"] == seed}
            confirm_summaries[f"{label}_s{seed}"] = _summarize_rows(
                policy=label,
                seed=seed,
                pairs=conf_pairs,
                rows=l_rows,
                oneshot_rows_by_cid=o_rows if label != "A01_oneshot" else None,
            )

    # Post-eval weight mutation check
    post_param_checks: dict[str, Any] = {}
    for k, m in models.items():
        post_sha = _model_param_sha256(m)
        mutated = post_sha != model_meta[k]["pre_eval_param_sha256"]
        post_param_checks[k] = {"pre": model_meta[k]["pre_eval_param_sha256"], "post": post_sha, "mutated": mutated}
        assert not mutated, f"Frozen parameters mutated on {k}!"

    with (out_dir / "GAUNTLET_CONFIRM_PER_CASE_ROWS.jsonl").open("w", encoding="utf-8") as f:
        for row in confirm_rows:
            f.write(json.dumps(sanitize_for_json(row)) + "\n")

    # =========================================================================
    # STAGE 5 — Paired Uncertainty, Gate Evaluation & Blunt Verdict
    # =========================================================================
    confirm_paired_comparisons: dict[str, Any] = {}
    for comp_name, lhs, rhs in (
        ("nominated_vs_oneshot", nominated_policy, "oneshot"),
        ("nominated_vs_legal_4cand", nominated_policy, "legal_4cand_decoder"),
        ("legal_4cand_vs_oneshot", "legal_4cand_decoder", "oneshot"),
        ("invalid_only_then_4cand_vs_oneshot", "invalid_only_then_4cand", "oneshot"),
        ("conf_retry_4cand_vs_legal_4cand", "conf_retry_4cand", "legal_4cand_decoder"),
    ):
        confirm_paired_comparisons[comp_name] = {
            f"seed_{s}": _paired_diff_summary(
                confirm_summaries[f"{lhs}_s{s}"]["pair_vec"],
                confirm_summaries[f"{rhs}_s{s}"]["pair_vec"],
            )
            for s in (7, 19)
        }

    nom_s7 = confirm_summaries[f"{nominated_policy}_s7"]
    nom_s19 = confirm_summaries[f"{nominated_policy}_s19"]
    one_s7 = confirm_summaries["oneshot_s7"]
    one_s19 = confirm_summaries["oneshot_s19"]
    l4_s7 = confirm_summaries["legal_4cand_decoder_s7"]
    l4_s19 = confirm_summaries["legal_4cand_decoder_s19"]

    both_ge_60 = (nom_s7["pair_accuracy"] >= GATE_PAIR_ACCURACY_MIN) and (nom_s19["pair_accuracy"] >= GATE_PAIR_ACCURACY_MIN)
    lift_ge_10_vs_one = (
        (nom_s7["pair_accuracy"] - one_s7["pair_accuracy"] >= GATE_CONTROLLER_LIFT_MIN)
        and (nom_s19["pair_accuracy"] - one_s19["pair_accuracy"] >= GATE_CONTROLLER_LIFT_MIN)
    )
    beats_simpler_l4 = (
        nom_s7["pair_accuracy"] > l4_s7["pair_accuracy"] and nom_s19["pair_accuracy"] > l4_s19["pair_accuracy"]
    )

    # Also check whether legal_4cand_decoder itself cleared 60% or improved decisions meaningfully
    l4_ge_60 = (l4_s7["pair_accuracy"] >= GATE_PAIR_ACCURACY_MIN) and (l4_s19["pair_accuracy"] >= GATE_PAIR_ACCURACY_MIN)
    any_format_fixed = (nom_s7["malformed_final_rate"] < one_s7["malformed_final_rate"]) or (nom_s19["malformed_final_rate"] < one_s19["malformed_final_rate"]) or (
        l4_s7["malformed_final_rate"] == 0.0 and l4_s19["malformed_final_rate"] == 0.0
    )

    if both_ge_60 and lift_ge_10_vs_one and beats_simpler_l4 and nominated_policy in ("invalid_only_retry", "invalid_only_then_4cand", "conf_retry_4cand"):
        blunt_verdict = "ADAPTIVE_CONTROLLER_ADDS_VALUE"
        x9b_action = "PROMOTE_REPAIRED_A13_CONTROLLER_TO_X9B"
    elif l4_ge_60 or (both_ge_60 and not lift_ge_10_vs_one):
        blunt_verdict = "DECISION_IMPROVED_NO_CONTROLLER_VALUE"
        x9b_action = "KEEP_CONTROLLER_OUT_USE_SINGLE_PASS_OR_RETEST"
    elif any_format_fixed:
        blunt_verdict = "FORMAT_FIXED_ONLY"
        x9b_action = "KEEP_REPAIR_AS_ENGINEERING_ONLY_KEEP_A13_OUT_OF_X9B_PROPOSE_REMOVE_HALT_LOSS_CONTROL"
    else:
        blunt_verdict = "NONE"
        x9b_action = "KEEP_A13_OUT_OF_X9B_PROPOSE_REMOVE_HALT_LOSS_CONTROL"

    def _strip_heavy(d: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
        return {k: {kk: vv for kk, vv in v.items() if kk != "pair_vec"} for k, v in d.items()}

    final_scorecard = {
        "schema": "anra-x9a-a13-repair-scorecard-v1",
        "source_commit": EXPECTED_SOURCE_COMMIT,
        "git_head": git_head,
        "environment": {"device": "cpu", "cuda_available": torch.cuda.is_available()},
        "hashes": {
            "dev_panel_sha256": dev_lock["panel_sha256"],
            "confirm_panel_sha256": confirm_panel_sha,
            "confirm_gauntlet_digest": ext_manifest.panel_digest,
            "checkpoints": {k: v["checkpoint_sha256"] for k, v in model_meta.items()},
            "param_hashes": post_param_checks,
        },
        "stage1_reproduction": stage1_receipt,
        "nominated_policy": nominated_policy,
        "locked_conf_retry_margin_threshold": best_tau,
        "blunt_verdict": blunt_verdict,
        "x9b_action": x9b_action,
        "promotion_gate_checks": {
            "nominated_pair_acc_s7": nom_s7["pair_accuracy"],
            "nominated_pair_acc_s19": nom_s19["pair_accuracy"],
            "oneshot_pair_acc_s7": one_s7["pair_accuracy"],
            "oneshot_pair_acc_s19": one_s19["pair_accuracy"],
            "legal_4cand_pair_acc_s7": l4_s7["pair_accuracy"],
            "legal_4cand_pair_acc_s19": l4_s19["pair_accuracy"],
            "both_seeds_ge_60pct": both_ge_60,
            "lift_ge_10pp_vs_oneshot_both_seeds": lift_ge_10_vs_one,
            "beats_simpler_legal_4cand_both_seeds": beats_simpler_l4,
        },
        "confirm_paired_comparisons": confirm_paired_comparisons,
        "dev_96_summaries": _strip_heavy(dev_summaries),
        "confirm_96_summaries": _strip_heavy(confirm_summaries),
    }
    write_json_safe(out_dir / "A13_REPAIR_SCORECARD.json", final_scorecard, indent=2, atomic=True)

    # Render concise complete Markdown report
    md: list[str] = []
    w = md.append
    w("# A13 (`X9-Metacog`) Frozen Inference Repair & Confirmation Report")
    w("")
    w(f"- **Runner:** `tools/a13_inference_repair.py` | **Execution Device:** `CPU` (`cuda_available={torch.cuda.is_available()}` — no GPU execution claimed)")
    w(f"- **Backend Source Commit:** `{EXPECTED_SOURCE_COMMIT}` | **Repo HEAD:** `{git_head}`")
    w(f"- **Dev Panel SHA-256:** `{dev_lock['panel_sha256']}` | **Confirm Panel SHA-256:** `{confirm_panel_sha}` (`Gauntlet digest: {ext_manifest.panel_digest}`)")
    w(f"- **Frozen Weight Mutation:** `{any(v['mutated'] for v in post_param_checks.values())}`")
    w("")
    w(f"## Blunt Verdict: `{blunt_verdict}`")
    w(f"- **Nominated Policy (Locked on Dev before Confirmation):** `{nominated_policy}` (`tau_dev={best_tau}`)")
    w(f"- **Recommendation:** `{x9b_action}`")
    w(
        f"- **Promotion Gate:** Both seeds >= 60%? `{both_ge_60}` (`s7={nom_s7['pair_accuracy']*100:.1f}%`, `s19={nom_s19['pair_accuracy']*100:.1f}%`) | "
        f"Lift >= +10 pp vs oneshot on both seeds? `{lift_ge_10_vs_one}` (`s7={(nom_s7['pair_accuracy']-one_s7['pair_accuracy'])*100:+.1f} pp`, `s19={(nom_s19['pair_accuracy']-one_s19['pair_accuracy'])*100:+.1f} pp`) | "
        f"Beats simpler `legal_4cand_decoder` on both seeds? `{beats_simpler_l4}` (`l4 s7={l4_s7['pair_accuracy']*100:.1f}%`, `l4 s19={l4_s19['pair_accuracy']*100:.1f}%`)"
    )
    w("")
    w("## 1. Stage 1 Reproduction Gate (Frozen `863774e4`)")
    w(f"- **Old-12 Regression:** Stock `8/12` (s7), `12/12` (s19); One-shot `11/12` (s7), `12/12` (s19); Step-0 Parity: `12/12` both seeds.")
    w("- **Published Dev-96:** Stock `36/96` (s7), `39/96` (s19); One-shot `39/96` (s7), `31/96` (s19); Step-0 Parity: `192/192` both seeds.")
    w("")

    def _emit_table(title: str, sums: Mapping[str, Mapping[str, Any]], pol_order: Sequence[str]) -> None:
        w(f"## {title}")
        w("")
        w("| Policy | Seed | Pair Acc (95% CI) | Q↔A | Q↔Abs | A↔Abs | Prompt | Malformed Final | Forced FB | Util Regret | C→W / W→C vs 1shot | Fwd Calls | Decoded Bytes | ms/prompt |")
        w("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for pol in pol_order:
            for s in (7, 19):
                r = sums[f"{pol}_s{s}"]
                ci = r["pair_accuracy_ci95"]
                bt = r["by_pair_type"]
                ref_tag = " *(ref)*" if pol == "A01_oneshot" else ""
                w(
                    f"| `{pol}`{ref_tag} | {s} | **{r['pair_accuracy']*100:.1f}%** ({r['pairs_both_correct']}/96) `[{ci[0]*100:.1f},{ci[1]*100:.1f}]` | "
                    f"{bt['Query<->Answer']*100:.1f}% | {bt['Query<->Abstain']*100:.1f}% | {bt['Answer<->Abstain']*100:.1f}% | "
                    f"{r['prompt_accuracy']*100:.1f}% | {r['malformed_final_rate']*100:.1f}% | {r['forced_fallback_rate']*100:.1f}% | "
                    f"{r['mean_utility_regret']:.4f} | {r['vs_oneshot_correct_to_wrong']}/{r['vs_oneshot_wrong_to_correct']} | "
                    f"{r['mean_forward_calls']:.1f} | {r['mean_decoded_bytes']:.1f} | {r['mean_wall_ms']:.1f} |"
                )
        w("")

    pols = ("stock_full", "oneshot", "invalid_only_retry", "legal_4cand_decoder", "invalid_only_then_4cand", "conf_retry_4cand", "A01_oneshot")
    _emit_table("2. Published Dev-96 Policy Comparison (Threshold Tuned & Policy Nominated Here)", dev_summaries, pols)
    _emit_table("3. Fresh Confirmation-96 Panel Scorecard (Zero Train + Dev Overlap)", confirm_summaries, pols)

    w("## 4. Confirmation-96 Paired Comparisons (Whole-Pair Bootstrap 95% CI)")
    for cname, res in confirm_paired_comparisons.items():
        s7, s19 = res["seed_7"], res["seed_19"]
        w(
            f"- **`{cname}`:** Seed 7 = **{s7['mean']*100:+.1f} pp** `[{s7['ci95_low']*100:+.1f}, {s7['ci95_high']*100:+.1f}]` (`a_only={s7['a_only']}, b_only={s7['b_only']}`) | "
            f"Seed 19 = **{s19['mean']*100:+.1f} pp** `[{s19['ci95_low']*100:+.1f}, {s19['ci95_high']*100:+.1f}]` (`a_only={s19['a_only']}, b_only={s19['b_only']}`)"
        )
    w("")

    (out_dir / "A13_REPAIR_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"STAGE 5 COMPLETE | verdict={blunt_verdict} | report={out_dir / 'A13_REPAIR_REPORT.md'}")
    return final_scorecard


def main() -> int:
    parser = argparse.ArgumentParser(description="Standalone frozen A13 inference repair & fresh 96-pair confirmation.")
    parser.add_argument("--zip", type=Path, default=Path(r"c:\Users\ankit\Downloads\ELENDRIL_V8_X9A_FULL (1).zip"))
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "Experiment Result" / "V8-X9" / "X9A" / "A13_INFERENCE_REPAIR")
    args = parser.parse_args()
    run_pipeline(args.zip, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
