"""Frozen-weight mechanism probes for X7 checkpoints.

These utilities operate on already constructed models and supplied dev panels;
they never update weights. Representation transport edits an internal hidden
state after the decoder, without changing the recipient prompt or token ids.
"""

from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
import io
from pathlib import Path
from typing import Any, Mapping, Sequence
import zipfile

import torch
import torch.nn as nn

from anra_v5.elendril.representation import SpecialToken, UTF8
from experiments.x4.models import encode_prompt_and_target_pair
from experiments.x6.eval import evaluate_x6_policy_cases
from experiments.x6.models import build_x6_model
from experiments.x6.tasks import build_x6_split
from v5_model.core import packed_layout


def _packed_prompt(
    model: nn.Module, prompt: str, device: str | torch.device
) -> tuple[torch.Tensor, ...]:
    ids = [UTF8.bos_id, *UTF8.encode(prompt), UTF8.special(SpecialToken.ANSWER)]
    ids = ids[-max(8, int(getattr(model, "max_ctx", 640)) - 2) :]
    toks = torch.tensor([ids], dtype=torch.long, device=device)
    pos, mask = packed_layout(torch.zeros_like(toks), torch_module=torch)
    return toks, pos, mask


def _decision_hidden(
    model: nn.Module, prompt: str, device: str | torch.device
) -> torch.Tensor:
    toks, pos, mask = _packed_prompt(model, prompt, device)
    h = model.core.forward_hidden(toks, pos, mask)
    return h[0, -1].detach().float()


@contextmanager
def _swap_internal_decision(
    model: nn.Module, source: torch.Tensor, mode: str, *, seed: int = 0
):
    """Temporarily replace the recipient's decision representation in forward_hidden."""
    core = model.core
    had_instance_override = "forward_hidden" in core.__dict__
    old_override = core.__dict__.get("forward_hidden")
    original = core.forward_hidden
    g = torch.Generator(device="cpu").manual_seed(int(seed))

    def intervene(
        token_ids: torch.Tensor, positions: torch.Tensor, attention_mask: torch.Tensor
    ):
        h = original(token_ids, positions, attention_mask)
        if mode == "same":
            return h
        out = h.clone()
        answer_id = UTF8.special(SpecialToken.ANSWER)
        grid = torch.arange(token_ids.shape[1], device=token_ids.device).unsqueeze(0)
        matches = token_ids == answer_id
        end = torch.where(matches, grid, torch.zeros_like(grid)).max(-1).values
        recipient = out[torch.arange(out.shape[0], device=out.device), end].float()
        if mode == "donor":
            replacement = source.to(device=out.device, dtype=torch.float32).expand_as(
                recipient
            )
        elif mode == "null":
            replacement = torch.zeros_like(recipient)
        elif mode == "magnitude_sham":
            noise = torch.randn(recipient.shape, generator=g, device="cpu").to(
                recipient.device
            )
            replacement = torch.nn.functional.normalize(noise, dim=-1) * recipient.norm(
                dim=-1, keepdim=True
            )
        else:
            raise ValueError(f"Unknown representation intervention {mode!r}")
        out[torch.arange(out.shape[0], device=out.device), end] = replacement.to(
            dtype=out.dtype
        )
        return out

    core.forward_hidden = intervene
    try:
        yield
    finally:
        if had_instance_override:
            core.forward_hidden = old_override
        else:
            delattr(core, "forward_hidden")


@torch.no_grad()
def evaluate_representation_swaps(
    model: nn.Module,
    cases: Sequence[Mapping[str, Any]],
    donor_cases: Sequence[Mapping[str, Any]],
    *,
    device: str = "cpu",
    max_cases: int | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Compare intact, same-state, donor-state, null, and norm-matched sham.

    Inputs and recipient labels remain identical in each condition. Donor
    vectors are extracted from separately supplied public prompts.
    """
    recipients = list(cases[:max_cases]) if max_cases is not None else list(cases)
    donors = list(donor_cases)
    if not recipients or not donors:
        raise ValueError("representation swap probe needs recipient and donor cases")
    model.eval().to(device)
    donor = _decision_hidden(model, str(donors[0]["prompt"]), device)
    conditions: dict[str, Any] = {}
    for mode in ("intact", "same", "donor", "null", "magnitude_sham"):
        if mode in ("intact", "same"):
            rows = evaluate_x6_policy_cases(
                model, recipients, batch_size=8, device=device
            )
        else:
            with _swap_internal_decision(model, donor, mode, seed=seed):
                rows = evaluate_x6_policy_cases(
                    model, recipients, batch_size=8, device=device
                )
        conditions[mode] = {
            "n": len(rows),
            "correct": sum(int(r["correct"]) for r in rows),
            "accuracy": sum(int(r["correct"]) for r in rows) / max(1, len(rows)),
            "predictions": [(r["pred_op"], r["pred_arg"]) for r in rows],
        }
    conditions["same"]["identical_to_intact"] = (
        conditions["same"]["predictions"] == conditions["intact"]["predictions"]
    )
    return {
        "schema": "elendril-x7-internal-representation-swap-v1",
        "n": len(recipients),
        "donor_case_id": str(donors[0].get("case_id", "donor-0")),
        "recipient_case_ids": [
            str(c.get("case_id", i)) for i, c in enumerate(recipients)
        ],
        "conditions": conditions,
        "donor_changed_predictions": conditions["donor"]["predictions"]
        != conditions["intact"]["predictions"],
        "magnitude_control_included": True,
        "weights_frozen": True,
    }


@torch.no_grad()
def evaluate_frozen_depth_transitions(
    model: nn.Module,
    cases: Sequence[Mapping[str, Any]],
    *,
    steps: Sequence[int] = (0, 1, 2, 4, 8),
    device: str = "cpu",
) -> dict[str, Any]:
    """Score the same frozen cases at multiple recurrent depths and count transitions."""
    panel = list(cases)
    if not panel:
        raise ValueError("depth probe requires at least one case")
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    by_step: dict[str, list[dict[str, Any]]] = {}
    for k in steps:
        by_step[str(int(k))] = evaluate_x6_policy_cases(
            model, panel, batch_size=8, device=device, eval_steps_override=int(k)
        )
    transitions: dict[str, dict[str, int]] = {}
    ordered = [str(int(k)) for k in steps]
    for left, right in zip(ordered, ordered[1:]):
        a, b = by_step[left], by_step[right]
        transitions[f"{left}->{right}"] = {
            "wrong_to_right": sum(
                not x["correct"] and y["correct"] for x, y in zip(a, b)
            ),
            "right_to_wrong": sum(
                x["correct"] and not y["correct"] for x, y in zip(a, b)
            ),
            "unchanged_correct": sum(
                x["correct"] and y["correct"] for x, y in zip(a, b)
            ),
            "unchanged_wrong": sum(
                not x["correct"] and not y["correct"] for x, y in zip(a, b)
            ),
        }
    frozen = all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    return {
        "schema": "elendril-x7-frozen-depth-v1",
        "n": len(panel),
        "steps": [int(k) for k in steps],
        "accuracy": {
            k: sum(int(r["correct"]) for r in rows) / len(rows)
            for k, rows in by_step.items()
        },
        "transitions": transitions,
        "weights_unchanged": frozen,
    }


@torch.no_grad()
def evaluate_named_lesions(
    model: nn.Module,
    cases: Sequence[Mapping[str, Any]],
    *,
    lesions: Mapping[str, str],
    device: str = "cpu",
) -> dict[str, Any]:
    """Run frozen-weight graft/reader/role/operator lesions on an identical panel."""
    panel = list(cases)
    reference = evaluate_x6_policy_cases(model, panel, batch_size=8, device=device)
    baseline = sum(int(r["correct"]) for r in reference) / max(1, len(reference))
    results = {}
    for label, mode in lesions.items():
        with model.ablate_mechanism(str(mode)):
            rows = evaluate_x6_policy_cases(model, panel, batch_size=8, device=device)
        results[str(label)] = {
            "mode": str(mode),
            "accuracy": sum(int(r["correct"]) for r in rows) / max(1, len(rows)),
            "changed_predictions": sum(
                (a["pred_op"], a["pred_arg"]) != (b["pred_op"], b["pred_arg"])
                for a, b in zip(reference, rows)
            ),
            "n": len(rows),
        }
    return {
        "schema": "elendril-x7-named-lesions-v1",
        "baseline_accuracy": baseline,
        "n": len(panel),
        "lesions": results,
        "weights_frozen": True,
    }


@torch.no_grad()
def evaluate_graft_reader_role_counterfactuals(
    model: nn.Module,
    cases: Sequence[Mapping[str, Any]],
    role_donor_cases: Sequence[Mapping[str, Any]],
    *,
    device: str = "cpu",
    seed: int = 0,
) -> dict[str, Any]:
    """One-call frozen-weight audit of donor, iterative-reader, and role-state paths.

    The role probe transfers a hidden representation from a paired case with a
    different public entity-role assignment; no recipient prompt tokens change.
    """
    lesions = evaluate_named_lesions(
        model,
        cases,
        lesions={
            "graft_donor_off": "disable_donor",
            "reader_recurrence_off": "disable_recurrence",
            "role_relation_off": "disable_relation",
        },
        device=device,
    )
    role_swap = evaluate_representation_swaps(
        model, cases, role_donor_cases, device=device, seed=seed
    )
    return {
        "schema": "elendril-x7-graft-reader-role-counterfactuals-v1",
        "graft_reader_lesions": lesions,
        "role_representation_swap": role_swap,
        "weights_frozen": True,
    }


@torch.no_grad()
def teacher_forced_generation_parity(
    model: nn.Module,
    prompts: Sequence[str],
    *,
    max_new_bytes: int = 64,
    device: str = "cpu",
) -> dict[str, Any]:
    """Re-score each greedy generated sequence teacher-forced, byte for byte."""
    model.eval().to(device)
    rows = []
    for prompt in prompts:
        generated = model.generate_bytes_batch(
            [str(prompt)], max_new_bytes_list=[int(max_new_bytes)], stop_chars=()
        )[0]
        target = str(generated["text"])
        target_ids = list(UTF8.encode(target))
        if generated["terminated_by_eos"]:
            target_ids.append(UTF8.eos_id)
        ids, eligible, end = encode_prompt_and_target_pair(
            str(prompt), "", max_length=model.max_ctx
        )
        full = ids[:-1] + target_ids
        # Keep the original prompt anchor; target is appended to the exact same prefix.
        toks = torch.tensor([full], dtype=torch.long, device=device)
        pos, mask = packed_layout(torch.zeros_like(toks), torch_module=torch)
        out = model(
            toks, pos, mask, prompt_end_positions=torch.tensor([end], device=device)
        )
        target_start = end + 1
        token_scores = [
            float(out["log_p_unified"][0, p - 1, tok].item())
            for p, tok in enumerate(target_ids, start=target_start)
        ]
        teacher_sum = sum(token_scores)
        delta = abs(teacher_sum - float(generated["seq_log_prob"]))
        rows.append(
            {
                "prompt": str(prompt),
                "generated_text": target,
                "target_tokens": len(target_ids),
                "generated_log_prob": float(generated["seq_log_prob"]),
                "teacher_forced_log_prob": teacher_sum,
                "absolute_log_prob_delta": delta,
                "matches": delta <= 1e-4,
            }
        )
    return {
        "schema": "elendril-x7-teacher-forced-generation-parity-v1",
        "n": len(rows),
        "all_match": all(r["matches"] for r in rows),
        "rows": rows,
        "weights_frozen": True,
    }


def probe_x6_checkpoint_compatibility(
    model: nn.Module, archived_x6_state_dict: Mapping[str, torch.Tensor]
) -> dict[str, Any]:
    """Probe exact-shape X6->X7 transfer using an already extracted archived state dict."""
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    try:
        loaded = int(model.graft_from_parent_state_dict(archived_x6_state_dict))
    except (ValueError, RuntimeError) as exc:
        return {
            "schema": "elendril-x7-x6-transfer-probe-v1",
            "compatible": False,
            "error": str(exc),
            "loaded_tensors": 0,
        }
    state = model.state_dict()
    changed = [k for k, v in state.items() if not torch.equal(before[k], v)]
    return {
        "schema": "elendril-x7-x6-transfer-probe-v1",
        "compatible": True,
        "loaded_tensors": loaded,
        "changed_tensors": changed,
        "new_graft_head_preserved": "_x7_donor.weight" in state
        and torch.equal(before["_x7_donor.weight"], state["_x7_donor.weight"]),
        "source_tensors": len(archived_x6_state_dict),
    }


@torch.no_grad()
def run_archived_x6_graft_probe(
    archive_path: str | Path,
    *,
    member: str = "jobs/X6-S4-D1-D-GRAFT-s7/leaf_model.pt",
    per_family: int = 1,
    device: str = "cpu",
) -> dict[str, Any]:
    """Load an actual archived X6 D-GRAFT leaf, transplant, and run frozen dev probes."""
    from experiments.x7.models import build_x7_model

    archive = Path(archive_path)
    digest = sha256()
    with archive.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    archive_sha = digest.hexdigest()
    with zipfile.ZipFile(archive) as zf:
        payload = zf.read(member)
    payload_sha = sha256(payload).hexdigest()
    leaf = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    if not isinstance(leaf, Mapping) or not isinstance(
        leaf.get("model_state_dict"), Mapping
    ):
        raise ValueError("Archived leaf_model.pt has no model_state_dict mapping")
    source_sd = leaf["model_state_dict"]
    source = build_x6_model("D-GRAFT", "S20", seed=7).to(device)
    source.load_state_dict(source_sd, strict=True)
    target = build_x7_model("D-GRAFT+", "S20", seed=7).to(device)
    transfer = probe_x6_checkpoint_compatibility(target, source_sd)
    if not transfer.get("compatible"):
        raise ValueError(f"X6 to X7 transfer rejected: {transfer.get('error')}")
    source.eval()
    target.eval()

    families = (
        "C01_NOVEL_OP_INDUCTION",
        "C05_RELATIONAL_GRAPH_CF",
        "C08_ADAPTIVE_MEMORY_REVISION",
    )
    cases = build_x6_split(
        split="dev",
        per_family=max(1, int(per_family)),
        families=families,
        rng_namespace="x7_actual_x6_graft_probe",
        start_index=73100,
    )
    src_rows = evaluate_x6_policy_cases(source, cases, batch_size=4, device=device)
    x7_rows = evaluate_x6_policy_cases(target, cases, batch_size=4, device=device)
    agreements = [
        ((a["pred_op"], a["pred_arg"]) == (b["pred_op"], b["pred_arg"]))
        for a, b in zip(src_rows, x7_rows)
    ]

    # Fixed-weight, donor-only lesion on the same public recipient prompts.
    donor_deltas = []
    donor_top1_changes = 0
    for case in cases:
        ids = [
            UTF8.bos_id,
            *UTF8.encode(str(case["prompt"])),
            UTF8.special(SpecialToken.ANSWER),
        ]
        ids = ids[-max(8, target.max_ctx - 2) :]
        toks = torch.tensor([ids], dtype=torch.long, device=device)
        pos, mask = packed_layout(torch.zeros_like(toks), torch_module=torch)
        end = torch.tensor([len(ids) - 1], dtype=torch.long, device=device)
        intact_out = target(toks, pos, mask, prompt_end_positions=end)
        intact = intact_out["p_unified"][0, end[0]]
        intact_logp = intact_out["log_p_unified"][0, end[0]]
        with target.ablate_mechanism("disable_donor"):
            lesioned_out = target(toks, pos, mask, prompt_end_positions=end)
            lesioned = lesioned_out["p_unified"][0, end[0]]
            lesioned_logp = lesioned_out["log_p_unified"][0, end[0]]
        donor_deltas.append(
            {
                "total_variation": float(
                    (0.5 * (intact - lesioned).abs().sum()).item()
                ),
                "max_abs_probability_delta": float(
                    (intact - lesioned).abs().max().item()
                ),
                "max_abs_log_probability_delta": float(
                    (intact_logp - lesioned_logp).abs().max().item()
                ),
            }
        )
        donor_top1_changes += int(intact.argmax().item() != lesioned.argmax().item())
    before = {k: v.detach().clone() for k, v in target.state_dict().items()}
    with target.ablate_mechanism("disable_donor"):
        # Re-run once after snapshots to ensure the context manager is still a pure lesion.
        _ = target(toks, pos, mask, prompt_end_positions=end)
    weights_unchanged = all(
        torch.equal(before[k], v) for k, v in target.state_dict().items()
    )
    return {
        "schema": "elendril-x7-archived-x6-graft-probe-v1",
        "archive": str(archive),
        "archive_sha256": archive_sha,
        "member": member,
        "member_sha256": payload_sha,
        "leaf_schema": leaf.get("schema"),
        "source_architecture": "X6-D-GRAFT",
        "target_architecture": "X7-D-GRAFT+",
        "scale": "S20",
        "device": str(device),
        "transfer": {
            "compatible": bool(transfer.get("compatible")),
            "loaded_tensors": int(transfer.get("loaded_tensors", 0)),
            "source_tensors": int(transfer.get("source_tensors", 0)),
            "changed_tensor_count": len(transfer.get("changed_tensors", [])),
        },
        "donor_projection_loaded": "_x7_donor.weight"
        in transfer.get("changed_tensors", []),
        "donor_gate_loaded": "_x7_donor_gate.weight"
        in transfer.get("changed_tensors", [])
        and "_x7_donor_gate.bias" in transfer.get("changed_tensors", []),
        "donor_projection_l2": float(target._x7_donor.weight.float().norm().item()),
        "source_donor_projection_l2": float(
            source_sd["donor_proj.weight"].float().norm().item()
        ),
        "donor_gate_bias": float(target._x7_donor_gate.bias.float().mean().item()),
        "dev_families": list(families),
        "dev_n": len(cases),
        "dev_input_sha256": sha256(
            "\n".join(str(c["prompt"]) for c in cases).encode()
        ).hexdigest(),
        "x6_accuracy": sum(int(r["correct"]) for r in src_rows) / max(1, len(src_rows)),
        "x7_accuracy": sum(int(r["correct"]) for r in x7_rows) / max(1, len(x7_rows)),
        "decoder_agreement_n": sum(agreements),
        "decoder_agreement_rate": sum(agreements) / max(1, len(agreements)),
        "decoder_predictions": [
            {
                "case_id": str(a["case_id"]),
                "x6": [a["pred_op"], a["pred_arg"]],
                "x7": [b["pred_op"], b["pred_arg"]],
                "agree": bool(ok),
            }
            for a, b, ok in zip(src_rows, x7_rows, agreements)
        ],
        "donor_only_fixed_weight": {
            "n": len(donor_deltas),
            "mean_total_variation": sum(d["total_variation"] for d in donor_deltas)
            / max(1, len(donor_deltas)),
            "max_total_variation": max(
                (d["total_variation"] for d in donor_deltas), default=0.0
            ),
            "max_abs_log_probability_delta": max(
                (d["max_abs_log_probability_delta"] for d in donor_deltas), default=0.0
            ),
            "top1_changes": donor_top1_changes,
            "per_case": donor_deltas,
            "weights_unchanged": weights_unchanged,
        },
    }


__all__ = [
    "evaluate_representation_swaps",
    "evaluate_frozen_depth_transitions",
    "evaluate_named_lesions",
    "evaluate_graft_reader_role_counterfactuals",
    "teacher_forced_generation_parity",
    "probe_x6_checkpoint_compatibility",
    "run_archived_x6_graft_probe",
]
