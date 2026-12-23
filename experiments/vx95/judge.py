"""GAUNTLET V9.5 independent judge integration for ELENDIL VX9.5 · Briareus.

Connects live `BriareusModel` checkpoints directly to `gauntlet.v95`:
  - Stage 0 fail-fast (`run_v95_stage0`)
  - Stage 1 hot-device evaluation (`run_v95_stage1` + `V95PredictionCache`)
  - Independent cold rescoring (`cold_rescore_bundle`) verifying bundle & manifest digests
  - Stage 2 comparison matrix & owner report (`run_v95_stage2`)
  - Honest `UNSUPPORTED` status on tracks without native support (never `PASS`)
  - Distinct outcome classification via `anra_v5.palantiri.classify_stage_outcome`
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from anra_v5.palantiri import check_cold_confirmation_status, classify_stage_outcome
from gauntlet.v95 import (
    CanonicalCase,
    EvalTrack,
    ExpectedCaseManifest,
    V95AdapterCapabilities,
    V95PredictionCache,
    V95SubjectAdapter,
    build_v95_benchmark_suite,
    cold_rescore_bundle,
    run_v95_stage0,
    run_v95_stage1,
    run_v95_stage2,
)


def supported_tracks_for_recipe(recipe_family: str) -> frozenset[EvalTrack]:
    """Declare honestly which Gauntlet V9.5 tracks each Briareus family natively executes."""
    base = {EvalTrack.REGISTER_EXECUTION, EvalTrack.DECISION_UTILITY}
    if recipe_family in ("R0", "R1", "R2", "R4", "DG", "R5"):
        base.update({EvalTrack.PARSED_STATE_UPDATE, EvalTrack.RAW_TOKENS})
    if recipe_family in ("R3", "R5", "DG"):
        base.update({EvalTrack.REMAPPED_SYMBOLS_SUFFICIENT, EvalTrack.AMBIGUOUS_DEMOS})
    # graph_execution and adaptive_inference stay honestly UNSUPPORTED until explicitly wired
    return frozenset(base)


def make_briareus_adapter(
    model: torch.nn.Module,
    *,
    subject_id: str,
    seed: int = 7,
    device: str | torch.device = "cpu",
    training_metadata: Mapping[str, Any] | None = None,
) -> V95SubjectAdapter:
    """Wrap a live BriareusModel into an isolated V95SubjectAdapter (public_input ONLY)."""
    dev = torch.device(device)
    recipe = getattr(model, "recipe", None)
    family = getattr(recipe, "family", "R1")
    supported = supported_tracks_for_recipe(family)

    def _predict(model_view: Mapping[str, Any]) -> dict[str, Any]:
        # model_view contains ONLY public fields — zero gold, zero hidden metadata
        track_val = str(model_view.get("track", ""))
        pub = model_view.get("public_input", model_view)
        if not isinstance(pub, Mapping):
            pub = {}

        model.eval()
        with torch.no_grad():
            if track_val == EvalTrack.REGISTER_EXECUTION.value:
                init_vals = [int(v) for v in pub.get("init", [0, 0, 0, 0])]
                x = torch.tensor([init_vals], dtype=torch.long, device=dev)
                n_steps = max(1, int(pub.get("length", 2)))
                raw_text = str(pub.get("text") or pub.get("instrs") or "")
                raw_t = None
                if raw_text:
                    b_ids = [b + 1 for b in raw_text.encode("utf-8")[:256]]
                    if b_ids:
                        raw_t = torch.tensor([b_ids], dtype=torch.long, device=dev)
                out = model(x, raw_tokens=raw_t, steps=n_steps)
                pred_vals = out["final_logits"][0].argmax(dim=-1).tolist()
                conf = float(out["final_logits"][0].softmax(dim=-1).max(dim=-1).values.mean().item())
                return {"answer": ",".join(str(int(v)) for v in pred_vals), "confidence": conf}

            if track_val in (EvalTrack.PARSED_STATE_UPDATE.value, EvalTrack.RAW_TOKENS.value):
                x_val = int(pub.get("x", 0))
                x = torch.tensor([[x_val]], dtype=torch.long, device=dev)
                ops = pub.get("ops") or []
                n_steps = max(1, len(ops)) if isinstance(ops, (list, tuple)) else 1
                raw_text = str(pub.get("text") or "")
                raw_t = None
                if raw_text:
                    b_ids = [b + 1 for b in raw_text.encode("utf-8")[:256]]
                    if b_ids:
                        raw_t = torch.tensor([b_ids], dtype=torch.long, device=dev)
                out = model(x, raw_tokens=raw_t, steps=n_steps)
                pred_v = int(out["final_logits"][0, 0].argmax(dim=-1).item())
                conf = float(out["final_logits"][0, 0].softmax(dim=-1).max().item())
                return {"answer": str(pred_v), "confidence": conf}

            if track_val in (
                EvalTrack.REMAPPED_SYMBOLS_SUFFICIENT.value,
                EvalTrack.AMBIGUOUS_DEMOS.value,
            ):
                qx = int(pub.get("query_x", 0))
                raw_demos = pub.get("demos") or [(0, 0)]
                demo_pairs = [[int(d[0]), int(d[1])] for d in raw_demos]
                x = torch.tensor([[qx]], dtype=torch.long, device=dev)
                d_t = torch.tensor([demo_pairs], dtype=torch.long, device=dev)
                out = model(x, demos=d_t, steps=1)
                ab_prob = float(out["abstain_logit"][0].sigmoid().item())
                if ab_prob >= 0.5:
                    return {"answer": "ABSTAIN", "confidence": ab_prob}
                pred_v = int(out["final_logits"][0, 0].argmax(dim=-1).item())
                conf = float(out["final_logits"][0, 0].softmax(dim=-1).max().item())
                return {"answer": str(pred_v), "confidence": conf}

            if track_val == EvalTrack.DECISION_UTILITY.value:
                # Encodes offer summary via deterministic discrete slots (zero oracle!)
                p_a = float(pub.get("p_a", 0.5))
                fee = float(pub.get("fee_cents", 10.0))
                idx = [
                    min(6, max(0, int(round(p_a * 6)))),
                    min(6, max(0, int(round(fee / 20.0)))),
                ]
                x = torch.tensor([idx], dtype=torch.long, device=dev)
                out = model(x, steps=1)
                probs = out["decision_logits"][0].softmax(dim=-1)
                act_idx = int(probs.argmax(dim=-1).item())
                actions = ("QUERY", "ABSTAIN", "ANSWER:A", "ANSWER:B")
                return {"answer": actions[act_idx], "confidence": float(probs[act_idx].item())}

            return {"answer": "", "confidence": 0.0}

    def _logits_fn(tensor: torch.Tensor) -> torch.Tensor:
        x = tensor.long().to(dev)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        return model(x, steps=1)["final_logits"].mean(dim=1)

    caps = V95AdapterCapabilities(
        supported_tracks=supported,
        supports_trace=False,
        supports_logprobs=False,
        supports_logits=True,
        supports_numeric=False,
        supports_interventions=hasattr(model, "ablate_mechanism"),
        supports_state_restoration=False,
        device=str(dev),
    )
    return V95SubjectAdapter(
        subject_id=subject_id,
        architecture_id=str(getattr(model, "recipe_id", "briareus")),
        capabilities=caps,
        predict_fn=_predict,
        module=model,
        logits_fn=_logits_fn,
        seed=seed,
        training_metadata=dict(training_metadata or {}),
    )


def evaluate_briareus_with_gauntlet(
    model: torch.nn.Module,
    *,
    subject_id: str,
    seed: int = 7,
    device: str | torch.device = "cpu",
    out_dir: str | Path | None = None,
    cases: Sequence[CanonicalCase] | None = None,
    include_sealed: bool = False,
    training_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run full Gauntlet V9.5 Stage 0 -> Stage 1 -> Cold Rescore on a live BriareusModel."""
    eval_cases = list(cases) if cases is not None else list(build_v95_benchmark_suite(include_sealed=include_sealed))
    manifest = ExpectedCaseManifest.from_cases(f"vx95-{subject_id}", eval_cases)
    adapter = make_briareus_adapter(
        model,
        subject_id=subject_id,
        seed=seed,
        device=device,
        training_metadata=training_metadata,
    )
    stage0 = run_v95_stage0(adapter, eval_cases, manifest=manifest, fail_fast=False)
    cache = V95PredictionCache()
    stage1 = run_v95_stage1(
        adapter,
        eval_cases,
        manifest=manifest,
        cache=cache,
        out_dir=out_dir,
    )
    cold = None
    if out_dir is not None:
        cold = cold_rescore_bundle(out_dir, eval_cases, expected_manifest=manifest)
    outcome = classify_stage_outcome(
        report=stage1.get("scores"),
        infra_error=None if stage0["passed"] else "STAGE0_ADAPTER_OR_PANEL_FAILED",
    )
    confirm = check_cold_confirmation_status(
        lock_released=False,
        cold_evidence_path=(Path(out_dir) / "RAW_PREDICTIONS.json") if out_dir is not None else None,
        pending_confirm_jobs=[] if include_sealed else ["sealed_confirm_pending"],
    )
    return {
        "schema": "elendil-vx95-gauntlet-eval-v1",
        "subject_id": subject_id,
        "manifest_digest": manifest.digest,
        "stage0": stage0,
        "stage1": stage1,
        "cold_rescore": cold,
        "outcome": outcome,
        "confirmation_status": confirm,
    }


def build_stage2_report(
    arm_stage1_results: Sequence[Mapping[str, Any]],
    *,
    baseline_arm_id: str | None = None,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    return run_v95_stage2(arm_stage1_results, baseline_arm_id=baseline_arm_id, out_dir=out_dir)


__all__ = [
    "build_stage2_report",
    "evaluate_briareus_with_gauntlet",
    "make_briareus_adapter",
    "supported_tracks_for_recipe",
]
