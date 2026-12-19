"""AN-RA V8-X5 Palantiri Level-7 ExperimentModule Plugin & Campaign CLI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from anra_v5.elendril.representation import SpecialToken, UTF8
from anra_v5.palantiri import (
    ExperimentModule,
    GenericDatasetBundle,
    UniversalObservation,
    dump_json_safe,
)
from v5_model.core import packed_layout

from .eval import X5CognitivePolicy
from .models import X5_ARCHITECTURES, build_x5_model, encode_prompt_and_target_pair
from .objectives import X5_OBJECTIVES, compute_x5_objective_losses, prepack_x5_batches
from .oracle import X5EnvironmentKernel
from .plan import build_x5_campaign_ledger, run_x5_campaign, run_x5_single_job
from .tasks import X5_SPLIT_SEEDS, build_x5_split
from .verify import run_x5_end_to_end_canary, run_x5_resume_and_fault_suite, run_x5_stage_a_qualification

X5_MODULE_ID = "elendril_x5"


def x5_model_factory(arch: str, cfg: Mapping[str, Any], seed: int) -> nn.Module:
    scale = str(cfg.get("scale", "tiny"))
    return build_x5_model(arch, scale, seed=int(seed))


def x5_dataset_factory(cfg: Mapping[str, Any], canary: bool) -> dict[str, Any]:
    fams = ("X01", "C04_COMPOSITIONAL_SCAN", "C10_LANGUAGE_MATH_TRANSFER") if canary else None
    n_tr = 4 if canary else 8
    n_ev = 2 if canary else 4
    tr_raw = build_x5_split(split="train", per_family=n_tr, families=fams, rng_namespace="mod")
    dv_raw = build_x5_split(split="dev", per_family=n_ev, families=fams, rng_namespace="mod")
    oo_raw = build_x5_split(split="ood_transfer", per_family=n_ev, families=fams, rng_namespace="mod")

    def _wrap(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for c in rows:
            d = dict(c)
            d.setdefault("world_id", str(c["case_id"]))
            d.setdefault("sig", str(c.get("structural_hash", c["case_id"])))
            out.append(d)
        return out

    tr_all = _wrap(tr_raw)
    tr_w = [c for i, c in enumerate(tr_all) if i % 2 == 0]
    probe_w = [
        dict(c, world_id=f"{c['world_id']}::probe", sig=f"{c['sig']}::probe")
        for i, c in enumerate(tr_all)
        if i % 2 == 1
    ]
    return {
        "train_data": GenericDatasetBundle(
            items=tuple(tr_w),
            dataset_name="elendril_x5_22fam",
            data_identity=f"x5-22fam-{len(tr_w)}",
            manifest={"cases": len(tr_w)},
        ),
        "train_worlds": tr_w,
        "eval_worlds": _wrap(dv_raw),
        "multihop_worlds": _wrap(oo_raw),
        "probe_train_worlds": probe_w,
    }


def x5_loss_fn(model: nn.Module, samples: Sequence[Any], recipe: Any) -> torch.Tensor:
    obj = str(getattr(recipe, "objective", "B1-PureCE"))
    if obj not in X5_OBJECTIVES:
        obj = "B1-PureCE"
    dev = str(next(model.parameters()).device)
    packed = prepack_x5_batches([{"update_idx": 0, "cases": list(samples)}], max_length=model.max_ctx, device=dev)
    res = compute_x5_objective_losses(model, packed[0], objective=obj)
    return res["total_loss_t"]


def x5_kernel_factory() -> X5EnvironmentKernel:
    return X5EnvironmentKernel()


def x5_policy_factory(
    model: nn.Module,
    model_spec: Any = None,
    *,
    model_identity: str = "x5-cognitive",
    mode: str = "raw",
    copy_enabled_override: bool | None = None,
) -> X5CognitivePolicy:
    return X5CognitivePolicy(model, model_identity=model_identity, device=str(next(model.parameters()).device))


def build_elendril_x5_module() -> ExperimentModule:
    return ExperimentModule(
        backend_id=X5_MODULE_ID,
        backend_version="5.0",
        program="ELENDRIL-V8-X5",
        architectures=X5_ARCHITECTURES,
        objectives=X5_OBJECTIVES,
        model_factory=x5_model_factory,
        dataset_factory=x5_dataset_factory,
        loss_fn=x5_loss_fn,
        kernel_factory=x5_kernel_factory,
        policy_factory=x5_policy_factory,
        default_dataset_config={"seed": X5_SPLIT_SEEDS["train"]},
        default_model_config={"scale": "tiny"},
        treatment_architecture="R-Ref",
        treatment_model_config={"scale": "tiny"},
        extra_model_keys=("scale",),
        extra_dataset_keys=("seed",),
        supports_grouped_loss=True,
        supports_fp16=True,
    )


def register_planthir_backends() -> ExperimentModule:
    mod = build_elendril_x5_module()
    mod.register()
    return mod


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AN-RA V8-X5 Staged Benchmark & Palantiri Runner")
    sub = parser.add_subparsers(dest="command", required=True)

    p_sa = sub.add_parser("stage-a", help="Run Stage A0-A3 instrument qualification gate.")
    p_sa.add_argument("--canary", action="store_true")

    p_inv = sub.add_parser("inventory", help="Print complete X5 machine-readable campaign ledger JSON.")
    p_inv.add_argument("--source", required=True)
    p_inv.add_argument("--canary", action="store_true")

    p_flt = sub.add_parser("fault-suite", help="Run Stage A/resumption/custody negative & fault-injection suite.")
    p_flt.add_argument("--work-dir", required=True)

    p_job = sub.add_parser("run-job", help="Run a single X5 job.")
    p_job.add_argument("--job-json", required=True)
    p_job.add_argument("--work-root", required=True)
    p_job.add_argument("--device", default="cpu")
    p_job.add_argument("--canary", action="store_true")

    p_camp = sub.add_parser("run-campaign", help="Run X5 staged campaign via Palantiri CampaignOrchestrator.")
    p_camp.add_argument("--source", required=True)
    p_camp.add_argument("--work-dir", required=True)
    p_camp.add_argument("--export-dir", required=True)
    p_camp.add_argument("--devices", default="0,1")
    p_camp.add_argument("--stages", default="B1")
    p_camp.add_argument("--session-minutes", type=float, default=300.0)
    p_camp.add_argument("--reserve-minutes", type=float, default=30.0)
    p_camp.add_argument("--resume-input", default=None)
    p_camp.add_argument("--canary", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "stage-a":
        rep = run_x5_stage_a_qualification(canary=bool(args.canary))
        print(dump_json_safe(rep))
        return 0 if rep["all_passed"] else 1
    if args.command == "inventory":
        print(dump_json_safe(build_x5_campaign_ledger(source_commit=args.source, canary=bool(args.canary))))
        return 0
    if args.command == "fault-suite":
        rep = run_x5_resume_and_fault_suite(args.work_dir)
        print(dump_json_safe(rep))
        return 0 if rep["all_passed"] else 1
    if args.command == "run-job":
        job = json.loads(Path(args.job_json).read_text(encoding="utf-8"))
        rec = run_x5_single_job(job=job, work_root=args.work_root, device=args.device, canary=bool(args.canary))
        print(dump_json_safe({"job_id": rec["job_id"], "status": rec["status"], "dev_joint_y": rec["dev_joint_y"]}))
        return 0
    if args.command == "run-campaign":
        devs = ["cpu"] if args.canary else [f"cuda:{d.strip()}" for d in args.devices.split(",") if d.strip()]
        stgs = tuple(s.strip() for s in args.stages.split(",") if s.strip())
        res = run_x5_campaign(
            work_dir=args.work_dir,
            export_dir=args.export_dir,
            source_commit=args.source,
            devices=devs,
            stages=stgs,
            session_minutes=args.session_minutes,
            reserve_minutes=args.reserve_minutes,
            canary=bool(args.canary),
            resume_input=args.resume_input,
        )
        print(dump_json_safe({"status": res["status"], "completed_jobs": res["completed_jobs"], "total_selected_jobs": res["total_selected_jobs"]}))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "X5_MODULE_ID",
    "build_elendril_x5_module",
    "main",
    "register_planthir_backends",
    "x5_dataset_factory",
    "x5_kernel_factory",
    "x5_loss_fn",
    "x5_model_factory",
    "x5_policy_factory",
]
