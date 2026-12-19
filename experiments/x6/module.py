"""AN-RA V8-X6 Palantiri Level-7 ExperimentModule Plugin & Campaign CLI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn

from anra_v5.palantiri import (
    ExperimentModule,
    GenericDatasetBundle,
    dump_json_safe,
)

from .eval import X6CognitivePolicy
from .models import X6_ARCHITECTURES, build_x6_model
from .objectives import X6_OBJECTIVES, compute_x6_objective_losses, prepack_x6_batches
from .oracle import X6EnvironmentKernel
from .plan import audit_existing_x5_donors, build_x6_campaign_ledger, run_x6_campaign, run_x6_single_job
from .tasks import X6_SPLIT_SEEDS, build_x6_split
from .verify import run_x6_end_to_end_canary, run_x6_resume_and_fault_suite, run_x6_stage_a_qualification

X6_MODULE_ID = "elendril_x6"


def x6_model_factory(arch: str, cfg: Mapping[str, Any], seed: int) -> nn.Module:
    return build_x6_model(arch, str(cfg.get("scale", "tiny")), seed=int(seed))


def x6_dataset_factory(cfg: Mapping[str, Any], canary: bool) -> dict[str, Any]:
    fams = ("X01", "C04_COMPOSITIONAL_SCAN", "C10_LANGUAGE_MATH_TRANSFER") if canary else None
    n_tr = 4 if canary else 8
    n_ev = 2 if canary else 4
    tr_raw = build_x6_split(split="train", per_family=n_tr, families=fams, rng_namespace="mod")
    dv_raw = build_x6_split(split="dev", per_family=n_ev, families=fams, rng_namespace="mod")
    oo_raw = build_x6_split(split="ood_transfer", per_family=n_ev, families=fams, rng_namespace="mod")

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
    probe_w = [dict(c, world_id=f"{c['world_id']}::probe", sig=f"{c['sig']}::probe") for i, c in enumerate(tr_all) if i % 2 == 1]
    return {
        "train_data": GenericDatasetBundle(items=tuple(tr_w), dataset_name="elendril_x6_22fam", data_identity=f"x6-22fam-{len(tr_w)}", manifest={"cases": len(tr_w)}),
        "train_worlds": tr_w,
        "eval_worlds": _wrap(dv_raw),
        "multihop_worlds": _wrap(oo_raw),
        "probe_train_worlds": probe_w,
    }


def x6_loss_fn(model: nn.Module, samples: Sequence[Any], recipe: Any) -> torch.Tensor:
    obj = str(getattr(recipe, "objective", "B1-PureCE"))
    if obj not in X6_OBJECTIVES:
        obj = "B1-PureCE"
    dev = str(next(model.parameters()).device)
    packed = prepack_x6_batches([{"update_idx": 0, "cases": list(samples)}], max_length=model.max_ctx, device=dev)
    return compute_x6_objective_losses(model, packed[0], objective=obj)["total_loss_t"]


def x6_kernel_factory() -> X6EnvironmentKernel:
    return X6EnvironmentKernel()


def x6_policy_factory(
    model: nn.Module,
    model_spec: Any = None,
    *,
    model_identity: str = "x6-cognitive",
    mode: str = "raw",
    copy_enabled_override: bool | None = None,
) -> X6CognitivePolicy:
    return X6CognitivePolicy(model, model_identity=model_identity, device=str(next(model.parameters()).device))


def build_elendril_x6_module() -> ExperimentModule:
    return ExperimentModule(
        backend_id=X6_MODULE_ID,
        backend_version="6.0",
        program="ELENDRIL-V8-X6",
        architectures=X6_ARCHITECTURES,
        objectives=X6_OBJECTIVES,
        model_factory=x6_model_factory,
        dataset_factory=x6_dataset_factory,
        loss_fn=x6_loss_fn,
        kernel_factory=x6_kernel_factory,
        policy_factory=x6_policy_factory,
        default_dataset_config={"seed": X6_SPLIT_SEEDS["train"]},
        default_model_config={"scale": "tiny"},
        treatment_architecture="R-Ref",
        treatment_model_config={"scale": "tiny"},
        extra_model_keys=("scale",),
        extra_dataset_keys=("seed",),
        supports_grouped_loss=True,
        supports_fp16=True,
    )


def register_planthir_backends() -> ExperimentModule:
    mod = build_elendril_x6_module()
    mod.register()
    return mod


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AN-RA V8-X6 Adaptive Campaign & Donor Audit CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_sa = sub.add_parser("stage-a")
    p_sa.add_argument("--canary", action="store_true")

    p_inv = sub.add_parser("inventory")
    p_inv.add_argument("--source", required=True)
    p_inv.add_argument("--canary", action="store_true")

    p_don = sub.add_parser("audit-x5-donors")
    p_don.add_argument("--x5-input", required=True)
    p_don.add_argument("--work-dir", required=True)
    p_don.add_argument("--device", default="cpu")
    p_don.add_argument("--canary", action="store_true")

    p_flt = sub.add_parser("fault-suite")
    p_flt.add_argument("--work-dir", required=True)

    p_job = sub.add_parser("run-job")
    p_job.add_argument("--job-json", required=True)
    p_job.add_argument("--work-root", required=True)
    p_job.add_argument("--device", default="cpu")
    p_job.add_argument("--canary", action="store_true")

    p_camp = sub.add_parser("run-campaign")
    p_camp.add_argument("--source", required=True)
    p_camp.add_argument("--work-dir", required=True)
    p_camp.add_argument("--export-dir", required=True)
    p_camp.add_argument("--devices", default="0,1")
    p_camp.add_argument("--stages", default="S0,S1,S2,S3,S4")
    p_camp.add_argument("--session-minutes", type=float, default=600.0)
    p_camp.add_argument("--reserve-minutes", type=float, default=45.0)
    p_camp.add_argument("--resume-input", default=None)
    p_camp.add_argument("--x5-donor-input", default=None)
    p_camp.add_argument("--canary", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "stage-a":
        rep = run_x6_stage_a_qualification(canary=bool(args.canary))
        print(dump_json_safe(rep))
        return 0 if rep["all_passed"] else 1
    if args.command == "inventory":
        print(dump_json_safe(build_x6_campaign_ledger(source_commit=args.source, canary=bool(args.canary))))
        return 0
    if args.command == "audit-x5-donors":
        rep = audit_existing_x5_donors(args.x5_input, work_dir=Path(args.work_dir), device=args.device, canary=bool(args.canary))
        print(dump_json_safe(rep))
        return 0
    if args.command == "fault-suite":
        rep = run_x6_resume_and_fault_suite(args.work_dir)
        print(dump_json_safe(rep))
        return 0 if rep["all_passed"] else 1
    if args.command == "run-job":
        job = json.loads(Path(args.job_json).read_text(encoding="utf-8"))
        rec = run_x6_single_job(job=job, work_root=args.work_root, device=args.device, canary=bool(args.canary))
        print(dump_json_safe({"job_id": rec["job_id"], "status": rec["status"], "dev_joint_y": rec["dev_joint_y"]}))
        return 0
    if args.command == "run-campaign":
        devs = ["cpu"] if args.canary else [f"cuda:{d.strip()}" for d in args.devices.split(",") if d.strip()]
        stgs = tuple(s.strip() for s in args.stages.split(",") if s.strip())
        res = run_x6_campaign(
            work_dir=args.work_dir,
            export_dir=args.export_dir,
            source_commit=args.source,
            devices=devs,
            stages=stgs,
            session_minutes=args.session_minutes,
            reserve_minutes=args.reserve_minutes,
            canary=bool(args.canary),
            resume_input=args.resume_input,
            x5_donor_input=args.x5_donor_input,
        )
        print(dump_json_safe({"status": res["status"], "completed_jobs": len(res["completed_jobs"]), "total_ledger_jobs": res["total_ledger_jobs"]}))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "X6_MODULE_ID",
    "build_elendril_x6_module",
    "main",
    "register_planthir_backends",
    "x6_dataset_factory",
    "x6_kernel_factory",
    "x6_loss_fn",
    "x6_model_factory",
    "x6_policy_factory",
]
