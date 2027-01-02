"""Frozen-backbone qualification before S20 feature extraction."""

import gc
import sys
import time
from pathlib import Path

import torch

from janus_nova_two.archive import SOURCE, Campaign, check
from janus_nova_two.curriculum import build_gauntlet_stage0_dataset
from janus_nova_two.gauntlet_wiring import (
    build_ivil_subject,
    build_stage0_loss_fns,
    build_v4_adapter,
    weight_digest,
)
from tools.nova12_audit import Bridge, guard, save


def qualify(root):
    torch.set_num_threads(1)
    c = Campaign()
    for key, r in c.jobs.items():
        if r["tier"] != "s20":
            continue
        dest = root / key
        if (dest / "qualified.json").exists():
            continue
        print(key, guard(), flush=True)
        torch.manual_seed(44)
        m = c.load(key, "cuda:0")
        initial = weight_digest(m)
        sub = build_ivil_subject(
            m,
            subject_id=key,
            display_name=key,
            source_commit=SOURCE,
            seed=9910 + r["seed"],
            double_check=True,
        )
        report = Bridge.run_ivil_stage0_kill_gate(
            sub, require_causal_mask=True, fail_fast=True
        )
        save(dest / "gate64.json", report)
        print("exact step passed", guard(), flush=True)
        loss, wloss, step = build_stage0_loss_fns(m, seed=9900 + r["seed"])
        live = build_v4_adapter(
            m,
            model_id=key,
            device="cuda:0",
            training_metadata=r["training_metadata"].copy(),
        )
        s0 = Bridge.run_v4_stage0_preflight(
            live,
            dataset=build_gauntlet_stage0_dataset(seed=999000 + r["seed"]),
            loss_fn=loss,
            weighted_loss_fn=wloss,
            train_step_fn=step,
            out_dir=dest / "stage0",
            fail_fast=True,
            causal_subject=sub,
            require_causal_mask=True,
        )
        print(s0["counts"], guard())
        check(
            s0["preflight_passed"] and not s0.get("has_adapter_error"), "base stage 0"
        )
        m.eval()
        m.zero_grad(set_to_none=True)
        role = "baseline" if r["arch"] == "nova1" else "candidate"
        s1 = Bridge.run_v4_stage1_checkpoint(
            live,
            batch_size=24,
            out_dir=dest / "stage1",
            leaderboard_path=dest / "board.jsonl",
            role=role,
        )
        print("stage 1", s1["counts"], guard())
        check(not s1.get("has_adapter_error"), str(s1.get("adapter_errors")))
        check(initial == weight_digest(m), "mutated weights")
        save(
            dest / "qualified.json",
            dict(
                model_id=key,
                digest=initial,
                role=role,
                device="cuda:0",
                training_metadata=r["training_metadata"],
                stage0=s0["counts"],
                **{
                    k: s1.get(k)
                    for k in ["case_outcomes", "counts", "coverage_summary", "warnings"]
                },
            ),
        )
        del sub, m, live, loss, wloss, step
        gc.collect()
        torch.cuda.empty_cache()
        time.sleep(2)


if __name__ == "__main__":
    qualify(Path(sys.argv[1]))
