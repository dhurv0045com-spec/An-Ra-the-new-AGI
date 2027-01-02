"""Frozen v2 diagnostic. Run as python -m tools.nova12_audit OUT --phase replay|panel."""

import argparse
import gc
import json
import subprocess
import time
from pathlib import Path

import torch

from anra_v5.palantiri import GauntletBridge as Bridge
from gauntlet.v4.testers import build_compositional_tasks
from janus_nova_two.archive import ARCHIVE, SOURCE, Campaign, check
from janus_nova_two.gauntlet_wiring import (
    build_ivil_subject,
    build_v4_adapter,
    weight_digest,
)


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
    temp.replace(path)


def guard():
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            "0",
            "--query-gpu=temperature.gpu,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    temp, free, util = map(int, out.strip().split(","))
    check(temp < 81 and free > 650, out)
    return {"temp_C": temp, "free_MiB": free, "util_pct": util}


def stage2(root, jobs):
    def run(label, records):
        dest = root / "stage2" / label
        arms = [
            {
                "model_id": r["job_id"],
                "device": r["device"],
                "case_outcomes": r["case_outcomes"],
                "training_metadata": r["training_metadata"],
            }
            for r in records
        ]
        result = Bridge.run_v4_stage2_campaign(
            arms, out_dir=dest, leaderboard_path=dest / "board.jsonl"
        )
        check(not result.get("has_adapter_error"), str(result.get("adapter_errors")))
        print(label, result["counts"])

    run("original", jobs.values())
    for r in jobs.values():
        if r["arch"] == "nova1":
            group = [
                x
                for x in jobs.values()
                if (x["tier"], x["seed"]) == (r["tier"], r["seed"])
            ]
            run(f"{r['tier']}-{r['seed']}", group)


def replay(model, r, dest):
    live = build_v4_adapter(
        model,
        model_id=r["job_id"],
        device="cuda:0",
        training_metadata=r["training_metadata"].copy(),
    )
    cases = build_compositional_tasks()[:4]
    serial = [live.predict_batch([c])[0] for c in cases]
    batch = live.predict_batch(cases)
    parity = {
        "max_abs": max(abs(x[k] - y[k]) for x, y in zip(serial, batch) for k in x),
        "changed": sum(
            max(x, key=x.get) != max(y, key=y.get) for x, y in zip(serial, batch)
        ),
        "serial": serial,
        "batch": batch,
    }
    s = Bridge.run_v4_stage1_checkpoint(
        live,
        batch_size=32,
        out_dir=dest / "stage1",
        leaderboard_path=dest / "board.jsonl",
    )
    check(not s.get("has_adapter_error"), str(s.get("adapter_errors")))
    old = r["case_outcomes"]
    new = s["case_outcomes"]
    check(old.keys() == new.keys(), "case set changed")
    print(s["counts"], sum(new.values()), parity["max_abs"], flush=True)
    return dict(
        parity=parity,
        changed=[k for k in old if old[k] != new[k]],
        **{
            k: s.get(k)
            for k in ("counts", "case_outcomes", "coverage_summary", "warnings")
        },
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--archive", type=Path, default=ARCHIVE)
    p.add_argument("--phase", choices=["replay", "panel"], required=True)
    a = p.parse_args()
    from gauntlet.v4.io_contract import GAUNTLET_V4_VERSION

    check(
        GAUNTLET_V4_VERSION == "4.0.0",
        "Run from the frozen v4.0 checkout. See NOVA12_AUDIT.md",
    )
    torch.set_num_threads(1)
    torch.manual_seed(71)
    campaign = Campaign(a.archive)
    if a.phase == "replay":
        stage2(a.root, campaign.jobs)
    for key, r in campaign.jobs.items():
        dest = a.root / key
        result = dest / (a.phase + ".json")
        if result.exists():
            continue
        if a.phase == "panel":
            check((dest / "replay.json").exists(), "run replay first")
        start = time.monotonic()
        stats = [guard()]
        print(key, stats[0], flush=True)
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(0)
        m = campaign.load(key, "cuda:0")
        digest = weight_digest(m)
        subject = build_ivil_subject(
            m,
            subject_id=key,
            display_name=key,
            source_commit=SOURCE,
            seed=9910 + r["seed"],
        )
        if a.phase == "replay":
            gate = Bridge.run_ivil_stage0_kill_gate(subject, require_causal_mask=True)
            save(dest / "gate.json", gate)
            check(gate["causal_mask_status"] == "PASS", str(gate["kill_reasons"]))
            if not gate["passed"]:
                print("Training blocked:", gate["kill_reasons"])
            check(digest == weight_digest(m), "gate changed weights")
            m.eval()
            stats.append(guard())
        causal = subject.causal_mask_fn()
        check(
            causal["max_future_leak"] == 0 and causal["future_sensitivity"] > 0,
            str(causal),
        )
        del subject
        if a.phase == "replay":
            data = replay(m, r, dest)
        else:
            from tools.nova12_probes import evaluate

            data = evaluate(m, r, lambda stats=stats: stats.append(guard()))
        check(weight_digest(m) == digest, "model changed")
        stats.append(guard())
        save(
            result,
            dict(
                job=key,
                causal=causal,
                sha256_fp32=digest,
                peak_MiB=round(torch.cuda.max_memory_allocated() / 2**20),
                elapsed_s=round(time.monotonic() - start, 2),
                gpu=stats,
                **data,
            ),
        )
        del m
        gc.collect()
        torch.cuda.empty_cache()
        time.sleep(2)


if __name__ == "__main__":
    main()
