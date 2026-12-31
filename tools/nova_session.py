"""Offline Nova orchestration, checkpoint custody and source-locked recovery."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path, PurePosixPath

from tools.nova_offline import ROOT, boot

TARGET = 315 * 60
RESERVE = 30 * 60


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".writing")
    tmp.write_text(
        json.dumps(value, sort_keys=True, allow_nan=False, indent=1), encoding="utf8"
    )
    tmp.replace(path)


def identity(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def transfer(src, dst):
    h = hashlib.sha256()
    while True:
        block = src.read(4 << 20)
        if not block:
            return h.hexdigest()
        dst.write(block)
        h.update(block)


def archive(root, out, summary=False):
    out.parent.mkdir(exist_ok=True, parents=True)
    tmp = out.with_suffix(".writing")
    table = {}
    with zipfile.ZipFile(
        tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True
    ) as z:
        for p in sorted(root.rglob("*")):
            if (
                not p.is_file()
                or p.suffix
                not in {".pt", ".zip", ".json", ".md", ".log", ".gz", ".jsonl"}
                or p.name in ("restart.pt", "working.zip")
            ):
                continue
            name = p.relative_to(root).as_posix()
            if summary and (
                p.suffix in {".zip", ".pt", ".gz", ".jsonl"} or "followup-" in name
            ):
                continue
            if p.suffix in {".pt", ".zip", ".gz"}:
                info = zipfile.ZipInfo(name)
                info.compress_type = zipfile.ZIP_STORED
                try:
                    f = p.open("rb")
                except FileNotFoundError:
                    if p.name == "resume.pt":
                        continue
                    raise
                with f, z.open(info, "w", force_zip64=True) as dst:
                    table[name] = transfer(f, dst)
            else:
                raw = p.read_bytes()
                z.writestr(name, raw)
                table[name] = hashlib.sha256(raw).hexdigest()
        z.writestr("INVENTORY.json", json.dumps(table, sort_keys=True))
    with zipfile.ZipFile(tmp) as z:
        if set(z.namelist()) != set(table) | {"INVENTORY.json"}:
            raise ValueError("archive inventory")
    tmp.replace(out)


def recover(archive_path, root, source, smoke):
    if root.exists():
        raise ValueError("recover into a fresh workspace only")
    tmp = root.with_name(root.name + "-restore-" + str(time.time_ns()))
    tmp.mkdir(parents=True)
    with zipfile.ZipFile(archive_path) as z:
        inv = json.loads(z.read("INVENTORY.json"))
        if len(z.namelist()) != len(inv) + 1 or "plan.json" not in inv:
            raise ValueError("not a full recovery archive")
        if sum(x.file_size for x in z.infolist()) > 16 * 1024**3:
            raise ValueError("unexpected resume size")
        for name, want in inv.items():
            rel = PurePosixPath(name)
            if (
                rel.is_absolute()
                or ".." in rel.parts
                or ":" in name
                or "\\" in name
                or rel.suffix
                not in {".json", ".md", ".pt", ".zip", ".log", ".gz", ".jsonl"}
            ):
                raise ValueError("unexpected archive member")
            p = tmp.joinpath(*rel.parts)
            p.parent.mkdir(exist_ok=True, parents=True)
            with z.open(name) as src, p.open("xb") as dst:
                if transfer(src, dst) != want:
                    raise ValueError("bad resume member " + name)
    plan = read(tmp / "plan.json")
    if plan["source"] != source or plan["smoke"] != smoke:
        raise ValueError("source or run mode does not match")
    tmp.rename(root)


def design(commit, steps, seeds, arms):
    from anra_v5.planthir.compiler import CampaignDesignSpec, compile_campaign_plan

    return compile_campaign_plan(
        CampaignDesignSpec(
            campaign_id="BALAH-NOVA-DIA64-68",
            source_commit=commit,
            question="Does added depth improve unseen mechanisms at matched exposure?",
            rival="Interaction statistics or extra questions explain the gain.",
            falsifier="Any seed lacks a positive paired lower bound or loses over two points on a family.",
            focus=("core", "measurement", "transfer", "decisions"),
            arms=tuple(
                {"arm_id": a, "architecture": "Nova", "optimizer": "AdamW", "recipe": a}
                for a in arms
            ),
            seeds=tuple(seeds),
            blocks=tuple(
                {
                    "block_id": k,
                    "arms": group,
                    "seeds": tuple(seeds),
                    "updates": count,
                    "scale": "gpu",
                }
                for k, group, count in [
                    ("parent", ("parent20",), steps),
                    (
                        "continued",
                        ("continue20", "grown50", "moments20", "twin50"),
                        steps,
                    ),
                    ("independent", ("scratch50", "compact"), steps * 2),
                ]
            ),
            contrasts=tuple(
                {"control_arm": "continue20", "treatment_arm": a}
                for a in ("grown50", "twin50", "scratch50", "moments20")
            ),
            interventions=("depth", "interactions", "questions"),
            exposure={"updates_per_phase": steps, "purchases": 12, "audit": 12},
            decision_gates=({"min_positive_seeds": 2, "max_clean_loss_pp": 2},),
        )
    )


def worker(root, slot, lanes, deadline, mode):
    import torch

    from tools.nova_gpu import ARMS, frozen, train
    from tools.nova_panels import panel

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    plan = read(root / "plan.json")
    device = "cpu" if plan["smoke"] else "cuda:0"
    assigned = plan["seeds"][slot::lanes]
    if mode == "core":
        for seed in assigned:
            base = root / f"seed-{seed}"
            for k in ARMS:
                if (base / k / "fit.json").exists():
                    fit = read(base / k / "fit.json")
                    if (
                        fit["tag"]["plan"] != plan["id"]
                        or not fit["cold"]
                        or not (base / k / "handoff.zip").exists()
                    ):
                        raise ValueError("incomplete or incompatible job")
                    model = frozen(base / k, device)
                    del model
                    continue
                if time.time() >= deadline or not train(
                    base, k, seed, plan, device, deadline
                ):
                    return
                if not plan["smoke"]:
                    torch.cuda.empty_cache()
            if not (base / "primary/results.json").exists() and time.time() < deadline:
                panel(root, plan, seed, device)
        return
    block = 1
    while time.time() < deadline or (plan["smoke"] and block <= len(assigned)):
        seed = assigned[(block - 1) % len(assigned)]
        key = block if lanes == 2 else (block + 1) // 2
        if not (root / f"seed-{seed}" / f"followup-{key:04d}/results.json").exists():
            res = panel(root, plan, seed, device, key)
            print(
                "follow-up",
                seed,
                key,
                "completed",
                round(res["elapsed"], 1),
                "seconds",
                flush=True,
            )
        block += 1
        if plan["smoke"] and block > len(assigned):
            return


def overview(root, plan):
    from tools.nova_gpu import ARMS, Bridge

    required = []
    pending = []
    reports = []
    data = {}
    for s in plan["seeds"]:
        base = root / f"seed-{s}"
        for arm in ARMS:
            p = base / arm / "fit.json"
            required.append(str(p.relative_to(root)))
            if not p.exists():
                pending.append(required[-1])
        path = base / "primary/results.json"
        if not path.exists():
            pending.append(str(path.relative_to(root)))
            continue
        r = read(path)
        data[str(s)] = {
            k: r[k] for k in ("scores", "comparisons", "tasks", "memory", "composition")
        }
        for arm in ARMS:
            fit = read(base / arm / "fit.json")
            reports.append(
                {
                    "model_id": fit["tag"]["name"],
                    "device": fit["tag"]["device"],
                    "case_outcomes": r["outcomes"][arm],
                    "training_metadata": {
                        "seed": s,
                        "n_seeds": 1,
                        "effective_batch_size": fit["batch"],
                        "attempted_updates": fit["updates"],
                        "successful_updates": fit["updates"],
                    },
                }
            )
    status = {
        "required_fits": len(required),
        "finished_fits": sum((root / k).exists() for k in required),
        "pending": pending,
        "scientifically_complete": False,
        "primary": data,
        "smoke": plan["smoke"],
        "promotion": "HOLD",
    }
    if not pending:
        dest = root / "stage2"
        dest.mkdir(exist_ok=True)
        stage = Bridge.run_v4_stage2_campaign(reports, out_dir=dest)
        write(dest / "stage2.json", stage)
        status["stage2"] = stage["counts"]
        if stage["has_adapter_error"]:
            raise RuntimeError("Stage 2 adapter error")
        decisions = {}
        for a, b in (
            ("twin50", "continue20"),
            ("grown50", "moments20"),
            ("grown50", "continue20"),
            ("scratch50", "continue20"),
        ):
            pair = a + " vs " + b
            rows = []
            for s in plan["seeds"]:
                r = read(root / f"seed-{s}/primary/results.json")
                delta = r["comparisons"][pair]
                worst = min(z[a]["pct"] - z[b]["pct"] for z in r["panels"].values())
                rows.append(
                    {
                        **delta,
                        "seed": s,
                        "worst_pp": round(worst, 3),
                        "pass": delta["ci"][0] > 0 and worst >= -2,
                    }
                )
            decisions[pair] = rows
        status["growth"] = decisions
        status["depth_screen"] = (
            not plan["smoke"]
            and not stage["counts"]["FAIL"]
            and all(v["pass"] for k in list(decisions)[:3] for v in decisions[k])
        )
    write(root / "STATUS.json", status)
    return status


def launch(root, slots, deadline, mode, checkpoint):
    children = []
    last = time.monotonic()
    try:
        for i in range(slots):
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=str(i)
                if not read(root / "plan.json")["smoke"]
                else "-1",
            )
            children.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "tools.nova_session",
                        str(root),
                        "--worker",
                        mode,
                        "--slot",
                        str(i),
                        "--lanes",
                        str(slots),
                        "--deadline",
                        str(deadline),
                    ],
                    cwd=ROOT,
                    env=env,
                )
            )
        while any(c.poll() is None for c in children):
            if time.monotonic() - last > 1200:
                checkpoint()
                last = time.monotonic()
            time.sleep(1)
        if any(c.returncode for c in children):
            raise RuntimeError(
                "Worker exit codes " + str([c.returncode for c in children])
            )
    finally:
        for c in children:
            if c.poll() is None:
                c.terminate()
                c.wait()


def run(root, out, smoke, source, commit):
    import torch

    from tools.nova_gpu import ARMS, SEEDS, pilot

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    slots = 1 if smoke else min(2, torch.cuda.device_count())
    if not slots:
        raise RuntimeError(
            "Choose a GPU accelerator, preferably two T4s. No long CPU fallback."
        )
    root.mkdir(parents=True, exist_ok=True)
    plan_path = root / "plan.json"
    if plan_path.exists():
        existing = read(plan_path)
        if (
            existing["source"] != source
            or existing["smoke"] != smoke
            or existing["id"]
            != identity({k: v for k, v in existing.items() if k != "id"})
        ):
            raise ValueError("source or protocol changed")
        if (
            read(root / "clock.json")["complete"]
            if (root / "clock.json").exists()
            else False
        ):
            print("This campaign is already complete. Re-exporting.")
            for short in (True, False):
                archive(
                    root,
                    out / ("NOVA_SUMMARY.zip" if short else "NOVA_RESUME.zip"),
                    short,
                )
            return
    boot(root / "platform")
    if not plan_path.exists():
        calibration = pilot(root / "pilot", "cpu" if smoke else "cuda:0", commit, smoke)
        if not smoke:
            torch.cuda.empty_cache()
        # A phase is shared by all arms. Conservative allowance for eight update-equivalents plus I/O.
        sec = calibration["seconds_per_step"]
        n = (
            4
            if smoke
            else max(512, min(32768, 128 * int(11200 * slots / (2 * 9 * sec * 128))))
        )
        plan = {
            "source": source,
            "commit": commit,
            "smoke": smoke,
            "seeds": list(SEEDS),
            "steps": n,
            "batch": 4 if smoke else 64,
            "target_seconds": 0 if smoke else TARGET,
            "pilot": calibration,
            "slots": slots,
            "torch": str(torch.__version__),
        }
        plan["id"] = identity(plan)
        write(root / "design.json", design(commit, n, SEEDS, ARMS))
        write(plan_path, plan)
    plan = read(plan_path)
    print(
        "Frozen plan",
        plan["id"][:12],
        "steps per phase",
        plan["steps"],
        "workers",
        slots,
        flush=True,
    )
    start = time.time()
    prior = (
        read(root / "clock.json")["elapsed"] if (root / "clock.json").exists() else 0
    )
    target = start + max(0, plan["target_seconds"] - prior)
    cutoff = max(target + RESERVE, start + RESERVE)
    status = {"pending": ["unscored"]}
    success = False

    def checkpoint():
        write(
            root / "clock.json",
            {"elapsed": prior + time.time() - start, "complete": success},
        )
        for short in (True, False):
            archive(
                root, out / ("NOVA_SUMMARY.zip" if short else "NOVA_RESUME.zip"), short
            )
        print(
            "Archives updated",
            round((time.time() - start + prior) / 60, 1),
            "minutes",
            flush=True,
        )

    try:
        launch(root, slots, cutoff, "core", checkpoint)
        status = overview(root, plan)
        checkpoint()
        if not status["pending"] and (time.time() < target or smoke):
            launch(root, slots, target, "extra", checkpoint)
        rows = []
        for f in sorted(root.glob("seed-*/followup-*/results.json")):
            r = read(f)
            rows.append(
                {
                    "job": str(f.relative_to(root)),
                    "tasks": r["tasks"],
                    "scores": {
                        k: v["pct"]
                        for k, v in r["scores"].items()
                        if k in (*ARMS, "symbolic")
                    },
                }
            )
        write(root / "FOLLOWUP.json", rows)
        success = not status["pending"] and time.time() >= target
        print(
            "Core",
            status["finished_fits"],
            "/",
            status["required_fits"],
            "follow-up blocks",
            len(rows),
            flush=True,
        )
    except BaseException as exc:
        write(
            root / "INTERRUPTED.json",
            {"type": type(exc).__name__, "reason": str(exc), "timestamp": time.time()},
        )
        raise
    finally:
        checkpoint()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--worker", choices=["core", "extra"])
    p.add_argument("--source")
    p.add_argument("--commit")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--slot", type=int)
    p.add_argument("--lanes", type=int)
    p.add_argument("--deadline", type=float)
    args = p.parse_args()
    if args.worker:
        try:
            worker(
                args.root.resolve(), args.slot, args.lanes, args.deadline, args.worker
            )
        except Exception:
            import traceback

            write(
                args.root / f"failure-{args.worker}-{args.slot}-{time.time_ns()}.json",
                {"traceback": traceback.format_exc()},
            )
            raise
    else:
        run(
            args.root.resolve(),
            args.output.resolve(),
            args.smoke,
            args.source,
            args.commit,
        )
