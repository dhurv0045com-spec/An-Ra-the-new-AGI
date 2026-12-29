"""Interactive & Demo Persistent Teaching Console for ANRQ · Optimus-3 (`PrometheusMind`).

Usage:
  python -m tools.teach_optimus3 --brain ./my_op3_brain --demo
  python -m tools.teach_optimus3 --brain ./my_op3_brain --device cpu
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.optimus3.prometheus_mind import PrometheusMind
from experiments.optimus3.world_composition import GEN1_TASKS
from experiments.optimus3.world_python_tasks import get_all_python_tasks


def _load_or_create(brain_dir: Path, device: torch.device, seed: int) -> PrometheusMind:
    if (brain_dir / "manifest.json").is_file() and (brain_dir / "weights.pt").is_file():
        return PrometheusMind.load_brain(brain_dir, device=device)
    return PrometheusMind(device=device, seed=seed)


def _find_task(task_id: str) -> Any | None:
    for stage_tasks in get_all_python_tasks().values():
        for t in stage_tasks:
            if t.task_id == task_id:
                return t
    return None


def run_demo(brain_dir: Path, device: torch.device, seed: int) -> dict[str, Any]:
    """Run a deterministic end-to-end persistent teaching demonstration."""
    mind = _load_or_create(brain_dir, device, seed)
    tasks = get_all_python_tasks()

    # 1. Solve & promote a real Python task (train primitive policy first if fresh)
    if not mind.code_mind.policy.base_consolidated:
        mind.code_mind.train_primitive_policy(n_dreams=180, epochs=35)
    c1_task = tasks["C1"][0]
    synth = mind.code_mind.solve_synthesis_task(c1_task, budget=64, use_library=False, use_neural=True)
    promoted_name = None
    if synth["solved_visible"] and synth["code"]:
        promoted_name = f"taught_{c1_task.task_id}"
        mind.code_mind.promote_to_library(
            name=promoted_name,
            code_str=synth["code"],
            in_type=c1_task.input_type,
            out_type=c1_task.output_type,
            parents=synth["pipeline"],
            depth=len(synth["pipeline"]),
            verified_score=1.0 if synth["solved_hidden"] else 0.0,
        )

    # 2. Debug a real buggy Python program from its sandbox traceback
    c3_task = tasks["C3"][0]
    mind.code_mind.train_debug_policy_self_supervised(epochs=40)
    dbg = mind.code_mind.debug_program(c3_task, budget=12, use_neural=True)

    # 3. Run a compact Wake-Sleep latent DAG abstraction cycle
    sample_progs = [list(t.primitive_seq) for t in GEN1_TASKS[:8]]
    sleep_res = mind.wake_sleep.sleep_abstract_and_dream(
        sample_progs,
        max_new_macros=2,
        min_pair_count=2,
        run_dreaming=True,
        dream_steps=40,
        device=device,
        seed=seed,
    )

    mind.lifecycle_log.append(
        {
            "event": "teach_demo",
            "promoted_python_helper": promoted_name,
            "debugged_task": c3_task.task_id,
            "debug_hidden_passed": bool(dbg["solved_hidden"]),
            "macros_added": len(sleep_res.get("new_macros", [])),
        }
    )
    receipt = mind.save_brain(brain_dir)
    reloaded = PrometheusMind.load_brain(brain_dir, device=device)

    summary = {
        "mode": "demo",
        "brain_dir": str(brain_dir),
        "weights_sha256": receipt["weights_sha256"],
        "python_synthesis": {
            "task_id": c1_task.task_id,
            "solved_hidden": bool(synth["solved_hidden"]),
            "promoted_helper": promoted_name,
            "evals_used": int(synth["evals_used"]),
        },
        "python_debug": {
            "task_id": c3_task.task_id,
            "solved_hidden": bool(dbg["solved_hidden"]),
            "repair_operator": dbg["repair_operator"],
            "sandbox_calls": int(dbg["sandbox_calls"]),
            "initial_errors": dbg["initial_errors"],
        },
        "wake_sleep_macros_total": len(reloaded.wake_sleep.invented_macros),
        "reloaded_status": reloaded.status(),
    }
    print(json.dumps(summary, indent=2))
    return summary


def run_interactive(brain_dir: Path, device: torch.device, seed: int) -> None:
    mind = _load_or_create(brain_dir, device, seed)
    print(
        f"[Optimus-3 / PrometheusMind] Loaded brain from {brain_dir} "
        f"(skills={len(mind.skill_registry)}, device={device})"
    )
    print("Commands: status | skills | teach-code <task_id> | debug <task_id> | sleep | query-noisy | save | quit")
    while True:
        try:
            line = input("optimus3> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        parts = line.split()
        cmd = parts[0].lower()
        if cmd in ("quit", "exit"):
            break
        if cmd == "status":
            print(json.dumps(mind.status(), indent=2))
        elif cmd == "skills":
            mind.sync_skill_registry()
            for sid, rec in sorted(mind.skill_registry.items()):
                print(f"  [{rec.domain}] {sid} (depth={rec.depth}): {rec.expression}")
        elif cmd == "teach-code" and len(parts) >= 2:
            task = _find_task(parts[1])
            if task is None:
                print(f"Unknown task_id: {parts[1]}")
                continue
            r = mind.code_mind.solve_synthesis_task(task, budget=96, use_library=True, use_neural=True)
            print(json.dumps({k: r[k] for k in ("task_id", "solved_visible", "solved_hidden", "pipeline", "evals_used")}, indent=2))
            if r["solved_visible"] and r["code"]:
                mind.code_mind.promote_to_library(
                    name=f"taught_{task.task_id}",
                    code_str=r["code"],
                    in_type=task.input_type,
                    out_type=task.output_type,
                    parents=r["pipeline"],
                    depth=len(r["pipeline"]),
                    verified_score=1.0 if r["solved_hidden"] else 0.0,
                )
        elif cmd == "debug" and len(parts) >= 2:
            task = _find_task(parts[1])
            if task is None or not task.buggy_starter:
                print(f"Unknown debug task_id: {parts[1]}")
                continue
            r = mind.code_mind.debug_program(task, budget=16, use_neural=True)
            print(json.dumps(r, indent=2))
        elif cmd == "sleep":
            res = mind.wake_sleep.sleep_abstract_and_dream(
                [list(t.primitive_seq) for t in GEN1_TASKS[:12]],
                max_new_macros=2,
                min_pair_count=2,
                run_dreaming=True,
                dream_steps=60,
                device=device,
                seed=seed,
            )
            print(json.dumps({"macros_total": len(mind.wake_sleep.invented_macros), "summary": str(res.get("new_macros", []))}, indent=2))
        elif cmd == "query-noisy":
            ox = [0, 2]
            oy = [3, 7]
            qx = mind.epistemic.active_learner.select_query_eig(ox, oy, device)
            print(json.dumps({"obs_x": ox, "obs_y": oy, "next_query_x": int(qx)}, indent=2))
        elif cmd == "save":
            print(json.dumps(mind.save_brain(brain_dir), indent=2))
        else:
            print(f"Unrecognized command: {line}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Persistent Teaching Console for ANRQ · Optimus-3 (PrometheusMind)")
    parser.add_argument("--brain", type=str, required=True, help="Directory for persistent brain state")
    parser.add_argument("--device", type=str, default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--seed", type=int, default=701)
    parser.add_argument("--demo", action="store_true", help="Run non-interactive end-to-end teaching demo")
    args = parser.parse_args()

    dev = torch.device("cuda:0" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    bdir = Path(args.brain)
    if args.demo:
        run_demo(bdir, dev, args.seed)
    else:
        run_interactive(bdir, dev, args.seed)


if __name__ == "__main__":
    main()
