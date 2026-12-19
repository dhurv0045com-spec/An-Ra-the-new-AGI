"""CPU interrupted-resume parity for representative trainable jobs in each block."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import tempfile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "campaign"))
import acquire, operators, memory_screen, decision, historical_graft
from recovery import Recovery


class Interrupted(Exception):
    pass


class BaseLog:
    def __init__(self, job, device, folder):
        self.job, self.device, self.folder = job, device, folder
        self.logs = []
        self.reached = set()

    def bind(self, module, predict, **kwargs):
        self.module = module
        self.initial = hashlib.sha256(b"".join(
            p.detach().cpu().numpy().tobytes() for p in module.parameters())).hexdigest()

    def __call__(self, step, **metrics):
        self.logs.append(dict(step=int(step), **metrics))


class TestLog(Recovery, BaseLog):
    def __init__(self, job, folder, interrupt=False):
        super().__init__(job, "cpu", folder)
        self.interval = 1
        self.interrupt = interrupt

    def checkpoint(self, step, *args, **kwargs):
        super().checkpoint(step, *args, **kwargs)
        if self.interrupt and step == 2:
            raise Interrupted()


def execute(job, folder, interrupt=False):
    folder.mkdir(parents=True, exist_ok=True)
    random.seed(job["init_seed"])
    np.random.seed(job["init_seed"])
    torch.manual_seed(job["init_seed"])
    log = TestLog(job, folder, interrupt)
    block = job["block_id"]
    backend = {"acquire": acquire, "E01": operators, "E02": operators,
        "E03": operators, "E04": memory_screen, "E05": memory_screen,
        "E06": decision, "X6": historical_graft}[block.split("-")[0]]
    os.environ["ANRA_OPERATOR_TINY"] = "1"
    args = (job["architecture"], job["init_seed"], 4, "cpu",
            "tiny" if block in ("acquire", "X6") else job["scale"], log)
    result = backend.run(*args) if backend is decision else backend.run(block, *args)
    return result, log


def check(job):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        full, _ = execute(job, root / "full")
        try:
            execute(job, root / "resume", interrupt=True)
        except Interrupted:
            pass
        else:
            raise AssertionError("No checkpoint interruption")
        resumed, log = execute(job, root / "resume")
        assert log.cursor == 2, log.cursor
        a, _, weights_a = full
        b, _, weights_b = resumed
        assert weights_a.keys() == weights_b.keys()
        for key in weights_a:
            assert torch.equal(weights_a[key], weights_b[key]), f"weight {key}"
        # Wall-clock measurements are inherently different on a resumed process.
        for key in a:
            if "ms" not in key and "second" not in key and "throughput" not in key:
                assert a[key] == b[key], f"metric {key}: {a[key]} != {b[key]}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--blocks", nargs="*")
    args = parser.parse_args()
    torch.set_num_threads(1)
    plan = json.loads((HERE / "development_plan.json").read_bytes())
    chosen = {"E06": "factored_dp", "E06-large": "factored_dp"}
    blocks = sorted({j["block_id"] for j in plan["jobs"]})
    failures = []
    for block in blocks:
        if args.blocks and block not in args.blocks:
            continue
        jobs = [j for j in plan["jobs"] if j["block_id"] == block and j["init_seed"] == 7]
        job = next((j for j in jobs if j["architecture"] == chosen.get(block)), jobs[0])
        try:
            check(job)
            print("PASS", block, job["architecture"], flush=True)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            failures.append(block)
            print("FAIL", block, repr(exc), flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
