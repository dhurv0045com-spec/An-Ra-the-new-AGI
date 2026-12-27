"""Import the six saved skills, acquire ten more, retest every task at every boundary."""

import json
import shutil
import sys
from pathlib import Path

import torch

from .xavier14 import Xavier14
from .xavier14_neural import Neural14
from .xavier14_parallel import accelerate
from .xavier14_store import SkillStore
from .xavier14_train import gate


def run(source, raw, out):
    out.mkdir(parents=True)
    report = {}
    gate(accelerate(Xavier14.load(raw, "cuda")), out, report, "storage")
    store = SkillStore(out / "skills", "cuda")
    legacy = Neural14.load(source, "cuda")
    g = torch.Generator().manual_seed(14312)
    tasks = {}
    for key in legacy.online.bank:
        inputs = torch.rand((512, 3), generator=g) * 2 - 1
        tasks[key] = (inputs, legacy.online.predict(key, inputs).cpu())
    store.import_bank(legacy.online)
    del legacy
    report["imported"] = list(tasks)
    report["new"] = {}
    report["rechecks"] = 0

    def check(bank):
        for key, (x, y) in tasks.items():
            assert torch.equal(bank.predict(key, x).cpu(), y), key
            assert len(bank.cache) <= 8
            report["rechecks"] += 1

    check(store)
    for i in range(10):
        n = 3 + i % 3
        pool = torch.rand((1024, n), generator=g) * 2 - 1
        test = torch.rand((512, n), generator=g) * 2 - 1
        coeff = torch.randn(n, generator=g)
        coeff /= coeff.norm()

        def observe(x, w=coeff, j=i):
            signal = x @ w.to(x.device)
            return torch.sin((1.4 + j * 0.08) * signal) + 0.2 * x[:, 0] * x[:, 1]

        key = "field_" + str(i)
        r = store.discover(key, pool, observe, budget=256, seed=15520 + i)
        if r["status"] == "accepted":
            pred = store.predict(key, test).cpu()
            gold = observe(test)
            r["test_relative_mse"] = float((pred - gold).square().mean() / gold.var())
            tasks[key] = test, pred
        print(key, r, flush=True)
        report["new"][key] = r
        check(store)
    report["noise"] = store.discover(
        "noise", pool, lambda x: torch.rand(len(x), generator=g), budget=256
    )
    report["duplicate"] = store.discover("field_0", pool, None)
    assert report["noise"]["status"] == "rejected"
    assert report["duplicate"]["status"] == "protected"
    report.update(
        count=len(tasks),
        loads=store.loads,
        evictions=store.evictions,
        limit=store.limit,
    )
    del store
    check(SkillStore(out / "skills", "cuda"))
    report["bytes"] = sum(p.stat().st_size for p in (out / "skills").iterdir())
    (out / "retention.json").write_text(json.dumps(report, indent=2) + "\n")
    shutil.make_archive(str(out / "skills"), "zip", out / "skills")
    print("retained", len(tasks), report["rechecks"], flush=True)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
