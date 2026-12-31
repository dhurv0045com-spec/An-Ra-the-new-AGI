"""Black box generalization, exact tests on new inputs, and sequential skill retention."""

import itertools
import json
import random
import tempfile
from pathlib import Path

import torch

from make_tools import build
from tool_registry import BASE, Registry
from tool_search import Search, Skills

# None of these module files are built during training.
SPECS = [(32, 45), (46, 95), ((48, 57), None), (95, 32), (35, None), (47, 46)]
CASES = [
    ("  StAR 4_Foo.b#ar  ", "  Z7z.#/réD_Tree  ", " OoP# 9_a.b/  "),
    ("  Ab1 #c_D.é/a ", " #42_x Ya.Z/  ", "  b_a/Z.4#  "),
]
CHECK = (
    "  R2D2 #_d.S/a   ",
    "a.is#  A7_9/",
    "Z.x",
    "TÉST_33/ok",
    " #hi  ",
    "000",
    "a  b",
    "  Y/x.4_ #",
    "",
)


def reference(s, k):
    if k == 0:
        return s.replace(" ", "-")
    if k == 1:
        return s.replace(".", "_")
    if k == 2:
        return s.translate(str.maketrans("", "", "0123456789"))
    if k == 3:
        return s.replace("_", " ")
    if k == 4:
        return s.replace("#", "")
    if k == 5:
        return s.replace("/", ".")


def truth(seq, s):
    s = s.strip()
    for k in seq[:-1]:
        s = reference(s, k)
    if seq[-1] == 0:
        return s.lower()
    if seq[-1] == 1:
        return s.upper()
    return s[::-1]


def main():
    rng = random.Random(327)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        plugins = root / "plugins"
        skills = Skills(root / "memory")
        reg = Registry(plugins)
        baseline = []
        for fn in (
            str.lower,
            str.upper,
            str.strip,
            str.title,
            lambda s: s[::-1],
            lambda s: s.strip().upper(),
        ):
            src = CASES[0] + ("FuN 12",)
            goal = tuple(map(fn, src))
            path = Search(reg).solve(src, goal)
            assert reg.apply(path, CHECK) == tuple(map(fn, CHECK))
            skills.keep(reg, path)
            baseline.append(path)
        before = skills.read()
        build(plugins, {"p" + str(rng.randrange(10**7)): spec for spec in SPECS})
        reg = Registry(plugins)
        pool = []
        for length in (1, 2, 3):
            choices = [i for i in itertools.permutations(range(6), length)]
            rng.shuffle(choices)
            for seq in choices[:12]:
                for end in (0, 1, 2):
                    pool.append(seq + (end,))
        rng.shuffle(pool)
        trials = []
        for i, seq in enumerate(pool):
            src = CASES[i % 2]
            target = tuple(truth(seq, s) for s in src)
            ref = tuple(truth(seq, s) for s in CHECK)
            rec = {"generator": seq}
            for mode in ("neural", "blind", "distance"):
                engine = Search(reg, mode=mode)
                try:
                    path = engine.solve(src, target)
                    exact = reg.apply(path, CHECK) == ref
                    rec[mode] = dict(
                        found=True, exact=exact, probes=engine.probes, path=path
                    )
                    if exact and mode == "neural":
                        skills.keep(reg, path)
                except ValueError:
                    rec[mode] = dict(found=False, exact=False, probes=engine.probes)
            trials.append(rec)
            if i % 15 == 0:
                print(i, len(pool), flush=True)
        reg = Registry(plugins)
        recalled = Skills(root / "memory")
        retained = list(recalled.recall(reg))
        result = dict(
            gpu=torch.cuda.get_device_name(),
            new_plugins=len(SPECS),
            registered=len(reg.tools),
            before=len(before),
            after=len(retained),
            unchanged=sum(r in recalled.read() for r in before),
            old_behaviors=sum(p in retained for p in baseline),
            trials=len(trials),
        )
        for mode in ("neural", "blind", "distance"):
            result[mode] = {
                k: sum(r[mode][k] for r in trials) for k in ("found", "exact", "probes")
            }
        print(result)
        (BASE / "discovery_results.json").write_text(
            json.dumps(dict(results=result, trials=trials), indent=2)
        )


if __name__ == "__main__":
    main()
