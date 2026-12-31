import json
import random
import tempfile
from pathlib import Path

from make_tools import build
from tool_registry import BASE, Registry
from tool_search import Clarify, choose
from transfer_discovery import NEW, ref


def main():
    result = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        rng = random.Random(7301)
        build(root, {f"k{rng.getrandbits(28):x}": pair for pair in NEW})
        reg = Registry(root)
        src = ("aB.C+z@T_u-2#", "  Wo#rld -_@.q+ ", "ÉTÉ++ .@-_#  ", " b--a@U_+#.")
        check = (
            "a",
            "FOO@o",
            "_+-#",
            "Δ.#.",
            "  ",
            " 09X #",
            "s+S@.-",
            "Z#z",
            " #A.B_",
            "x#",
            "",
            "D-E",
        )
        new = (
            " -B#",
            "a.b.c",
            "_Hi-",
            "09+-/",
            "a ##. B",
            "_@.F",
            "-@@+",
            " -_#",
            "x_ -",
            "5 5.5",
        )
        for trial in json.loads((BASE / "discovery_transfer.json").read_text())[
            "trials"
        ]:
            seq = trial["target"]
            data = src
            record = {"target": seq, "questions": 0}
            for i in range(3):
                try:
                    plan, _, _ = choose(
                        reg, data, tuple(ref(seq, s) for s in data), check
                    )
                    record["correct"] = reg.apply(plan, new) == tuple(
                        ref(seq, s) for s in new
                    )
                    break
                except Clarify as q:
                    if i == 2:
                        break
                    data += (q.row,)
                    record["questions"] += 1
                except ValueError:
                    break
            result.append(record)
    stats = dict(
        autonomous_correct=sum(
            r.get("correct") is True and not r["questions"] for r in result
        ),
        automatic_wrong=sum(
            r.get("correct") is False and not r["questions"] for r in result
        ),
        asked=sum(bool(r["questions"]) for r in result),
        correct=sum(r.get("correct") is True for r in result),
        wrong=sum(r.get("correct") is False for r in result),
        abstain=sum("correct" not in r for r in result),
    )
    print(stats)
    (BASE / "discovery_recheck.json").write_text(
        json.dumps({"metrics": stats, "records": result}, indent=2)
    )


if __name__ == "__main__":
    main()
