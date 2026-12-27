"""New histories on the original symbolic learners. CPU only, separate from fitting."""

import time
import traceback
from collections import Counter
from pathlib import Path

from experiments.dia03 import (
    adaptive_study,
    arena,
    elastic_study,
    position_study,
    provisional_study,
    scholar_study,
    selector_study,
    transfer,
    trust_study,
)
from experiments.dia03.active import Forecast
from experiments.dia03.active_campaign import preflight
from experiments.dia03.active_study import independent_target, teach, world
from experiments.dia13 import TemporaryVotes, apply, mappings
from experiments.echo.train import atomic


def transfer_test(s):
    start, exact = transfer.educate(s)
    return {
        "education": exact,
        "tests": {
            kind: {
                mode: transfer.trial(start, w, s * 100, mode) for mode in transfer.ARMS
            }
            for kind, w in transfer.cases(s, "new").items()
        },
    }


def matched(prior, transcript):
    # Both arms read the same per-permutation predictions. Only the full arm
    # applies the miss mask. Count the complete enumeration exactly once.
    forecast = Forecast(prior)
    positive, full = Counter(), Counter()
    count = 0
    hits = [
        next((q for q, v in reply.items() if v == "1"), None) for _, reply in transcript
    ]
    for ids, rows in forecast.groups.items():
        for order, n in mappings(rows):
            count += 1
            predictions = [apply(x, order) for x, _ in transcript]
            good = all(
                q == hit or hit is None
                for q, hit in zip(predictions, hits, strict=True)
            )
            excluded = any(
                q in reply and reply[q] == "0"
                for q, (_, reply) in zip(predictions, transcript, strict=True)
            )
            if good:
                positive[order] += forecast.weights[ids] / n
                if not excluded:
                    full[order] += forecast.weights[ids] / n
    return positive, full, count


def paid(case, mode):
    def ask(x, qs):
        assert len(qs) == len(set(qs)) == 7 and sum(map(len, qs)) == 48
        truth = independent_target(x, case.orders[case.words.index(x)])
        return {q: str(int(q == truth)) for q in qs}

    steps, states = teach(case.prior, case.pool, ask, mode, False)
    transcript = [[p["word"], p["reply"]] for p in steps]
    gold = [case.answer(x) for x in case.test]

    def correct(learner):
        return sum(learner(x)[0] == y for x, y in zip(case.test, gold, strict=True))

    base = Forecast(states[-1])
    scores = {"baseline": correct(lambda x: base.predict(x)[0])}
    if mode == "within":
        # Cross-check both learners against a shared enumeration.
        positive = TemporaryVotes(case.prior, transcript, "positive")
        full = TemporaryVotes(case.prior, transcript, "all")
        p, f, n = matched(case.prior, transcript)
        assert (
            positive.examined == full.examined == n
            and p == positive.votes
            and f == full.votes
        )
        positive.votes, full.votes = p, f
        scores.update(
            positive=correct(positive.rank),
            all=correct(full.rank),
            examined=full.examined,
            fallback=full.fallback,
        )
    return {
        "scores": scores,
        "transcript": transcript,
        "prior": case.prior,
        "queries": case.test,
        "gold": gold,
    }


def suite(root, deadline):
    root.mkdir(parents=True, exist_ok=True)
    cases = {
        31000 + i * 100 + j: world(regime, 31000 + i * 100 + j)
        for i, regime in enumerate(
            ("rare", "rare", "recurring", "stable", "independent")
        )
        for j in range(64)
    }
    preflight(cases, root)

    def run(name, call):
        if time.monotonic() >= deadline:
            raise SystemExit(0)
        path = root / (name + ".json")
        if path.exists():
            return
        print(name, flush=True)
        try:
            begin = time.process_time()
            result = call()
            atomic(path, {"result": result, "cpu_seconds": time.process_time() - begin})
            (root / (name + ".error.json")).unlink(missing_ok=True)
        except Exception:  # noqa: BLE001 - isolate each historical study and preserve its traceback
            atomic(root / (name + ".error.json"), {"error": traceback.format_exc()})

    for j in range(6):
        s = 27000 + j
        run(
            f"DIA03-{s}",
            lambda s=s, j=j: [
                arena.challenge(s, o) for o in ([2, 3, 4, 5], [5, 4, 3, 2])
            ],
        )
        run(f"DIA04-{s}", lambda s=s, j=j: transfer_test(s))
        run(f"DIA07-{s}", lambda s=s, j=j: position_study.run(s, bool(s % 2), True))
        run(
            f"DIA09-{s}",
            lambda s=s, j=j: selector_study.study(
                s, 1, ("blocks", "shuffle", "independent")[j % 3]
            ),
        )
        run(
            f"DIA10-{s}",
            lambda s=s, j=j: adaptive_study.run(s, ("one", "two", "three")[j % 3]),
        )
        run(
            f"DIA11-{s}",
            lambda s=s, j=j: list(
                provisional_study.run(s, ("once", "returns", "three")[j % 3])
            ),
        )
        if j < 2:
            run(f"DIA05-{s}", lambda s=s, j=j: scholar_study.study(s * 10, bool(j)))
            run(f"DIA06-{s}", lambda s=s, j=j: trust_study.study(s * 10, 4, bool(j)))
            run(
                f"DIA08-{s}",
                lambda s=s, j=j: elastic_study.panel(s * 10, drift=bool(j)),
            )
    for seed, case in cases.items():
        run(
            f"DIA12-14-{seed}",
            lambda case=case: {m: paid(case, m) for m in ("within", "random", "hit")},
        )


if __name__ == "__main__":
    import sys

    suite(Path(sys.argv[1]), float(sys.argv[2]))
