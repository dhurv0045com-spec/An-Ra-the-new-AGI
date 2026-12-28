from collections import Counter
import json

import numpy as np
from experiments import (
    dia35,
    dia36,
    dia37,
    dia38,
    dia39,
    dia40 as d,
    dia40_rank as ranker,
)
from experiments.dia33 import LEAVES
from tools.train_dia40 import fit


def test_fresh_worlds():
    seen = {nodes[-1][2] for nodes in dia35.targets().values()}
    for study in (dia36, dia37, dia38, dia39):
        seen.update(t for _, _, t in study.targets().values())
    assert len({t for _, _, t in d.targets().values()} - seen) == 225
    for cohort in ("study", "repeat", "smoke"):
        for panel in d.PANELS:
            seeds = d.seeds(panel, cohort)
            assert Counter(d.corruption(s)[0] for s in seeds) == {
                i: len(seeds) // 3 for i in range(1, 4)
            }
    plan = d.design("a" * 40, "study")
    assert len(plan["jobs"]) == 432 and len(plan["spec"]["contrasts"]) == 3


def test_calibration_optimizer():
    # With two scores separated by w, the unit-penalty optimum solves w=1/(1+exp(w)).
    x = np.array([[0.0], [1.0]])
    fit1 = fit([(x, 1, 1.0)])
    w = fit1["coefficients"][0]
    assert abs(w - 1 / (1 + np.exp(w))) < 1e-6
    assert np.allclose(fit([(x, 1, 0.75), (x, 1, 0.25)])["coefficients"], [w])
    model = json.loads(ranker.WEIGHTS.read_bytes())
    for name, vec in ranker.weights().items():
        assert vec.shape == (8,) and not vec.flags.writeable
        assert model[name]["gradient_max"] < 1e-6
        assert model[name]["final_loss"] < model[name]["initial_loss"]


def test_order_features_and_frozen_choice():
    menu = ranker.options(2, 2, [(2, 1), (3, 1), (4, 0)], LEAVES[:2], "1", "0", 5, 1)
    exprs, matrix = menu
    assert exprs == ("0", "1")
    assert matrix.tolist() == [[0, 1, 0, 0, 1, 0, 1, 0], [1, 0, 1, 0, 1, 1, 0, 0]]
    assert ranker.rank(menu)["guard"] == "0"
    assert ranker.rank(menu)["penalty"] == "0"
    assert ranker.rank(menu)["learned"] in exprs


def test_causality_and_resume():
    assert d.causal_probe()["max_future_leak"] == 0
    assert (
        d.resume_runner(12, None) == d.resume_runner(12, 6) == d.resume_runner(12, 10)
    )


def test_matched_guard_and_scores():
    rows = [d.trial(p, d.seeds(p, "smoke")[0]) for p in d.PANELS]
    for row in rows:
        xs = dia35.order(row["seed"])
        mask = sum(1 << x for x in xs[:32])
        for t, c in row["cases"].items():
            for b in ("good", "bad"):
                trial = c[b]
                assert set(trial["programs"]) == set(d.ARMS)
                assert c["good"]["x"] == c["bad"]["x"]
                h = [dict(x=x, y=y) for x, y in c["history"]] + [
                    dict(x=trial["x"], y=trial["y"])
                ]
                _, steps, _ = dia38.session(
                    mask, int(c["labels"], 16), xs[32:160], "guard", None, prior=h
                )
                assert steps[-1]["reviewed"] == trial["programs"]["guard"]
    report = d.summarize(rows)
    assert report["logical_fits"] == 180
    for v in report["primary"].values():
        for reg in d.REGIMES:
            group = v[reg]
            for a in d.ARMS:
                m = group[a]
                assert m["exact"] <= group["covered"] <= 3
                assert (
                    m["exact"] - group["guard"]["exact"] == m["repaired"] - m["damaged"]
                )
