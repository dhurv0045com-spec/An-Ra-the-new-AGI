import pytest

from experiments.v9.data import pairs, training
from experiments.v9.scoring import oracle
from experiments.x9.data import x9_training_batch


def test_training_contract():
    for seed in (41, 73, 109, 151, 197):
        for step in range(16):
            original = x9_training_batch(seed, step, recipe="metacog_voi_active", batch_size=8)
            for schedule in ("S0", "S1", "fixed", "variable"):
                voi, comp = training(seed, step, schedule)
                assert len(voi) == 4 and comp == original[1::2]
                if schedule == "S0":
                    assert voi == original[::2]
                for case in voi:
                    values = oracle(case["prompt"])
                    assert case["target"] == max(values, key=values.get)


@pytest.mark.parametrize("stakes", [False, True])
def test_distinct_worlds_and_actual_interventions(stakes):
    seen = set()
    for split, n in (("dev",8), ("validation",40), ("confirm",192)):
        items = pairs(split, stakes, n, 23456)
        assert len({x["parent"] for x in items}) == 4*n
        for item in items:
            a, b = item["cases"]
            assert (a["target"] == b["target"]) == (item["family"] == "high_cost_dominated")
            for row in (a, b):
                assert row["world"] not in seen
                seen.add(row["world"])
                assert row["world"][1] in ((75,150,300) if stakes else (100,))
                values = oracle(row["prompt"])
                assert max(values, key=values.get) == row["target"]
