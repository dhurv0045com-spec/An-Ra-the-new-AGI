from collections import defaultdict

import pytest
from experiments import dia33, dia34, dia35, dia36, dia37


def test_fresh():
    old = {node[-1][2] for node in dia35.targets().values()} | {
        t for _, _, t in dia36.targets().values()
    }
    assert len({t for _, _, t in dia37.targets().values()} - old) == 204
    plan = dia37.design("a" * 40, "study")
    assert len(plan["jobs"]) == 384
    assert plan["spec"]["seeds"][0] == 810000


def scalar(mask, labels, purchases, node, arm):
    _, used, table = node
    costs = []
    for size, rests in zip(dia36.SIZES, dia36.complements(used)):
        if size < used.bit_count():
            continue
        for rest in rests:
            groups = defaultdict(lambda: [0, 0])
            for x in range(256):
                if mask >> x & 1:
                    weight = 3 if arm == "trust" and purchases >> x & 1 else 1
                    groups[x & rest, table >> x & 1][labels >> x & 1] += weight
            count = sum(
                a * b if arm == "flex" else min(a, b) for a, b in groups.values()
            )
            costs.append(2 * count + size)
    return min(costs)


def test_packed_costs():
    _, _, mask, labels, pool, _ = dia37.world("six", 822000)
    purchases = dia34.bits(pool[:12])
    labels |= dia34.bits(pool[:4])
    mask |= purchases
    nodes = dia33.PAIRS[::11]
    for size in range(2, 6):
        for arm in dia37.ARMS[:3]:
            actual = dia37.scorer(mask, labels, purchases, arm)(nodes)
            assert actual == [
                scalar(mask, labels, purchases, node, arm) for node in nodes
            ]
            if arm == "flex":
                assert actual == [v[2] for v in dia36.pair_scorer(mask, labels)(nodes)]
        nodes = [
            dia33.join(
                node, next(leaf for leaf in dia33.LEAVES if not leaf[1] & node[1]), "^"
            )
            for node in nodes
        ]
    with pytest.raises(ValueError):
        dia37.scorer(1, 2, 0, "flex")
    with pytest.raises(ValueError):
        dia37.scorer(1, 0, 2, "repair")


@pytest.mark.parametrize("panel", dia37.PANELS)
def test_trial(panel):
    seed = dia37.seeds(panel, "smoke")[0]
    r = dia37.trial(panel, seed)
    _, gold, initial, _, pool, test = dia37.world(panel, seed)
    purchased = int(r["purchased"], 16)
    mask = int(r["mask"], 16)
    assert (
        mask == initial | purchased
        and mask.bit_count() == 36
        and purchased == dia34.bits(pool[:12])
    )
    assert not mask & dia34.bits(test)
    for name, data in r["cases"].items():
        labels = int(data["labels"], 16)
        diff = (gold & mask) ^ labels
        assert (diff & initial).bit_count() == 2 * (name == "initial")
        assert (diff & purchased).bit_count() == 2 * (name == "purchased")
        arms = data["outcomes"]
        assert arms["flex"]["program"] == dia36.search(mask, labels)[0][0]
        assert arms["rerank"]["offered"] == arms["trust"]["offered"]
        for v in arms.values():
            assert v["proposals"] == 5420
            assert v["correct"] == sum(
                dia33.execute(v["program"], x) == (gold >> x & 1) for x in test
            )
            assert v["exact"] <= v["offered"]


def test_resume():
    assert dia37.causal_probe()["max_future_leak"] == 0
    assert dia37.resume_runner(12, 6) == dia37.resume_runner(12, None)


def test_active_query_chronology():
    from tools.query_dia37 import interview

    seed = 822000
    xs = dia35.order(seed)
    gold = dia37.targets()["six", seed][2]
    m = dia34.bits(xs[:32])
    bought = dia34.bits(xs[24:32])

    def attempt(change):
        seen = []

        def answer(x):
            seen.append(x)
            return (gold >> x & 1) ^ int(len(seen) >= change)

        h, final, union = interview(m, gold & m, bought, xs[32:160], answer)
        assert [q["x"] for q in h] == seen
        assert len(set(seen)) == 4 and set(seen) <= set(xs[32:160])
        assert final[2] <= union[2] and final[1] == union[1] == 27100
        return seen

    normal = attempt(5)
    for k in (1, 2, 4):
        assert normal[:k] == attempt(k)[:k]
    with pytest.raises(ValueError):
        interview(m, gold & m, bought, xs[31:160], lambda x: 0)
