"""Independent checks for variable-count inference."""

import json
from itertools import permutations
from math import factorial, prod

import pytest

from experiments.dia03.adaptive_groups import AdaptiveGroups, hypotheses


def test_three_incompatible_observations_need_three_groups():
    rows = [("srr", "rrs"), ("srr", "rsr"), ("srr", "srr")]
    beam = hypotheses(rows)
    assert len(beam) == 1 and len(beam[0][1]) == 3
    assert beam[0][0] == pytest.approx(1 / 27)


def test_matches_exact_three_row_partition_scores():
    rows = [("rsrs", "srsr"), ("rrss", "ssrr"), ("rsrs", "rsrs")]

    def score(ids):
        valid = sum(
            all("".join(rows[i][0][j] for j in order) == rows[i][1] for i in ids)
            for order in permutations(range(4))
        )
        return factorial(len(ids) - 1) * valid / factorial(4)

    expected = {}
    for split in [
        ((0, 1, 2),),
        ((0, 1), (2,)),
        ((0, 2), (1,)),
        ((0,), (1, 2)),
        ((0,), (1,), (2,)),
    ]:
        weight = prod(score(ids) for ids in split)
        if weight:
            expected[split] = weight
    assert {groups: w for w, groups in hypotheses(rows)} == pytest.approx(expected)
    assert len(hypotheses(rows, width=1)) == 1


def test_restore_and_reconsideration():
    learner = AdaptiveGroups([("srr", "rrs"), ("srr", "rsr"), ("srr", "srr")])
    result = learner.rank("rsr", "adaptive")
    assert learner.best_count == 3
    fresh = AdaptiveGroups(json.loads(json.dumps(learner.examples)))
    assert fresh.rank("rsr", "adaptive") == result
    learner.examples.pop()
    learner.rank("rsr", "adaptive")
    assert learner.best_count == 2
    assert set(result) == {"srr", "rrs", "rsr"}
