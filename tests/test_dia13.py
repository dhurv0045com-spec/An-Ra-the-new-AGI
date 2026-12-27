from copy import deepcopy
from itertools import permutations

import pytest

from experiments.dia03.active import Forecast
from experiments.dia03.active_study import teach, world
from experiments.dia03.positions import arrangements
from experiments.dia13 import TemporaryVotes, apply, mappings


def test_group_matches_exhaustive():
    rows = [("rrssrs", "ssrrsr"), ("rsrsrs", "srsrsr")]
    expected = {
        p for p in permutations(range(6)) if all(apply(x, p) == y for x, y in rows)
    }
    assert expected
    assert dict(mappings(rows)) == dict.fromkeys(expected, len(expected))


def fixture():
    case = world("rare", 130001)
    transcript = [
        (x, {"": "0", **dict.fromkeys(arrangements(x)[:6], "0")}) for x in case.pool[:3]
    ]
    return case, transcript


def test_all_misses_remove_only_contradicted_votes():
    case, transcript = fixture()
    prior = case.prior
    before = deepcopy((prior, transcript))
    positive = TemporaryVotes(prior, transcript, "positive")
    full = TemporaryVotes(prior, transcript, "all")
    assert 0 < len(full.votes) < len(positive.votes)
    assert full.votes == {
        p: w
        for p, w in positive.votes.items()
        if all(apply(x, p) not in replies for x, replies in transcript)
    }
    assert (prior, transcript) == before
    assert set(full.rank(case.test[0])) == set(arrangements(case.test[0]))


def test_impossible_replies_fall_back():
    case, transcript = fixture()
    x = transcript[0][0]
    flipped = x.translate(str.maketrans("rs", "sr"))
    transcript[1] = (
        flipped,
        {"": "0", **dict.fromkeys(arrangements(flipped)[:6], "0")},
    )
    transcript[0][1][arrangements(x)[0]] = "1"
    transcript[1][1][arrangements(flipped)[0]] = "1"
    full = TemporaryVotes(case.prior, transcript, "all")
    assert full.fallback
    assert full.rank(x) == TemporaryVotes(case.prior, transcript, "baseline").rank(x)


def test_fixed_paid_transcript_matches_original():
    case = world("recurring", 130002)

    def ask(x, guesses):
        return {g: str(int(g == case.answer(x))) for g in guesses}

    steps, states = teach(case.prior, case.pool, ask, "within", False)
    transcript = [(s["word"], s["reply"]) for s in steps]
    baseline = TemporaryVotes(case.prior, transcript, "baseline")
    reference = Forecast(states[-1])
    assert all(baseline.rank(x) == reference.predict(x)[0] for x in case.test)
    transcript[0][1].pop("")
    with pytest.raises(ValueError, match="binary transcript"):
        TemporaryVotes(case.prior, transcript, "all")


def test_paired_trial_and_resampling():
    from experiments.dia13_study import compare, trial

    record = trial(world("rare", 130004))
    assert len(record["transcript"]) == 3
    assert len({r["inactive_correct"] for r in record["arms"].values()}) == 1
    assert all(len(r["first"]) == 8 for r in record["arms"].values())
    rows = [{"all": {"correct": 3}, "positive": {"correct": 2}}] * 2
    assert compare(rows, "positive")["interval_pp"] == [12.5, 12.5]
