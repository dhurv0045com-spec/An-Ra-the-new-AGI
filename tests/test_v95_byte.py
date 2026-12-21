import copy

import pytest

from anra_v5.elendril.representation import UTF8
from experiments.v95 import byte
from experiments.x9.data import canonical_bucket, public_oracle_solve


def test_panel_and_replay(monkeypatch):
    panel = byte._panel(601, True)
    assert len(panel) == 10
    assert {r["depth"] for r in panel} == set(range(8, 13))
    assert len({r["canonical_key"] for r in panel}) == len(panel)
    assert all(canonical_bucket(r["canonical_key"]) != "train" for r in panel)
    assert not (
        {r["canonical_key"] for r in panel}
        & {r["canonical_key"] for r in byte.scaling._depth_panel(601, 2)}
    )
    monkeypatch.setattr(byte.scaling, "replay", lambda result: {"original": 0.25})
    tokens = [
        [*UTF8.encode(public_oracle_solve(r["prompt"])), UTF8.eos_id] for r in panel
    ]
    result = {
        "seed": 601,
        "decision": {"worlds": [1, 2, 3, 4]},
        "v95_long": {"panel": panel, "tokens": tokens},
    }
    scores = byte.replay(result)
    assert scores["original"] == 0.25 and scores["v95_long"] == 1
    bad = copy.deepcopy(result)
    bad["v95_long"]["tokens"][0] = []
    with pytest.raises(ValueError):
        byte.replay(bad)
    bad = copy.deepcopy(result)
    bad["v95_long"]["panel"][0]["target"] = "corrupted"
    with pytest.raises(ValueError):
        byte.replay(bad)
