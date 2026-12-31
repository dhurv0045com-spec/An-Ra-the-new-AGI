"""Synthetic controls for the Nova archive and intervention audit."""

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.nova.engine import compile_rule
from experiments.nova.model import Nova
from tools.nova_custody import inventory, exposure
from tools.nova_summary import paired
from tools.nova_receipts import exact_function, unique
from tools.nova_contribution import features, trial
from tools.nova_recheck import verify


def test_custody_rejects_false_digest():
    with zipfile.ZipFile(io.BytesIO(), "w") as z:
        z.writestr("fit.json", "{}")
        z.writestr(
            "INVENTORY.json",
            json.dumps({"fit.json": hashlib.sha256(b"false").hexdigest()}),
        )
        with pytest.raises(ValueError, match="fit.json"):
            inventory(z)


def test_exposure_requires_parent_and_exact_boundary():
    f = dict(tag=dict(begin=8, end=16), updates=8, total_updates=16)
    assert exposure(f, 8, "grown50") == 16
    with pytest.raises(ValueError):
        exposure(f, 8, "scratch50")
    with pytest.raises(ValueError):
        exposure(dict(f, total_updates=8), 8, "grown50")
    assert (
        exposure(dict(f, tag=dict(begin=0, end=8), total_updates=8), 8, "parent20") == 8
    )


def test_cluster_weight():
    assert paired([1, 1, 3, 3], [0, 0, 1, 1]) == paired([1, 3], [0, 1])


def test_leakage_and_duplicates():
    with pytest.raises(ValueError):
        unique([[1, 0]], 1, {bytes([1, 0])})
    with pytest.raises(ValueError):
        unique([[1], [1]], 2, set())


def test_truth_table_is_stronger_than_sample_score():
    x = (np.arange(64)[:, None] >> np.arange(6)) & 1
    p = compile_rule(x, x[:, :3].sum(1) % 2, [2, 0, 1, 5]).export()
    assert exact_function(p, "parity", list(range(6)))
    assert not exact_function(p, "parity4", list(range(6)))


def test_collision():
    a = features({})
    assert a[3]["base"] == a[4]["base"] == a[4]["third"] == 0
    assert a[3]["third"] == 8


def test_synthetic_active_and_refit():
    torch.set_num_threads(1)
    models = {f"compact{s}": Nova(8, 1).eval() for s in (6401, 6413)}
    for mode in (False, True):
        result = trial(models, 777787, "parity", 0.15, refit=mode)
        r = json.loads(json.dumps(result))
        verify(r, True)
        r["rows"]["symbolic"]["questions"][0][1] ^= 1
        with pytest.raises(ValueError, match="purchases"):
            verify(r, True)


def test_committed_counts_and_gates():
    data = json.loads(
        (Path(__file__).parents[1] / "Experiment Result/BALAH/NOVA69.json").read_text()
    )
    g = data["groups"]
    assert [g[k]["worlds"] for k in ("primary", "common", "tail")] == [88, 5082, 22]
    assert data["overlap"]["rows"] == 10362
    for panel in g.values():
        for arm, rows in panel["calibration"].items():
            assert rows[4][:2] == panel["scores"][arm][3:]
            d = panel["decisions"][arm]
            assert d["function_exact"] <= panel["scores"][arm][1]
            assert d["harmful"] + d["helpful"] <= d["accepted"]
    stages = data["custody"]["stage2"]
    assert [
        stages[k]["tests"]["G01"]
        for k in ("original", "lifetime_mixed", "half", "full")
    ] == ["FAIL", "FAIL", "PASS", "PASS"]
    assert not any(
        x["pass"] for rows in data["custody"]["growth"].values() for x in rows
    )
