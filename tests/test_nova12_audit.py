"""Fast tests. The original ZIP is not required."""

import re
import threading
from collections import OrderedDict
from types import SimpleNamespace

import pytest
import torch

from janus_nova_two.nova2_model import CausalFastDeltaKVBlock
from tools.nova12_lab import Lab
from tools.nova12_probes import diagnose_original, local_only, panels


def test_probes():
    samples = panels()
    assert samples == panels()
    assert sum(map(len, samples.values())) == 420
    for task, rows in samples.items():
        assert len({r["prompt"] for r in rows}) == len(rows)
        for r in rows:
            assert len(r["prompt"].encode()) <= 223
            assert r["gold"] in r["candidates"]
        if task != "direction":
            for a, b in zip(rows[::2], rows[1::2]):
                assert a["gold"] != b["gold"]
                assert a["candidates"] == b["candidates"]
                if task in {"distant", "recent", "renamed", "parity", "two_maps"}:
                    assert (
                        sum(
                            x != y
                            for x, y in zip(a["prompt"], b["prompt"], strict=True)
                        )
                        == 1
                    )
    for seed in (7, 19):
        assert list(diagnose_original(seed).values()) == [32, 32]


def test_independent_solutions():
    samples = panels()
    for task in ["recent", "distant", "renamed"]:
        for r in samples[task]:
            p = r["prompt"]
            writes = re.findall(r"([kv]\d)=(\d)", p)
            target = re.search(r"target=([kv]\d)", p)[1]
            assert dict(writes)[target] == r["gold"] != writes[-1][1]
    for e in samples["two_maps"]:
        a, b = [v.split(",") for v in re.findall(r"\[([0-3,]+)\]", e["prompt"])]
        x = int(re.search(r"Start at (\d)", e["prompt"])[1])
        assert b[int(a[x])] == e["gold"]
    for e in samples["parity"]:
        bits = re.search(r"x=([01]{64})", e["prompt"])[1]
        indices, inv = re.search(r"xor\(([\d,]+)\)\^([01])", e["prompt"]).groups()
        y = int(inv)
        for j in indices.split(","):
            y ^= int(bits[int(j)])
        assert str(y) == e["gold"]
    for a, b in zip(samples["adjacent"], samples["reordered"]):
        lines = b["prompt"].splitlines()
        lines[1] = "FACTS:" + "; ".join(sorted(lines[1][6:].split("; ")))
        assert "\n".join(lines) == a["prompt"]
        assert a["gold"] == b["gold"]


def test_local_kv_removes_earlier_inputs():
    torch.manual_seed(816)
    kv = CausalFastDeltaKVBlock(8, rank=4)
    x = torch.randn(2, 8, 8)
    y = x.clone()
    y[:, 0] += 3
    base = kv(x)
    assert not torch.equal(base[:, 1:], kv(y)[:, 1:])
    h = kv.register_forward_hook(local_only)
    try:
        assert torch.equal(kv(x)[:, 1:], kv(y)[:, 1:])
    finally:
        h.remove()
    assert torch.equal(base, kv(x))


def test_lab_validation_and_restoration():
    class Model:
        mode = None

        def set_ablation(self, mode):
            self.mode = mode

        def score_choices(self, p, c):
            if self.mode:
                raise RuntimeError("ablation failed")
            return [dict.fromkeys(c[0], -1.0)]

    lab = Lab.__new__(Lab)
    lab.campaign = SimpleNamespace(jobs={"m": {"arch": "nova2"}})
    lab.models = OrderedDict(m=Model())
    lab.lock = threading.Lock()
    lab.samples = panels()
    row = lab.samples["distant"][0]
    data = {
        "models": ["m", "m"],
        "prompt": row["prompt"],
        "choices": list(row["candidates"]),
    }
    assert lab.score(data)["gold"] == row["gold"]
    assert lab.score(dict(data, prompt="custom"))["gold"] is None
    for bad in [
        {"prompt": "é" * 112},
        {"choices": ["a", "a"]},
        {"choices": ["a", "b" * 32]},
        {"models": ["m", "../w"]},
    ]:
        with pytest.raises(ValueError):
            lab.score(dict(data, **bad))
    with pytest.raises(RuntimeError):
        lab.score(dict(data, ablate=True))
    assert lab.models["m"].mode is None
