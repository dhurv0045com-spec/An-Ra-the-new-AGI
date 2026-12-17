"""Frozen Y11 estimands and prediction-level replay."""

import math

import jax
import jax.numpy as j
import numpy as np

from anra_v5.palantiri import tpu

from . import data as d
from . import model

STEPS = math.ceil(20 * model.count() / (d.BATCH * d.LENGTH))
JOBS = {
    f"{arm}-{seed}": {"arm": arm, "seed": seed, "strength": bias, "steps": STEPS}
    for seed in d.SEEDS
    for arm, bias in (("plain", 0.0), ("induction", 3.0))
}


def objective(params, x, strength):
    logits = model.logits(params, x[:, :-1], strength)
    logp = jax.nn.log_softmax(logits)
    ce = -j.take_along_axis(logp, x[:, 1:, None], axis=-1)[..., 0]
    answers = ce[:, 98::4].mean()
    return (ce.mean() * 128 + 7 * 8 * answers) / 184, answers


def state(seed, tiny=False):
    p = model.init(seed, tiny)
    if sum(x.size for x in jax.tree_util.tree_leaves(p)) != model.count(tiny):
        raise ValueError("parameter count mismatch")
    zeros = jax.tree_util.tree_map(j.zeros_like, p)
    return p, zeros, zeros


def infer(params, x, bias, index):
    return model.logits(params, x, bias)[:, index].argmax(-1)


predict = jax.pmap(infer, in_axes=(0, 0, None, None))


def score(params, path, job, n=256, bs=512):
    weights = jax.pmap(lambda p: p)(tpu.replicate(params))
    records = {}
    for depth in d.PANELS:
        for view in d.VIEWS:
            x, y = d.panel(depth, view, n)
            if not np.array_equal(d.oracle(x), y):
                raise ValueError("invalid counterfactual")
            index = min(98, x.shape[-1] - 1)
            flat = np.pad(x.reshape(-1, x.shape[-1]), ((0, 0), (0, 128 - x.shape[-1])))
            for mode, bias in (
                ("native", job["strength"]),
                ("toggle", 3.0 - job["strength"]),
                ("anti", -3.0),
            ):
                if view != "random" and mode != "native":
                    continue
                predictions = [
                    np.asarray(
                        predict(weights, tpu.shard(flat[i : i + bs]), bias, index)
                    ).reshape(-1)
                    for i in range(0, len(flat), bs)
                ]
                records[f"{depth}-{view}-{mode}"] = (
                    np.concatenate(predictions).reshape(y.shape).astype(np.uint8)
                )
    with path.with_suffix(".writing").open("wb") as f:
        np.savez_compressed(f, **records)
    path.with_suffix(".writing").replace(path)


def replay(path, n=256):
    metrics = {}
    with np.load(path, allow_pickle=False) as f:
        for depth in d.PANELS:
            base = f[f"{depth}-random-native"]
            for view in d.VIEWS:
                x, y = d.panel(depth, view, n)
                assert np.array_equal(d.oracle(x), y)
                for mode in (
                    ("native", "toggle", "anti") if view == "random" else ("native",)
                ):
                    key = f"{depth}-{view}-{mode}"
                    z = f[key]
                    if z.shape != y.shape or z.dtype != np.uint8:
                        raise ValueError(key)
                    ok = z == y
                    metrics[key] = {
                        "family": float(ok.all(1).mean()),
                        "cell": float(ok.mean()),
                        "last_copy": float(
                            (z == x[:, :, min(96, x.shape[-1] - 3)]).mean()
                        ),
                        "query_change": float((z[:, ::2] != z[:, 1::2]).mean()),
                        "swap_change": float((z[:, :2] != z[:, 2:]).mean()),
                        "lost_correct": float(
                            ((base == y) & ~ok).sum() / max(1, (base == y).sum())
                        )
                        if view != "rename"
                        else None,
                    }
        if set(f.files) != set(metrics):
            raise ValueError("unregistered prediction set")
    return metrics


def decide(results):
    pairs = {}
    for seed in d.SEEDS:
        b, t = (results[f"{arm}-{seed}"] for arm in ("plain", "induction"))

        def family(r, depth, view="random", mode="native"):
            return r[f"{depth}-{view}-{mode}"]["family"]

        gains = {str(k): family(t, k) - family(b, k) for k in d.PANELS}
        repair = all(family(t, k, v) >= 0.90 for k in (1, 3) for v in d.VIEWS)
        sham = max(t[f"{k}-sham-native"]["lost_correct"] for k in (1, 3))
        dependence = family(t, 3) - family(t, 3, mode="toggle")
        pairs[str(seed)] = {
            "family_gains": gains,
            "repair": repair,
            "sham_damage": sham,
            "toggle_drop": dependence,
            "advantage": gains["3"] >= 0.05 and gains["1"] >= -0.02,
            "mechanism_screen": repair and dependence >= 0.05 and sham <= 0.02,
        }
    return {
        "pairs": pairs,
        "both_repaired": all(p["repair"] for p in pairs.values()),
        "both_advantage": all(p["advantage"] for p in pairs.values()),
        "both_mechanism": all(p["mechanism_screen"] for p in pairs.values()),
    }
