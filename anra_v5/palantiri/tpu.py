"""Optional JAX data-parallel lane for Palantiri. The parent facade remains JAX-free."""

import hashlib
import json
import os
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np


def topology():
    ds = jax.local_devices()
    kinds = [d.device_kind for d in ds]
    if (
        jax.process_count() != 1
        or len(ds) != 8
        or any(
            d.platform != "tpu"
            or not any(s in d.device_kind.lower() for s in ("v5e", "v5 lite", "v5lite"))
            for d in ds
        )
    ):
        raise RuntimeError(f"Select single-host TPU v5e-8 in Kaggle. Found {kinds}")
    return {
        "kinds": kinds,
        "jax": jax.__version__,
        "numpy": np.__version__,
        "processes": 1,
    }


def parallel_step(objective, steps, peak=0.0005):
    """Synchronous AdamW. Each replica receives a distinct batch shard."""

    def update(state, x, strength, step):
        params, m, v = state
        (loss, aux), g = jax.value_and_grad(objective, has_aux=True)(
            params, x, strength
        )
        loss, aux, g = jax.lax.pmean((loss, aux, g), "data")
        norm = j.sqrt(sum(j.sum(a * a) for a in jax.tree_util.tree_leaves(g)))
        tree = jax.tree_util.tree_map
        g = tree(lambda a: a / j.maximum(1.0, norm), g)
        m = tree(lambda a, b: 0.9 * a + 0.1 * b, m, g)
        v = tree(lambda a, b: 0.95 * a + 0.05 * b * b, v, g)
        t = step + 1.0
        warm = max(1, int(steps * 0.03))
        lr = (
            peak
            * j.minimum(t / warm, 1.0)
            * (
                0.55
                + 0.45 * j.cos(j.pi * j.maximum(t - warm, 0.0) / max(1, steps - warm))
            )
        )

        def apply(p, a, b):
            direction = (a / (1 - 0.9**t)) / (j.sqrt(b / (1 - 0.95**t)) + 1e-8)
            return p - lr * (direction + (0.1 * p if p.ndim >= 3 else 0.0))

        return (tree(apply, params, m, v), m, v), j.stack([loss, aux, norm, lr])

    return jax.pmap(
        update, axis_name="data", in_axes=(0, 0, None, None), donate_argnums=(0,)
    )


def replicate(tree):
    return jax.tree_util.tree_map(
        lambda x: np.broadcast_to(
            np.asarray(x), (jax.local_device_count(), *x.shape)
        ).copy(),
        tree,
    )


def shard(batch):
    return batch.reshape(jax.local_device_count(), -1, *batch.shape[1:])


def host(tree):
    return jax.tree_util.tree_map(lambda x: np.asarray(x[0]), tree)


def sha(path):
    with open(path, "rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
        return h.hexdigest()


def save(path, tree, identity, step):
    """Single atomic generation, no pickles. Digest covers array order, bytes and cursor."""
    path = Path(path)
    arrays = jax.tree_util.tree_leaves(tree)
    meta = {"identity": identity, "step": step}
    h = hashlib.sha256(json.dumps(meta, sort_keys=True).encode())
    for a in arrays:
        if not np.isfinite(a).all():
            raise FloatingPointError("nonfinite checkpoint")
        h.update(np.ascontiguousarray(a))
    tmp = path.with_suffix(".writing")
    with tmp.open("wb") as f:
        np.savez(f, *arrays, meta=json.dumps(dict(meta, sha=h.hexdigest())))
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def load(path, template, identity):
    leaves, spec = jax.tree_util.tree_flatten(template)
    with np.load(path, allow_pickle=False) as f:
        meta = json.loads(str(f["meta"]))
        digest = meta.pop("sha")
        if meta["identity"] != identity or len(f.files) != len(leaves) + 1:
            raise ValueError("foreign checkpoint")
        h = hashlib.sha256(json.dumps(meta, sort_keys=True).encode())
        arrays = []
        for i, ref in enumerate(leaves):
            x = f[f"arr_{i}"]
            if x.shape != ref.shape or x.dtype != ref.dtype:
                raise ValueError("checkpoint layout mismatch")
            h.update(np.ascontiguousarray(x))
            arrays.append(x)
        if h.hexdigest() != digest:
            raise ValueError("checkpoint checksum mismatch")
        return jax.tree_util.tree_unflatten(spec, arrays), meta["step"]
