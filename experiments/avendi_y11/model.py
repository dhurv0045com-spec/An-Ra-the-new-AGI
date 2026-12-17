"""Functional causal decoder with an optional induction attention bias."""

import jax
import jax.numpy as jnp
import numpy as np


def _config(tiny):
    return (2, 32, 4, 64) if tiny else (16, 512, 8, 1344)


def count(tiny=False):
    layers, d, _heads, ff = _config(tiny)
    return 256 * d + layers * (4 * d * d + 3 * d * ff + 2 * d) + d


def init(seed, tiny=False):
    layers, d, _heads, ff = _config(tiny)
    rng = np.random.default_rng(seed)

    def weight(shape, scale):
        return jnp.asarray(
            rng.standard_normal(shape).astype(np.float32) * np.float32(scale)
        )

    return {
        "embed": weight((256, d), 0.02),
        "layers": {
            "qkv": weight((layers, d, 3 * d), d**-0.5),
            "out": weight((layers, d, d), (d * 2 * layers) ** -0.5),
            "gate": weight((layers, d, ff), d**-0.5),
            "up": weight((layers, d, ff), d**-0.5),
            "down": weight((layers, ff, d), (ff * 2 * layers) ** -0.5),
            "attn_norm": jnp.ones((layers, d), jnp.float32),
            "ff_norm": jnp.ones((layers, d), jnp.float32),
        },
        "norm": jnp.ones((d,), jnp.float32),
    }


def _norm(x, scale):
    return (
        x
        * jax.lax.rsqrt(jnp.mean(jnp.square(x), axis=-1, keepdims=True) + 1e-6)
        * scale
    )


def _linear(x, w):
    return jnp.matmul(x.astype(jnp.bfloat16), w.astype(jnp.bfloat16)).astype(
        jnp.float32
    )


def logits(params, tokens, strength):
    d = params["embed"].shape[-1]
    heads = 4 if d == 32 else 8
    hd = d // heads
    length = tokens.shape[1]
    pos = jnp.arange(length)
    angles = (
        pos[:, None]
        * (10000.0 ** (-jnp.arange(0, hd, 2, dtype=jnp.float32) / hd))[None, :]
    )
    cos, sin = jnp.cos(angles)[None, :, None, :], jnp.sin(angles)[None, :, None, :]

    def rope(x):
        a, b = x[..., 0::2], x[..., 1::2]
        return jnp.stack((a * cos - b * sin, a * sin + b * cos), axis=-1).reshape(
            x.shape
        )

    previous = jnp.concatenate(
        (jnp.full_like(tokens[:, :1], -1), tokens[:, :-1]), axis=1
    )
    match = (
        (tokens[:, :, None] == previous[:, None, :])
        & (tokens[:, :, None] >= 16)
        & (tokens[:, :, None] <= 255)
    )
    bias = (
        match[:, None, :, :]
        * (jnp.arange(heads)[None, :, None, None] < 2)
        * jnp.asarray(strength, jnp.float32)
    )
    causal = pos[:, None] >= pos[None, :]

    def layer(x, p):
        h = _norm(x, p["attn_norm"])
        q, k, v = jnp.split(_linear(h, p["qkv"]), 3, axis=-1)
        shape = (*q.shape[:2], heads, hd)
        q, k, v = rope(q.reshape(shape)), rope(k.reshape(shape)), v.reshape(shape)
        scores = (
            jnp.einsum(
                "bthd,bshd->bhts", q.astype(jnp.bfloat16), k.astype(jnp.bfloat16)
            ).astype(jnp.float32)
            * hd**-0.5
        )
        scores = jnp.where(causal[None, None, :, :], scores + bias, -1e9)
        probs = jax.nn.softmax(scores, axis=-1)
        attn = jnp.einsum(
            "bhts,bshd->bthd", probs.astype(jnp.bfloat16), v.astype(jnp.bfloat16)
        ).astype(jnp.float32)
        x = x + _linear(attn.reshape(x.shape), p["out"])
        h = _norm(x, p["ff_norm"])
        x = x + _linear(
            jax.nn.silu(_linear(h, p["gate"])) * _linear(h, p["up"]), p["down"]
        )
        return x, None

    x, _ = jax.lax.scan(
        jax.checkpoint(layer), params["embed"][tokens], params["layers"]
    )
    return _linear(_norm(x, params["norm"]), params["embed"].T)
