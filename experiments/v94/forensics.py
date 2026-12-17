"""Endpoint diagnostics on common legitimate examples, never historical gradients."""

import math
import random

import torch

from experiments.v9.data import FAMILIES, draw, training
from experiments.v91.model import objective
from experiments.v93 import calibration
from v5_model.attention import apply_rope

from . import scaling


def diagnostics(model):
    out = {}
    model.eval()
    cfg = model.core.config
    handles = []

    def rms(t):
        return float(t.float().square().mean().sqrt())

    def attention(i):
        @torch.no_grad()
        def observe(a, args, res):
            h, _, _mask, cos, sin = args

            def project(layer, scale):
                raw = (
                    layer(h)
                    .reshape(*h.shape[:2], -1, cfg.head_dimension)
                    .transpose(1, 2)
                )
                return apply_rope(a.normalize(raw, scale), cos, sin, torch_module=torch)

            q = project(a.query, a.query_scale)
            k = project(a.key, a.key_scale).repeat_interleave(
                cfg.query_heads // cfg.kv_heads, 1
            )
            logits = q @ k.transpose(-2, -1) / math.sqrt(cfg.head_dimension)
            valid = torch.ones_like(logits, dtype=torch.bool).tril()
            prob = logits.masked_fill(~valid, -torch.inf).softmax(-1)
            v = h.flatten(0, 1)[:64].float()
            gram = v @ v.T
            for key, x in {
                "q_rms": rms(q),
                "k_rms": rms(k),
                "attention_rms": rms(res),
                "logit_sd": logits[valid].std(),
                "entropy": -(prob * prob.clamp_min(1e-30).log()).sum(-1).mean(),
                "concentration": prob.amax(-1).mean(),
                "anisotropy": v.mean(0).norm() / v.norm(dim=-1).mean().clamp_min(1e-9),
                "activation_rank": gram.trace().square()
                / gram.square().sum().clamp_min(1e-12),
            }.items():
                out[f"layer{i}_{key}"] = float(x)

        return observe

    def block(i):
        def hook(m, a, r):
            out[f"layer{i}_residual"] = rms(r.detach())

        return hook

    for i, b in enumerate(model.core.blocks):
        handles.extend(
            [
                b.attention.register_forward_hook(attention(i)),
                b.register_forward_hook(block(i)),
            ]
        )
    rows = training(11407, 0, "variable")[0]
    prompts = [x["prompt"] for x in rows]
    try:
        with torch.no_grad():
            scores = model(prompts)
    finally:
        for h in handles:
            h.remove()
    with torch.no_grad():
        w = model.core.blocks[-1].attention.output.weight
        gram = w @ w.T
        out["output_weight_rank_participation"] = float(
            gram.trace().square() / gram.square().sum().clamp_min(1e-12)
        )
    out["margin"] = float(-scores.topk(2).values.diff().mean())
    param = model.core.blocks[-1].attention.output.weight
    with torch.enable_grad():
        d = objective(model, rows)
        cases = scaling._comp(11407, 0)
        ids, eligible, pos, mask, _ = scaling._encode(
            cases, max_length=model.max_ctx, device=param.device
        )
        lang = scaling._masked_ce(
            model.core(ids, pos, mask).log_softmax(-1), ids, eligible
        )
        g, h = [torch.autograd.grad(v, param)[0] for v in (d, lang)]
    out.update(
        decision_grad=rms(g),
        composition_grad=rms(h),
        gradient_cosine=float(
            torch.nn.functional.cosine_similarity(g.flatten(), h.flatten(), dim=0)
        ),
    )
    with torch.no_grad():
        old = param.clone()
        try:
            param.add_(h, alpha=-0.001 * max(rms(old), 1e-9) / max(rms(h), 1e-9))
            out["composition_step_decision_delta"] = rms(model(prompts) - scores)
        finally:
            param.copy_(old)
    return out


def worlds(seed, test, tiny):
    rng = random.Random(f"94/{seed}/{test}")
    prizes = (525, 675) if test else (125, 225)
    return [
        {
            "parent": str(i),
            "family": FAMILIES[i % 4],
            "cases": draw(rng, "confirm", FAMILIES[i % 4], prizes, True),
        }
        for i in range(4 if tiny else 128)
    ]


def evaluate(model, arm, seed, tiny):
    result = {"arm": arm, "seed": seed, "tiny": tiny, "diagnostics": diagnostics(model)}
    for test in (False, True):
        result[str(test)] = calibration._rows(worlds(seed, test, tiny), model, arm, 1.0)
    return result


def replay(r):
    sets = {}
    for test in (False, True):
        rows = r[str(test)]
        other = calibration._rows(
            worlds(r["seed"], test, r["tiny"]),
            calibration._ReceiptLogitModel(rows),
            r["arm"],
            1.0,
        )
        if other != rows:
            raise ValueError("frozen panel")
        sets[str(test)] = dict(
            rows, logits=[[a - max(b), *b] for a, *b in rows["logits"]]
        )
    cutoff = calibration._calibrate({"1": sets["False"]}, "split_value")
    out = {"threshold": cutoff}
    for name, c in (("base", 0.0), ("tuned", cutoff)):
        a = calibration._score(sets["True"], "split_value", c)
        for k in (
            "joint_accuracy",
            "regret_cents",
            "purchase_regret_cents",
            "fallback_regret_cents",
            "query_recall",
        ):
            out[name + "_" + k] = a[k]
    if not r["diagnostics"] or not all(
        math.isfinite(v) for v in r["diagnostics"].values()
    ):
        raise ValueError("diagnostics")
    return out
