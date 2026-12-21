"""Y11 native screen. The frozen family metrics and decision thresholds follow the original study."""

import numpy as np
import torch

from experiments.avendi_y11 import data as d


@torch.no_grad()
def score(net, device, path, n):
    net.eval()
    records = {}
    strength = net.strength
    for depth in d.PANELS:
        for view in d.VIEWS:
            x, y = d.panel(depth, view, n)
            if not np.array_equal(d.oracle(x), y):
                raise ValueError("invalid fixture")
            flat = x.reshape(-1, x.shape[-1])[:, :99]
            for mode, bias in (
                ("native", strength),
                ("toggle", 3.0 - strength),
                ("anti", -3.0),
            ):
                if view != "random" and mode != "native":
                    continue
                net.strength = bias
                preds = [
                    net(torch.as_tensor(chunk, device=device, dtype=torch.long))[
                        :, -1
                    ].argmax(-1)
                    for chunk in np.array_split(flat, max(1, len(flat) // 64))
                ]
                records[f"{depth}-{view}-{mode}"] = (
                    torch.cat(preds).cpu().numpy().astype(np.uint8).reshape(y.shape)
                )
    net.strength = strength
    np.savez_compressed(path, **records)


def replay(path, n=256):
    metrics = {}
    with np.load(path, allow_pickle=False) as f:
        for depth in d.PANELS:
            base = f[f"{depth}-random-native"]
            for view in d.VIEWS:
                x, y = d.panel(depth, view, n)
                if not np.array_equal(d.oracle(x), y):
                    raise ValueError("bad oracle")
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
