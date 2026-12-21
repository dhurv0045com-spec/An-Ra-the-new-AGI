"""Frozen one-step feedback probe on paired Y11 graph families."""

import numpy as np
import torch

from experiments.avendi_y11 import data

DEPTHS = (1, 3, 8, 12)
MODES = ("free", "oracle_prefix", "shuffled_parent")


def _paths(x, y, depth):
    """Compute diagnostic targets from the graph, outside the free rollout."""
    facts = x[:, :, 1:97].reshape(-1, 48, 2)
    keys, values = facts[:, :, 0], facts[:, :, 1]
    z = x[:, :, 98].reshape(-1).copy()
    path = []
    for _ in range(depth):
        hit = keys == z[:, None]
        if not np.all(hit.sum(1) == 1):
            raise ValueError("invalid graph path")
        z = values[np.arange(len(z)), hit.argmax(1)]
        path.append(z.copy())
    path = np.stack(path, -1).reshape(*y.shape, depth)
    if not np.array_equal(path[..., -1], y):
        raise ValueError("oracle mismatch")
    return path


def _predict(net, x, device):
    flat = x.reshape(-1, x.shape[-1])
    out = []
    for i in range(0, len(flat), 64):
        t = torch.as_tensor(flat[i : i + 64].copy(), dtype=torch.long, device=device)
        logits = net(t)
        if logits.shape[:2] != t.shape or logits.shape[-1] != 256:
            raise ValueError("expected [batch, tokens, 256] logits")
        out.append(logits[:, 98].argmax(-1).cpu().numpy())
    return np.concatenate(out).reshape(x.shape[:-1]).astype(np.uint8)


def _query(x, key):
    q = x.copy()
    q[:, :, 97] = 1
    q[:, :, 98] = key
    return q


@torch.no_grad()
def probe(net, device, n=64):
    if n < 1:
        raise ValueError("n must be positive")
    arrays = {}
    was_training = net.training
    net.eval()
    try:
        for depth in DEPTHS:
            x, y = data.panel(depth, "random", n, split=3)
            if not np.array_equal(data.oracle(x), y):
                raise ValueError("invalid panel")
            gold = _paths(x, y, depth)
            direct = _predict(net, x, device)
            initial = x[:, :, 98].copy()
            free_key = initial
            shuffled_key = initial[:, [1, 0, 3, 2]].copy()
            result = {mode: [] for mode in MODES}
            for step in range(depth):
                # Only previous model predictions enter the free feedback path.
                free = _predict(net, _query(x, free_key), device)
                teacher_key = initial if step == 0 else gold[..., step - 1]
                teacher = _predict(net, _query(x, teacher_key), device)
                # Shuffle the parent query within each graph, keeping keys valid
                # when the paired prediction is valid for that graph.
                shuffled_input = shuffled_key
                shuffled = _predict(net, _query(x, shuffled_input), device)
                for mode, pred in zip(MODES, (free, teacher, shuffled)):
                    result[mode].append(pred)
                free_key, shuffled_key = free, shuffled
            prefix = str(depth) + "_"
            arrays[prefix + "gold"] = gold.astype(np.uint8)
            arrays[prefix + "direct"] = direct
            for mode in MODES:
                arrays[prefix + mode] = np.stack(result[mode], -1)
    finally:
        net.train(was_training)
    return replay(arrays), arrays


def replay(arrays):
    """Recompute the summary using only saved numeric prediction arrays."""
    summary = {}
    expected = {str(d) + "_" + k for d in DEPTHS for k in ("gold", "direct", *MODES)}
    if set(arrays) != expected:
        raise ValueError("unexpected prediction keys")
    for depth in DEPTHS:
        p = str(depth) + "_"
        gold = np.asarray(arrays[p + "gold"])
        direct = np.asarray(arrays[p + "direct"])
        if (
            gold.ndim != 3
            or gold.shape[1:] != (4, depth)
            or direct.shape != gold.shape[:2]
        ):
            raise ValueError("invalid prediction shape")
        x, y = data.panel(depth, "random", len(gold), split=3)
        if not np.array_equal(gold, _paths(x, y, depth)):
            raise ValueError("rollout target mismatch")
        row = {
            "direct_cell": float((direct == gold[..., -1]).mean()),
            "direct_family": float((direct == gold[..., -1]).all(1).mean()),
        }
        for mode in MODES:
            pred = np.asarray(arrays[p + mode])
            if pred.shape != gold.shape:
                raise ValueError("invalid rollout shape")
            ok = pred == gold
            alive = np.logical_and.accumulate(ok, axis=-1)
            row[mode] = {
                "final_cell": float(ok[..., -1].mean()),
                "final_family": float(ok[..., -1].all(1).mean()),
                "step_accuracy": ok.mean(axis=(0, 1)).tolist(),
                "prefix_survival": alive.mean(axis=(0, 1)).tolist(),
                "family_prefix_survival": alive.all(1).mean(0).tolist(),
            }
        summary[str(depth)] = row
    return summary
