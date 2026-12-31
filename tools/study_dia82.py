"""DIA-82 study runner: Autonomous representation discovery beyond hardcoded Walsh features.

Meta-trains `SetInteractionInContextNet` on RTX 4050 on disjoint `seeds 960M` tasks from RAW
`(X, y)` ONLY (zero Walsh features!), then evaluates all 7 architectures across all 5
representation-bottlenecked environments (`48` worlds each = `240` worlds, fresh `seeds 961M..963M`).

All raw receipts and trained checkpoints stay outside Git in `<out_dir>`.
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path
from time import perf_counter_ns
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from experiments.nova.rep_discovery import (
    REP_ENVS,
    SetInteractionInContextNet,
    build_rep_world,
    eval_engineered_walsh_bma,
    fit_predict_bilinear,
    fit_predict_gbdt_raw,
    fit_predict_linear_logistic,
    fit_predict_raw_mlp,
    residual_basis_discover,
)

ALL_ARMS = (
    "engineered_walsh_bma",
    "linear_ridge_raw",
    "gbdt_raw",
    "raw_mlp_baseline",
    "bilinear_coord_learner",
    "set_interaction_incontext",
    "residual_basis_discoverer",
)


def _save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")


def _score(p: np.ndarray, t: np.ndarray, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    pv = np.asarray(p, dtype=np.float64)
    tv = np.asarray(t, dtype=np.intp)
    corr = int(((pv >= 0.5).astype(np.intp) == tv).sum())
    sq = float(((pv - tv) ** 2).sum())
    out: dict[str, Any] = {
        "n_q": len(tv),
        "correct": corr,
        "exact": int(corr == len(tv)),
        "squared": round(sq, 6),
    }
    if extra:
        out.update(extra)
    return out


def _train_incontext(out_dir: Path, device: torch.device) -> tuple[SetInteractionInContextNet, dict[str, Any]]:
    mdir = out_dir / "models"
    mdir.mkdir(parents=True, exist_ok=True)
    ckpt = mdir / "set_interaction_incontext.pt"
    torch.manual_seed(82001)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(82001)
    net = SetInteractionInContextNet(d_max=24, width=64, n_layers=3).to(device)
    n_params = sum(p.numel() for p in net.parameters())

    if ckpt.exists():
        net.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True)["state_dict"])
        net.eval()
        return net, {"params": n_params, "reused": True}

    print(f"[DIA-82 Meta-Train] SetInteractionInContextNet params={n_params} device={device}...", flush=True)
    t0 = time.perf_counter()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    n_steps = 320
    bs = 12
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps)
    rng = np.random.default_rng(82001)

    net.train()
    losses = []
    for step in range(n_steps):
        env = REP_ENVS[step % len(REP_ENVS)]
        xtrs, ytrs, xtes, ytes = [], [], [], []
        for b in range(bs):
            sid = 960100000 + step * 100 + b
            xt, yt, xq, yq, _ = build_rep_world(sid, env, n_train=96, n_test=32, noise_rate=0.10)
            xtrs.append(xt)
            ytrs.append(yt.astype(np.float32))
            xtes.append(xq)
            ytes.append(yq.astype(np.float32))
        xt_t = torch.from_numpy(np.stack(xtrs)).to(device)
        yt_t = torch.from_numpy(np.stack(ytrs)).to(device)
        xq_t = torch.from_numpy(np.stack(xtes)).to(device)
        yq_t = torch.from_numpy(np.stack(ytes)).to(device)
        # Mild input column shuffle during meta-training encourages equivariance
        if rng.random() < 0.5:
            p_cols = rng.permutation(xt_t.shape[-1])
            xt_t = xt_t[:, :, p_cols]
            xq_t = xq_t[:, :, p_cols]
        logits = net(xt_t, yt_t, xq_t)
        loss = F.binary_cross_entropy_with_logits(logits, yq_t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        sched.step()
        losses.append(float(loss.item()))
        if (step + 1) % 80 == 0:
            print(f"  step {step + 1}/{n_steps} loss={np.mean(losses[-20:]):.4f} ({time.perf_counter() - t0:.1f}s)", flush=True)

    net.eval()
    torch.save({"d_max": 24, "width": 64, "n_layers": 3, "state_dict": net.state_dict()}, ckpt)
    meta = {
        "params": n_params,
        "steps": n_steps,
        "batch_size": bs,
        "final_loss": round(float(np.mean(losses[-20:])), 4),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    _save_json(out_dir / "meta_train_summary.json", meta)
    return net, meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out_dir", type=Path)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = perf_counter_ns()
    ic_net, _ = _train_incontext(args.out_dir, device)

    env_seeds = {
        "rotated_linear_quad_cont": 961000000,
        "mixed_cont_discrete": 961500000,
        "parity4_raw_binary": 962000000,
        "invertible_gf2_mixed": 962500000,
        "nonlinear_warped_cont": 963000000,
    }

    folder = args.out_dir / "envs"
    folder.mkdir(parents=True, exist_ok=True)
    with gzip.open(folder / "rows.jsonl.gz", "wt", encoding="utf-8") as f:
        for env in REP_ENVS:
            print(f"[DIA-82] Evaluating {env} (48 worlds x 7 architectures)...", flush=True)
            sbase = env_seeds[env]
            for rep in range(48):
                sid = sbase + rep
                x_tr, y_tr, x_te, y_te, _ = build_rep_world(sid, env, n_train=192, n_test=64, noise_rate=0.10)

                p_wa = eval_engineered_walsh_bma(x_tr, y_tr, x_te)
                p_ln = fit_predict_linear_logistic(x_tr, y_tr, x_te)
                p_gb = fit_predict_gbdt_raw(x_tr, y_tr, x_te)
                p_ml = fit_predict_raw_mlp(x_tr, y_tr, x_te, device=device, seed=sid)
                p_bi = fit_predict_bilinear(x_tr, y_tr, x_te, device=device, seed=sid)

                with torch.no_grad():
                    xt_t = torch.from_numpy(x_tr.astype(np.float32))[None, ...].to(device)
                    yt_t = torch.from_numpy(y_tr.astype(np.float32))[None, ...].to(device)
                    xq_t = torch.from_numpy(x_te.astype(np.float32))[None, ...].to(device)
                    p_ic = torch.sigmoid(ic_net(xt_t, yt_t, xq_t)[0]).cpu().numpy().astype(np.float64)

                rb = residual_basis_discover(x_tr, y_tr, x_te, device=device, max_latent=6, seed=sid)

                f.write(json.dumps({
                    "sid": sid,
                    "env": env,
                    "arms": {
                        "engineered_walsh_bma": _score(p_wa, y_te),
                        "linear_ridge_raw": _score(p_ln, y_te),
                        "gbdt_raw": _score(p_gb, y_te),
                        "raw_mlp_baseline": _score(p_ml, y_te),
                        "bilinear_coord_learner": _score(p_bi, y_te),
                        "set_interaction_incontext": _score(p_ic, y_te),
                        "residual_basis_discoverer": _score(rb["p"], y_te, {
                            "n_latent": int(rb["n_latent"]),
                            "kept_modes": rb["kept_modes"],
                            "probe_correct": int(((rb["p_latent_probe"] >= 0.5).astype(np.intp) == y_te).sum()),
                        }),
                    },
                }) + "\n")

    wall = round((perf_counter_ns() - t0) / 1e9, 2)
    _save_json(args.out_dir / "timing.json", {"wall_s": wall, "device": str(device)})
    print(f"[DIA-82] Finished all 5 envs (240 worlds) in {wall:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
