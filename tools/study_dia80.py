"""DIA-80 study runner: Auditing the true contribution of neural learning.

Trains matched shallow/local baselines on `../Nova78-20261231/distill_d16.npz` (exact same
540-world split & prefixes), then runs:
  - DIA-80A: 13 matched competitors on fresh D=32 (72w, 941M) and D=64 (72w, 941.5M) worlds.
  - DIA-80B: Layer-wise weight randomization (SHA-256 restored!), feature-group lesions,
             per-family input-gradient attribution, and controlled counterfactual signal injection.
  - DIA-80C: 4 OOD stress tests (`d96_zeroshot`, `parity4_d32`, `high_noise_30pct`, `correlated_x_d64`).

All raw receipts and trained baseline weights stay outside Git in `<out_dir>`.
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

from experiments.nova.neural_audit import (
    FEATURE_GROUPS,
    WALSH_FEATURE_NAMES,
    FrozenProjScout,
    LinearWalshScout,
    LocalMLPScout,
    PureNumpyGBDT,
    bayes_order2_evidence_scores,
    build_ood_world,
    eval_selector_on_world,
    fixed_interaction_energy_scores,
    fixed_walsh_ev_max_scores,
    fixed_walsh_z_max_scores,
    mi16_select,
    param_sha256,
    select_top_k,
    weighted_sup_only_loss,
)
from experiments.nova.neuro_bma import (
    WIDE_FAMILIES,
    NovaScoutV2,
    build_wide_world,
    compute_walsh_features,
    load_scout,
)

ALL_ARMS = (
    "random16",
    "mi16",
    "fixed_walsh_ev_max",
    "fixed_walsh_z_max",
    "fixed_interaction_energy",
    "bayes_order2_evidence",
    "linear_walsh_learned",
    "tree_walsh_learned",
    "random_init_scout",
    "frozen_proj_scout",
    "mlp_local_no_msg",
    "novascout_g0",
    "novascout_g1",
)


def _save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")


def _precompute_feats(
    X: np.ndarray, Y: np.ndarray, prefixes: tuple[int, ...], device: torch.device
) -> list[torch.Tensor]:
    out: list[torch.Tensor] = []
    with torch.no_grad():
        for p in prefixes:
            chunks = []
            for i in range(0, len(X), 64):
                xt = torch.from_numpy(X[i : i + 64, :p]).to(device=device, dtype=torch.float32)
                yt = torch.from_numpy(Y[i : i + 64, :p]).to(device=device, dtype=torch.float32)
                chunks.append(compute_walsh_features(xt, yt))
            out.append(torch.cat(chunks, dim=0))
    return out


def _train_matched_baselines(
    out_dir: Path, nova78_dir: Path, device: torch.device
) -> tuple[dict[str, Any], dict[str, Any]]:
    mdir = out_dir / "models"
    mdir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "baseline_train_summary.json"

    data = np.load(nova78_dir / "distill_d16.npz")
    X16, Y16, Q16 = data["X"], data["Y"], data["Q"]
    # EXACT same train/val split as train_neuro_bma.py!
    rng = np.random.default_rng(78001)
    perm = rng.permutation(len(X16))
    tr_idx, va_idx = perm[:540], perm[540:]
    prefixes = (48, 64, 80, 96)
    feats_tr = _precompute_feats(X16[tr_idx], Y16[tr_idx], prefixes, device)
    feats_va = _precompute_feats(X16[va_idx], Y16[va_idx], (96,), device)[0]
    Q_tr = torch.from_numpy(Q16[tr_idx]).to(device)
    Q_va = torch.from_numpy(Q16[va_idx]).to(device)

    train_meta: dict[str, Any] = {}
    models: dict[str, Any] = {}

    def _fit_torch(name: str, model: torch.nn.Module, seed: int, lr: float = 2e-3, epochs: int = 35) -> None:
        t0 = time.perf_counter()
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        model = model.to(device)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        lrng = np.random.default_rng(seed)
        n_tr = len(tr_idx)
        bs = 64
        for _ in range(epochs):
            model.train()
            order = torch.randperm(n_tr, device=device)
            for i in range(0, n_tr, bs):
                idx = order[i : i + bs]
                pi = int(lrng.integers(0, len(prefixes)))
                sl = model.forward_features(feats_tr[pi][idx])
                loss = weighted_sup_only_loss(sl, Q_tr[idx], pos_weight=4.0)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 2.0)
                opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            vl = float(weighted_sup_only_loss(model.forward_features(feats_va), Q_va).item())
        torch.save({"state_dict": model.state_dict()}, mdir / f"{name}.pt")
        train_meta[name] = {
            "total_params": sum(p.numel() for p in model.parameters()),
            "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "val_loss": round(vl, 5),
            "train_s": round(time.perf_counter() - t0, 2),
        }
        models[name] = model
        print(f"  [Train {name}] params={train_meta[name]['trainable_params']} val_loss={vl:.4f} ({train_meta[name]['train_s']}s)", flush=True)

    _fit_torch("linear_walsh_learned", LinearWalshScout(), seed=80001, lr=2e-2, epochs=45)
    _fit_torch("frozen_proj_scout", FrozenProjScout(width=96, depth=3, seed=80002), seed=80002, lr=2e-2, epochs=45)
    _fit_torch("mlp_local_no_msg", LocalMLPScout(width=96, depth=3), seed=80003, lr=2e-3, epochs=35)

    # Pure-NumPy GBDT trained on N=96 features (exact same 540 worlds)
    t0 = time.perf_counter()
    gbdt = PureNumpyGBDT(n_trees=32, max_depth=3, lr=0.15, n_bins=16)
    feats_96_np = feats_tr[-1].detach().cpu().numpy()
    gbdt.fit(feats_96_np, Q16[tr_idx], pos_weight=4.0)
    gb_path = mdir / "tree_walsh_learned.json"
    _save_json(gb_path, gbdt.to_dict())
    train_meta["tree_walsh_learned"] = {
        "n_trees": 32,
        "max_depth": 3,
        "total_leaves": sum(sum(1 for n in tr if n["feat"] < 0) for tr in gbdt.trees),
        "train_s": round(time.perf_counter() - t0, 2),
    }
    models["tree_walsh_learned"] = gbdt
    print(f"  [Train tree_walsh_learned] leaves={train_meta['tree_walsh_learned']['total_leaves']} ({train_meta['tree_walsh_learned']['train_s']}s)", flush=True)

    # Untrained random-init NovaScoutV2
    torch.manual_seed(80009)
    rand_scout = NovaScoutV2(width=96, depth=3).to(device).eval()
    torch.save({"width": 96, "depth": 3, "state_dict": rand_scout.state_dict()}, mdir / "random_init_scout.pt")
    models["random_init_scout"] = rand_scout
    train_meta["random_init_scout"] = {"total_params": sum(p.numel() for p in rand_scout.parameters()), "trainable_params": 0}

    # Cold-load DIA-78 NovaScoutV2 checkpoints
    g0 = load_scout(nova78_dir / "models" / "scout_g0.pt", device=device)
    g1 = load_scout(nova78_dir / "models" / "scout_g1.pt", device=device)
    models["novascout_g0"] = g0
    models["novascout_g1"] = g1
    train_meta["novascout_g0"] = {"total_params": sum(p.numel() for p in g0.parameters()), "sha256": param_sha256(g0)[:16]}
    train_meta["novascout_g1"] = {"total_params": sum(p.numel() for p in g1.parameters()), "sha256": param_sha256(g1)[:16]}

    _save_json(meta_path, train_meta)
    return models, train_meta


def _score_all_arms(
    x: np.ndarray,
    y: np.ndarray,
    q: np.ndarray,
    t: np.ndarray,
    wires: tuple[int, ...],
    sid: int,
    models: dict[str, Any],
    device: torch.device,
    *,
    arm_subset: tuple[str, ...] = ALL_ARMS,
) -> dict[str, Any]:
    d = x.shape[1]
    xt = torch.from_numpy(x.astype(np.float32))[None, ...].to(device)
    yt = torch.from_numpy(y.astype(np.float32))[None, ...].to(device)
    t_f0 = perf_counter_ns()
    with torch.no_grad():
        ft = compute_walsh_features(xt, yt)
    feat_ms = (perf_counter_ns() - t_f0) / 1e6
    f_np = ft[0].detach().cpu().numpy()

    def _sel_cols(arm: str) -> tuple[tuple[int, ...], float]:
        t0 = perf_counter_ns()
        if arm == "random16":
            cols = tuple(sorted(np.random.default_rng(sid * 17 + 3).choice(d, size=16, replace=False).tolist()))
            return cols, (perf_counter_ns() - t0) / 1e6
        if arm == "mi16":
            cols = mi16_select(x, y, k=16)
            return cols, (perf_counter_ns() - t0) / 1e6
        if arm == "fixed_walsh_ev_max":
            sc = fixed_walsh_ev_max_scores(f_np)
            return select_top_k(sc, 16), feat_ms + (perf_counter_ns() - t0) / 1e6
        if arm == "fixed_walsh_z_max":
            sc = fixed_walsh_z_max_scores(f_np)
            return select_top_k(sc, 16), feat_ms + (perf_counter_ns() - t0) / 1e6
        if arm == "fixed_interaction_energy":
            sc = fixed_interaction_energy_scores(f_np)
            return select_top_k(sc, 16), feat_ms + (perf_counter_ns() - t0) / 1e6
        if arm == "bayes_order2_evidence":
            sc = bayes_order2_evidence_scores(x, y)
            return select_top_k(sc, 16), (perf_counter_ns() - t0) / 1e6
        if arm == "tree_walsh_learned":
            sc = models[arm].predict_scores(f_np)
            return select_top_k(sc, 16), feat_ms + (perf_counter_ns() - t0) / 1e6
        with torch.no_grad():
            m = models[arm]
            if isinstance(m, NovaScoutV2):
                logits, _ = m.forward_features(ft)
            else:
                logits = m.forward_features(ft)
            sc = torch.sigmoid(logits[0]).detach().cpu().numpy()
        return select_top_k(sc, 16), feat_ms + (perf_counter_ns() - t0) / 1e6

    out: dict[str, Any] = {}
    for arm in arm_subset:
        cols, sel_ms = _sel_cols(arm)
        rec = eval_selector_on_world(cols, x, y, q, t, wires, ambient_d=d)
        rec["sel_ms"] = round(sel_ms, 2)
        out[arm] = rec
    return out


def run_dia80a(out_dir: Path, models: dict[str, Any], device: torch.device) -> None:
    folder = out_dir / "dia80a"
    folder.mkdir(parents=True, exist_ok=True)
    for tag, width, sbase in (("d32", 32, 941000000), ("d64", 64, 941500000)):
        print(f"[DIA-80A] {tag} (72 worlds x {len(ALL_ARMS)} competitors)...", flush=True)
        with gzip.open(folder / f"rows_{tag}.jsonl.gz", "wt", encoding="utf-8") as f:
            idx = 0
            for fi, kind in enumerate(WIDE_FAMILIES):
                for rep in range(12):
                    sid = sbase + fi * 10000 + rep
                    x, y, q, t, _, wires = build_wide_world(sid, kind, width, 0.15, 96, 64)
                    arms = _score_all_arms(x, y, q, t, wires, sid, models, device)
                    f.write(json.dumps({
                        "sid": sid,
                        "kind": kind,
                        "width": width,
                        "wires": list(wires),
                        "arms": arms,
                    }) + "\n")
                    idx += 1
                    if idx % 24 == 0:
                        print(f"  DIA-80A {tag}: {idx}/72 worlds", flush=True)


def run_dia80b(out_dir: Path, models: dict[str, Any], device: torch.device) -> None:
    print("[DIA-80B] Lesions, SHA-256 weight restoration, gradient attribution & counterfactuals...", flush=True)
    folder = out_dir / "dia80b"
    folder.mkdir(parents=True, exist_ok=True)
    g1: NovaScoutV2 = models["novascout_g1"]
    lin: LinearWalshScout = models["linear_walsh_learned"]
    orig_state = {k: v.clone() for k, v in g1.state_dict().items()}
    orig_hash = param_sha256(g1)

    # Generate 24 fixed D=64 worlds (6 families x 4 reps) for lesion studies
    worlds = []
    for fi, kind in enumerate(WIDE_FAMILIES):
        for rep in range(4):
            sid = 942000000 + fi * 10000 + rep
            x, y, q, t, _, wires = build_wide_world(sid, kind, 64, 0.15, 96, 64)
            xt = torch.from_numpy(x.astype(np.float32))[None, ...].to(device)
            yt = torch.from_numpy(y.astype(np.float32))[None, ...].to(device)
            with torch.no_grad():
                ft = compute_walsh_features(xt, yt)
            worlds.append((sid, kind, x, y, q, t, wires, ft))

    def _eval_g1_on_worlds(ft_mod: Any = None) -> dict[str, float]:
        accs, wrs = [], []
        for sid, _, x, y, q, t, wires, ft in worlds:
            fi_t = ft_mod(ft) if ft_mod is not None else ft
            with torch.no_grad():
                sl, _ = g1.forward_features(fi_t)
                sc = torch.sigmoid(sl[0]).cpu().numpy()
            cols = select_top_k(sc, 16)
            rec = eval_selector_on_world(cols, x, y, q, t, wires, ambient_d=64)
            accs.append(100.0 * rec["correct"] / rec["n_q"])
            wrs.append(100.0 * rec["wire_recall"])
        return {"acc": round(float(np.mean(accs)), 2), "wire_recall_pct": round(float(np.mean(wrs)), 2)}

    # 1. Layer-wise weight randomization with exact SHA-256 restore
    layer_lesions: dict[str, Any] = {"intact": _eval_g1_on_worlds()}
    layer_targets = (
        ("in_proj", g1.in_proj),
        ("block_0", g1.blocks[0]),
        ("block_1", g1.blocks[1]),
        ("block_2", g1.blocks[2]),
        ("support_head", g1.support_head),
        ("all_weights", g1),
    )
    restore_verified = True
    for lname, mod in layer_targets:
        torch.manual_seed(80200)
        with torch.no_grad():
            for p in mod.parameters():
                p.normal_(0.0, 0.2)
        layer_lesions[lname] = _eval_g1_on_worlds()
        g1.load_state_dict(orig_state)
        if param_sha256(g1) != orig_hash:
            restore_verified = False
    assert restore_verified, "Lesion weight SHA-256 restoration FAILED!"

    # 2. Feature-group removal lesions (g1 vs linear vs fixed_ev)
    feat_lesions: dict[str, Any] = {}
    for gname, idxs in FEATURE_GROUPS.items():
        def _zero(ft_in: torch.Tensor, _ix=idxs) -> torch.Tensor:
            out = ft_in.clone()
            out[:, :, list(_ix)] = 0.0
            return out

        g1_r = _eval_g1_on_worlds(_zero)
        lin_accs, lin_wrs, ev_accs, ev_wrs = [], [], [], []
        for _, _, x, y, q, t, wires, ft in worlds:
            fz = _zero(ft)
            with torch.no_grad():
                sc_l = torch.sigmoid(lin.forward_features(fz)[0]).cpu().numpy()
            rl = eval_selector_on_world(select_top_k(sc_l, 16), x, y, q, t, wires, ambient_d=64)
            lin_accs.append(100.0 * rl["correct"] / rl["n_q"])
            lin_wrs.append(100.0 * rl["wire_recall"])
            sc_e = fixed_walsh_ev_max_scores(fz[0].cpu().numpy())
            re = eval_selector_on_world(select_top_k(sc_e, 16), x, y, q, t, wires, ambient_d=64)
            ev_accs.append(100.0 * re["correct"] / re["n_q"])
            ev_wrs.append(100.0 * re["wire_recall"])
        feat_lesions[gname] = {
            "novascout_g1": g1_r,
            "linear_walsh_learned": {"acc": round(float(np.mean(lin_accs)), 2), "wire_recall_pct": round(float(np.mean(lin_wrs)), 2)},
            "fixed_walsh_ev_max": {"acc": round(float(np.mean(ev_accs)), 2), "wire_recall_pct": round(float(np.mean(ev_wrs)), 2)},
        }

    # 3. Input-gradient attribution per family (mean |d logit / d feat| on true wires)
    grad_attr: dict[str, dict[str, float]] = {}
    for fk in WIDE_FAMILIES:
        vals = np.zeros(len(WALSH_FEATURE_NAMES), dtype=np.float64)
        cnt = 0
        for _, kind, _, _, _, _, wires, ft in worlds:
            if kind != fk:
                continue
            fg = ft.detach().clone().requires_grad_(True)
            sl, _ = g1.forward_features(fg)
            sl[0, list(wires)].sum().backward()
            vals += fg.grad[0, list(wires)].abs().mean(dim=0).detach().cpu().numpy()
            cnt += 1
        vals /= max(cnt, 1)
        grad_attr[fk] = {nm: round(float(v), 5) for nm, v in zip(WALSH_FEATURE_NAMES, vals, strict=True)}

    # 4. Controlled counterfactual signal injection from pure Bernoulli(0.5) noise (D=64, N=96)
    cf_results: list[dict[str, Any]] = []
    for sig_type in ("order1", "xor2", "parity3"):
        for flip_r in (0.0, 0.15, 0.30):
            hits = {"novascout_g1": 0, "linear_walsh_learned": 0, "mlp_local_no_msg": 0, "fixed_walsh_ev_max": 0}
            p_nulls = []
            n_rep = 12
            for rep in range(n_rep):
                rng = np.random.default_rng(942500000 + rep + int(flip_r * 100) * 100)
                x = rng.integers(0, 2, size=(96, 64), dtype=np.intp)
                if sig_type == "order1":
                    wset = (0,)
                    yc = x[:, 0]
                elif sig_type == "xor2":
                    wset = (0, 1)
                    yc = x[:, 0] ^ x[:, 1]
                else:
                    wset = (0, 1, 2)
                    yc = x[:, 0] ^ x[:, 1] ^ x[:, 2]
                y = yc ^ (rng.random(96) < flip_r).astype(np.intp)
                xt = torch.from_numpy(x.astype(np.float32))[None, ...].to(device)
                yt = torch.from_numpy(y.astype(np.float32))[None, ...].to(device)
                with torch.no_grad():
                    ft = compute_walsh_features(xt, yt)
                    sl_g, nl_g = g1.forward_features(ft)
                    sc_g = torch.sigmoid(sl_g[0]).cpu().numpy()
                    p_nulls.append(float(torch.sigmoid(nl_g[0]).item()))
                    sc_l = torch.sigmoid(models["linear_walsh_learned"].forward_features(ft)[0]).cpu().numpy()
                    sc_m = torch.sigmoid(models["mlp_local_no_msg"].forward_features(ft)[0]).cpu().numpy()
                sc_e = fixed_walsh_ev_max_scores(ft[0].cpu().numpy())
                k_req = len(wset)
                for nm, sc in (("novascout_g1", sc_g), ("linear_walsh_learned", sc_l), ("mlp_local_no_msg", sc_m), ("fixed_walsh_ev_max", sc_e)):
                    top = set(np.argsort(-sc)[:k_req].tolist())
                    hits[nm] += int(top == set(wset))
            cf_results.append({
                "signal": sig_type,
                "flip_rate": flip_r,
                "exact_top_k_pct": {k: round(100.0 * v / n_rep, 1) for k, v in hits.items()},
                "mean_p_null_neural": round(float(np.mean(p_nulls)), 4),
            })

    _save_json(folder / "lesions.json", {
        "orig_param_sha256": orig_hash,
        "restore_verified": restore_verified,
        "layer_lesions": layer_lesions,
        "feature_lesions": feat_lesions,
        "gradient_attribution": grad_attr,
        "counterfactuals": cf_results,
    })
    print("[DIA-80B] Done.", flush=True)


def run_dia80c(out_dir: Path, models: dict[str, Any], device: torch.device) -> None:
    print("[DIA-80C] OOD stress tests (D=96, parity4, 30% noise, correlated X)...", flush=True)
    folder = out_dir / "dia80c"
    folder.mkdir(parents=True, exist_ok=True)
    ood_arms = (
        "mi16",
        "fixed_walsh_ev_max",
        "fixed_walsh_z_max",
        "fixed_interaction_energy",
        "linear_walsh_learned",
        "tree_walsh_learned",
        "mlp_local_no_msg",
        "novascout_g0",
        "novascout_g1",
    )
    specs = (
        ("d96_zeroshot", 36, 943000000),
        ("parity4_d32", 24, 943200000),
        ("high_noise_30pct", 36, 943400000),
        ("correlated_x_d64", 36, 943600000),
    )
    with gzip.open(folder / "ood_rows.jsonl.gz", "wt", encoding="utf-8") as f:
        for okind, count, sbase in specs:
            for rep in range(count):
                sid = sbase + rep
                x, y, q, t, wires = build_ood_world(sid, okind, n_train=96, n_test=64)
                arms = _score_all_arms(x, y, q, t, wires, sid, models, device, arm_subset=ood_arms)
                f.write(json.dumps({
                    "sid": sid,
                    "ood_kind": okind,
                    "width": x.shape[1],
                    "wires": list(wires),
                    "arms": arms,
                }) + "\n")
            print(f"  DIA-80C {okind}: {count} worlds done", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--nova78-dir", type=Path, default=Path(r"C:\Users\ankit\Downloads\An-Ra-the-new-AGI-1\Nova78-20261231"))
    ap.add_argument("--part", choices=("all", "80a", "80b", "80c"), default="all")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = perf_counter_ns()
    models, _ = _train_matched_baselines(args.out_dir, args.nova78_dir, device)
    if args.part in ("all", "80a"):
        run_dia80a(args.out_dir, models, device)
    if args.part in ("all", "80b"):
        run_dia80b(args.out_dir, models, device)
    if args.part in ("all", "80c"):
        run_dia80c(args.out_dir, models, device)
    wall = round((perf_counter_ns() - t0) / 1e9, 2)
    _save_json(args.out_dir / f"timing_{args.part}.json", {"part": args.part, "wall_s": wall, "device": str(device)})
    print(f"[DIA-80] Finished part={args.part} in {wall:.2f}s (device={device})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
