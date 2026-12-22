"""Xavier 6 standalone 8-hour dual-T4 Kaggle scale-up campaign (6 blocks + resume + ZIP export).

Runs fully standalone with zero external downloads: if a Xavier5-22M.pt or Xavier6-22M.pt
checkpoint is present under --base-ckpt or /kaggle/input, it loads it; otherwise it trains
a clean 22M Xavier 6 unified backbone + 272-record archive + Q1 subspace from scratch.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from random import Random
import shutil
import statistics
import time
import zipfile

import numpy as np
import torch
from torch.nn import functional as F

from .xavier2 import Xavier2
from .xavier5 import Tracker as Tracker5
from .xavier6 import Tracker6, Xavier6
from .xavier6_neural import (
    _BASE_PATTERN,
    GeneralNeuralDynamics,
    SubspaceLinearAdapter,
    UnifiedStreamBackbone,
    _digit_bits,
    sensor_drifted,
)
from .xavier6_trial import _roll_phases, make_familiar_law, make_unfamiliar_law


def _atomic_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---- Extended Unseen Sensor Drift Regimes (Block 2 & Block 5) ----

def sensor_extended(states: torch.Tensor, g: torch.Generator, regime: str, step_frac: float = 0.5) -> torch.Tensor:
    if regime in ("pilot", "moderate", "stress", "gain_crosstalk", "sign_shear"):
        return sensor_drifted(states, g, regime)
    digits = (states[:, None] >> torch.tensor([6, 4, 2, 0])) & 3
    clean = _BASE_PATTERN[digits]  # [N, 4, 4]
    if regime == "mild_crosstalk":
        mix = torch.tensor(
            [
                [1.00, 0.16, -0.05, 0.02],
                [-0.14, 1.00, 0.15, -0.04],
                [0.04, -0.12, 1.00, 0.16],
                [0.14, 0.03, -0.10, 1.00],
            ]
        )
        x = torch.einsum("ndc,ck->ndk", clean, mix)
        x = x * torch.tensor([1.18, 0.85, 1.12, 0.88])[None, None, :]
        x += torch.tensor([0.30, -0.25, 0.20, -0.28])[None, None, :]
        return (x + 0.18 * torch.randn(len(states), 4, 4, generator=g)).flatten(1)
    if regime == "channel_dropout":
        x = clean + 0.22 * torch.randn(len(states), 4, 4, generator=g)
        x += 0.45 * torch.randn(len(states), 4, 1, generator=g)
        mask = (torch.rand(len(states), 4, 4, generator=g) > 0.22).float()
        return (x * mask).flatten(1)
    if regime == "gradual_walk":
        # Progressive smooth shift scaling from 0 -> 1 over the phase
        t = torch.linspace(0.0, 1.0, len(states))[:, None, None]
        bias = t * torch.tensor([0.65, -0.55, 0.45, -0.60])[None, None, :]
        scale = 1.0 + t * torch.tensor([0.32, -0.26, 0.24, -0.22])[None, None, :]
        return (clean * scale + bias + 0.20 * torch.randn(len(states), 4, 4, generator=g)).flatten(1)
    raise ValueError(f"unknown extended sensor regime: {regime}")


# ---- Extended Unfamiliar Rule Families (Block 4: 5 dev + 3 strictly held-out) ----

DEV_RULE_FAMILIES = (
    "xor_parity",
    "coupled_swap_copy",
    "majority_3bit",
    "cyclic_bit_shift",
    "conditional_register_mux",
)
HELD_OUT_RULE_FAMILIES = (
    "nibble_rotate_add",
    "parity_coupled_dual",
    "nonlinear_threshold_4bit",
)
ALL_RULE_FAMILIES = DEV_RULE_FAMILIES + HELD_OUT_RULE_FAMILIES


def make_rule_family(family: str, seed: int) -> np.ndarray:
    if family in ("xor_parity", "coupled_swap_copy", "majority_3bit", "nibble_rotate_add"):
        return make_unfamiliar_law(family, seed)
    rng = Random(seed)
    table = np.zeros((256, 8), dtype=np.uint8)
    if family == "cyclic_bit_shift":
        rot_steps = [1, 7, 2, 6, 3, 5, 4, 1]
        for s in range(256):
            for a in range(8):
                r = rot_steps[a]
                val = ((s << r) | (s >> (8 - r))) & 255
                if a == 7:
                    val ^= 0x0F
                table[s, a] = val
        return table
    if family == "conditional_register_mux":
        ctrls = [rng.sample(range(8), 2) for _ in range(8)]
        for s in range(256):
            for a in range(8):
                c0, c1 = ctrls[a]
                if a < 4:
                    b0, b1 = (s >> c0) & 1, (s >> c1) & 1
                    table[s, a] = s ^ ((1 << a) if (b0 and not b1) else 0)
                else:
                    src = (a + 3) % 8
                    sel = (s >> c0) & 1
                    bit = ((s >> src) & 1) if sel else ((s >> c1) & 1)
                    table[s, a] = (s & ~(1 << a)) | (bit << a)
        return table
    if family == "parity_coupled_dual":
        # Strictly held-out: dual-bit flips gated by 3-bit XOR parity
        triples = [rng.sample([j for j in range(8) if j != a], 3) for a in range(8)]
        for s in range(256):
            for a in range(8):
                b0, b1, b2 = triples[a]
                p = ((s >> b0) & 1) ^ ((s >> b1) & 1) ^ ((s >> b2) & 1)
                mask = (1 << a) | (1 << ((a + 2) % 8))
                table[s, a] = s ^ mask if p == (a % 2) else s
        return table
    if family == "nonlinear_threshold_4bit":
        # Strictly held-out: 4-literal threshold (>=3 of 4 bits active)
        quads = [rng.sample([j for j in range(8) if j != a], 4) for a in range(8)]
        for s in range(256):
            for a in range(8):
                votes = sum((s >> j) & 1 for j in quads[a])
                if a < 4:
                    table[s, a] = s ^ (1 << a) if votes >= 2 else s
                else:
                    table[s, a] = s ^ (1 << a) if votes >= 3 else s
        return table
    raise ValueError(f"unknown rule family: {family}")


# ---- Standalone Base Backbone Builder / Auto-Discovery ----

def _find_input_checkpoint(explicit: Path | None) -> Path | None:
    if explicit is not None and explicit.is_file():
        return explicit
    kaggle_in = Path("/kaggle/input")
    if kaggle_in.is_dir():
        for pat in ("*Xavier6*.pt", "*Xavier5*.pt", "*xavier6*.pt", "*xavier5*.pt"):
            hits = sorted(kaggle_in.rglob(pat))
            if hits:
                return hits[0]
    return None


def prepare_base_agent(
    mode: str,
    device: str,
    out_dir: Path,
    base_ckpt: Path | None = None,
) -> tuple[Path, dict]:
    """Load attached Xavier checkpoint or pretrain a clean 22M Xavier6 backbone from scratch."""
    ckpt_dest = out_dir / "Xavier6-Kaggle-22M.pt"
    if ckpt_dest.is_file() and mode == "full":
        print(f"[Xavier6-Kaggle] Reusing existing {ckpt_dest}", flush=True)
        return ckpt_dest, {"source": "resumed_kaggle_ckpt", "path": str(ckpt_dest)}

    found = _find_input_checkpoint(base_ckpt)
    if found is not None:
        print(f"[Xavier6-Kaggle] Loading attached checkpoint {found}", flush=True)
        agent = Xavier6.load(found, device)
        g = torch.Generator().manual_seed(8102)
        valid = agent.learner.memory.answers >= 0
        old_v = agent.learner.memory.views[valid].clone()
        old_y = agent.learner.memory.answers[valid].long().clone()
        pil_y = torch.randint(256, (256 if mode == "quick" else 512,), generator=g)
        pil_v = sensor_drifted(pil_y, g, "pilot")
        if len(old_v) > 0:
            agent.unified.calibrate_subspace(torch.cat([old_v, pil_v]), energy_threshold=0.85)
        agent.save(ckpt_dest)
        agent.unified.close()
        return ckpt_dest, {"source": "attached_ckpt", "input_path": str(found), "size_bytes": ckpt_dest.stat().st_size}

    print(f"[Xavier6-Kaggle] No external checkpoint attached; training standalone 22M Xavier6 backbone on {device} (mode={mode})", flush=True)
    torch.manual_seed(8201)
    learner = Xavier2()
    agent = Xavier6(learner)
    agent.learner.core.to(device)
    agent.unified.to(device)

    g = torch.Generator().manual_seed(8202)
    # Build 272-record established clean archive matching Xavier 5's archive size
    arch_y = torch.randint(256, (272 if mode == "full" else 64,), generator=g)
    arch_v = sensor_drifted(arch_y, g, "pilot")
    agent.learner.memory.views = arch_v.clone()
    agent.learner.memory.answers = arch_y.short().clone()

    # Phase 1: train base 22M shared core on pilot + moderate + stress (NO unseen drift!)
    steps = 4 if mode == "quick" else 280
    bsz = 16 if mode == "quick" else 64
    opt = torch.optim.AdamW(agent.learner.core.parameters(), lr=2.5e-4, foreach=False)
    agent.unified.train()
    for st in range(steps):
        y_mod = torch.randint(256, (bsz,), generator=g)
        x_mod = sensor_drifted(y_mod, g, "moderate")
        y_str = torch.randint(256, (bsz // 2,), generator=g)
        x_str = sensor_drifted(y_str, g, "stress")
        idx_a = torch.randint(len(arch_y), (min(16, len(arch_y)),), generator=g)
        xb = torch.cat([x_mod, x_str, arch_v[idx_a]]).to(device)
        yb = torch.cat([y_mod, y_str, arch_y[idx_a]]).to(device)
        digits = _digit_bits(yb)
        out = agent.unified.forward_base(xb).reshape(-1, 4, 5)
        logits = out[:, :, :4]
        errs = (logits.argmax(-1) != digits).float()
        loss = F.cross_entropy(logits.flatten(0, 1), digits.flatten()) + 0.2 * F.binary_cross_entropy_with_logits(out[:, :, 4], errs)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.learner.core.parameters(), 1.0)
        opt.step()
        if mode == "full" and (st + 1) % 70 == 0:
            print(f"  [Pretrain] step {st+1}/{steps} loss={float(loss.detach()):.4f}", flush=True)

    # Calibrate Q1 subspace + snapshot baseline adapters
    pil_y = torch.randint(256, (64 if mode == "quick" else 512,), generator=g)
    pil_v = sensor_drifted(pil_y, g, "pilot")
    ranks = agent.unified.calibrate_subspace(torch.cat([arch_v, pil_v]), energy_threshold=0.85)
    agent.unified.snapshot_adapters()
    agent.unified.eval()
    agent.save(ckpt_dest)
    agent.unified.close()
    return ckpt_dest, {
        "source": "pretrained_standalone",
        "steps": steps,
        "protected_ranks": ranks,
        "size_bytes": ckpt_dest.stat().st_size,
        "sha256": _sha256_file(ckpt_dest),
    }


def _reconfigure_adapters(agent: Xavier6, rank: int, energy_threshold: float, anchor_v: torch.Tensor, device: str) -> None:
    """Rebuild adapter modules at custom rank / Q1 energy threshold for Block 1 Pareto sweep."""
    agent.unified.close()
    core = agent.learner.core
    targets = (
        ("in_proj", lambda c: c[0], min(rank, 16), 12),
        ("l5_fc1", lambda c: c[5].linear1, rank, 64),
        ("l5_fc2", lambda c: c[5].linear2, rank, 64),
        ("l6_fc1", lambda c: c[6].linear1, rank, 64),
        ("l6_fc2", lambda c: c[6].linear2, rank, 64),
        ("l7_fc1", lambda c: c[7].linear1, rank, 64),
        ("l7_fc2", lambda c: c[7].linear2, rank, 64),
        ("head", lambda c: c[9], min(rank, 5), 64),
    )
    agent.unified.adapters = torch.nn.ModuleDict()
    agent.unified._handles = []
    for key, getter, r, max_p in targets:
        mod = getter(core)
        agent.unified.adapters[key] = SubspaceLinearAdapter(
            mod.in_features, mod.out_features, rank=r, max_prot_rank=max_p
        ).to(device)
        agent.unified._targets[key] = mod
        agent.unified._handles.append(mod.register_forward_hook(agent.unified._make_hook(key)))
    agent.unified.calibrate_subspace(anchor_v, energy_threshold=energy_threshold)
    agent.unified._fast_opt = None


# ---- Block 1: Adapter Rank x Q1 Energy Pareto Sweep ----

def run_block1_pareto(ckpt: Path, mode: str, devices: list[str], out_path: Path) -> dict:
    if out_path.is_file() and mode == "full":
        return json.loads(out_path.read_text(encoding="utf-8"))
    ranks = (8,) if mode == "quick" else (8, 16, 32, 64)
    energies = (0.85,) if mode == "quick" else (0.75, 0.85, 0.95)
    seeds = (7,) if mode == "quick" else (7, 19, 41)
    cal_steps = 4 if mode == "quick" else 160
    eval_n = 64 if mode == "quick" else 1024

    g_ev = torch.Generator().manual_seed(9100)
    ev = {k: (sensor_extended(y, g_ev, k), y) for k, y in ((n, torch.randint(256, (eval_n,), generator=g_ev)) for n in ("pilot", "moderate", "stress"))}

    def _job(spec):
        rank, eth, seed, dev = spec
        torch.manual_seed(seed)
        agent = Xavier6.load(ckpt, dev)
        valid = agent.learner.memory.answers >= 0
        old_v = agent.learner.memory.views[valid].clone()
        old_y = agent.learner.memory.answers[valid].long().clone()
        g = torch.Generator().manual_seed(seed * 101 + 5)
        pil_y = torch.randint(256, (64 if mode == "quick" else 512,), generator=g)
        pil_v = sensor_extended(pil_y, g, "pilot")
        _reconfigure_adapters(agent, rank, eth, torch.cat([old_v, pil_v]), dev)
        opt = torch.optim.AdamW(agent.unified.adapter_parameters(), lr=6e-4, foreach=False)
        agent.unified.train()
        for _ in range(cal_steps):
            ym = torch.randint(256, (16 if mode == "quick" else 48,), generator=g)
            xm = sensor_extended(ym, g, "moderate")
            ys = torch.randint(256, (8 if mode == "quick" else 16,), generator=g)
            xs = sensor_extended(ys, g, "stress")
            ia = torch.randint(len(old_y), (min(16, len(old_y)),), generator=g)
            xb = torch.cat([xm, xs, old_v[ia]]).to(dev)
            yb = torch.cat([ym, ys, old_y[ia]]).to(dev)
            digits = _digit_bits(yb)
            out = agent.unified(xb).reshape(-1, 4, 5)
            loss = F.cross_entropy(out[:, :, :4].flatten(0, 1), digits.flatten())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            for ad in agent.unified.adapters.values():
                ad.project_fast_grads_()
            opt.step()
            for ad in agent.unified.adapters.values():
                ad.project_fast_weights_()
        scores = {k: agent.unified._exact_acc(v, y) for k, (v, y) in ev.items()}
        scores["archive"] = agent.unified._exact_acc(old_v, old_y)
        ad_params = sum(p.numel() for p in agent.unified.adapter_parameters())
        agent.unified.close()
        return {
            "rank": rank, "energy_threshold": eth, "seed": seed, "adapter_params": ad_params,
            "scores": scores, "eval_n": eval_n, "archive_n": len(old_y),
        }

    jobs = [(r, e, s, devices[i % len(devices)]) for i, (r, e, s) in enumerate((r, e, s) for r in ranks for e in energies for s in seeds)]
    with ThreadPoolExecutor(max_workers=len(devices)) as ex:
        rows = list(ex.map(_job, jobs))
    out = {"block": "1_pareto", "mode": mode, "rows": rows}
    _atomic_json(out_path, out)
    print(f"[Block 1] Done ({len(rows)} fits)", flush=True)
    return out


# ---- Block 2: Multi-Regime Online Neural Adaptation (Zero Privileged Labels) ----

def run_block2_online_drift(ckpt: Path, mode: str, devices: list[str], out_path: Path) -> dict:
    if out_path.is_file() and mode == "full":
        return json.loads(out_path.read_text(encoding="utf-8"))
    regimes = ("gain_crosstalk",) if mode == "quick" else ("mild_crosstalk", "gain_crosstalk", "sign_shear", "channel_dropout", "gradual_walk")
    seeds = (7401,) if mode == "quick" else list(range(7401, 7409))
    modes = ("frozen", "xavier6_consolidated") if mode == "quick" else ("frozen", "naive_online", "replay_only", "xavier6_consolidated")
    lengths = [24, 48, 24] if mode == "quick" else [360, 960, 360]
    eval_n = 64 if mode == "quick" else 1024

    g_ev = torch.Generator().manual_seed(9200)
    base_ret = {k: (sensor_extended(y, g_ev, k), y) for k, y in ((n, torch.randint(256, (eval_n,), generator=g_ev)) for n in ("pilot", "moderate", "stress"))}

    def _job(spec):
        reg, seed, ad_mode, dev = spec
        laws = [make_familiar_law(seed, 0), make_familiar_law(seed, 1), make_familiar_law(seed, 0)]
        states, actions, _ = _roll_phases(laws, lengths, seed, skip_prob=0.03)
        g = torch.Generator().manual_seed(seed + 500)
        parts = []
        cur = 0
        for idx_p, n in enumerate(lengths):
            end = cur + n + (1 if idx_p == len(lengths) - 1 else 0)
            parts.append(sensor_extended(torch.tensor(states[cur:end]), g, ["moderate", reg, "moderate"][idx_p]))
            cur = end
        all_views = torch.cat(parts, dim=0)

        agent = Xavier6.load(ckpt, dev)
        agent.tracker.use_neural_fallback = False
        valid = agent.learner.memory.answers >= 0
        old_v = agent.learner.memory.views[valid].clone()
        old_y = agent.learner.memory.answers[valid].long().clone()
        gp = torch.Generator().manual_seed(9250)
        pil_y = torch.randint(256, (64 if mode == "quick" else 512,), generator=gp)
        pil_v = sensor_extended(pil_y, gp, "pilot")
        agent.set_anchors(torch.cat([old_v, pil_v]), torch.cat([old_y, pil_y]))
        ret_sets = {**base_ret, "archive": (old_v, old_y)}
        pre = {k: agent.unified._exact_acc(v, y) for k, (v, y) in ret_sets.items()}

        agent.observe(all_views[0], online_learn=False)
        p2_1 = p2_2 = p3 = 0
        p2_s, p2_m, p2_e = lengths[0], lengths[0] + lengths[1] // 2, lengths[0] + lengths[1]
        for j, a in enumerate(actions):
            agent.observe(all_views[j + 1], a, online_learn=(ad_mode != "frozen"), online_mode=ad_mode, online_lr=3.5e-4)
            ok = int(agent.tracker.previous == states[j + 1])
            st = j + 1
            if p2_s < st <= p2_m:
                p2_1 += ok
            elif p2_m < st <= p2_e:
                p2_2 += ok
            elif st > p2_e:
                p3 += ok
        post = {k: agent.unified._exact_acc(v, y) for k, (v, y) in ret_sets.items()}
        stats = dict(agent.unified.online_stats)
        agent.unified.close()
        return {
            "regime": reg, "seed": seed, "mode": ad_mode,
            "drift_first_pct": round(100.0 * p2_1 / max(1, p2_m - p2_s), 2),
            "drift_second_pct": round(100.0 * p2_2 / max(1, p2_e - p2_m), 2),
            "phase3_pct": round(100.0 * p3 / max(1, lengths[2]), 2),
            "pre_ret": pre, "post_ret": post,
            "ret_delta": {k: post[k] - pre[k] for k in pre},
            "online_stats": stats,
        }

    jobs = [(r, s, m, devices[i % len(devices)]) for i, (r, s, m) in enumerate((r, s, m) for r in regimes for s in seeds for m in modes)]
    with ThreadPoolExecutor(max_workers=len(devices)) as ex:
        rows = list(ex.map(_job, jobs))
    summary = {}
    for reg in regimes:
        summary[reg] = {}
        for m in modes:
            sub = [r for r in rows if r["regime"] == reg and r["mode"] == m]
            summary[reg][m] = {
                "mean_drift_first_pct": round(statistics.mean(r["drift_first_pct"] for r in sub), 2),
                "mean_drift_second_pct": round(statistics.mean(r["drift_second_pct"] for r in sub), 2),
                "mean_phase3_pct": round(statistics.mean(r["phase3_pct"] for r in sub), 2),
                "mean_ret_delta": {k: round(statistics.mean(r["ret_delta"][k] for r in sub), 2) for k in ("pilot", "archive", "moderate", "stress")},
                "mean_updates": round(statistics.mean(r["online_stats"]["updates"] for r in sub), 1),
                "mean_consolidations": round(statistics.mean(r["online_stats"]["consolidations"] for r in sub), 1),
                "mean_rollbacks": round(statistics.mean(r["online_stats"]["rollbacks"] for r in sub), 1),
            }
    out = {"block": "2_online_drift", "mode": mode, "summary": summary, "rows": rows}
    _atomic_json(out_path, out)
    print(f"[Block 2] Done ({len(rows)} trajectories)", flush=True)
    return out


# ---- Block 3: Ultra-Long-Horizon Memory (50 Distinct Worlds + 10 Delayed Returns) ----

@torch.no_grad()
def run_block3_long_memory(ckpt: Path, mode: str, devices: list[str], out_path: Path) -> dict:
    if out_path.is_file() and mode == "full":
        return json.loads(out_path.read_text(encoding="utf-8"))
    n_distinct = 4 if mode == "quick" else 50
    ret_ids = [0, 2] if mode == "quick" else [0, 5, 12, 18, 25, 31, 37, 42, 46, 49]
    phase_len = 40 if mode == "quick" else 360
    seeds = (7501,) if mode == "quick" else list(range(7501, 7507))

    def _job(spec):
        seed, dev = spec
        agent = Xavier6.load(ckpt, dev)
        distinct = [make_familiar_law(seed, i) for i in range(n_distinct)]
        sched = list(range(n_distinct)) + ret_ids
        states, actions, phases = _roll_phases([distinct[i] for i in sched], [phase_len] * len(sched), seed, skip_prob=0.03)
        x = sensor_extended(torch.tensor(states), torch.Generator().manual_seed(seed + 1200), "moderate")
        codes = torch.cat([agent.unified.decode(b.to(dev))[0].cpu() for b in x.split(256)]).tolist()
        agent.unified.close()
        res = []
        for label, mk in (
            ("xavier5_limit16", lambda: Tracker5(robust=True)),
            ("xavier6_cap64", lambda: Tracker6(capacity=64, robust=True, use_neural_fallback=False)),
        ):
            t = mk()
            t.previous = codes[0]
            refusals = 0
            samples = []
            for j, a in enumerate(actions):
                if t.update(a, codes[j + 1]) == "full":
                    refusals += 1
                samples.append(None if t.table is None else t.table)
            recs = [
                next((it - st + 1 for it in range(st, st + n) if samples[it] is not None and (samples[it] == tr).mean() >= 0.98), None)
                for st, n, tr in phases
            ]
            res.append({
                "seed": seed, "tracker": label,
                "recovered_total": sum(r is not None for r in recs),
                "total_phases": len(recs),
                "delayed_returns_recovered": sum(r is not None for r in recs[n_distinct:]),
                "delayed_returns_total": len(ret_ids),
                "full_refusals": refusals,
                "slots_used": len(t.models),
                "consolidations": getattr(t, "consolidations", 0),
                "evictions": getattr(t, "evictions", 0),
            })
        return res

    jobs = [(s, devices[i % len(devices)]) for i, s in enumerate(seeds)]
    with ThreadPoolExecutor(max_workers=len(devices)) as ex:
        nested = list(ex.map(_job, jobs))
    rows = [r for grp in nested for r in grp]
    out = {"block": "3_long_memory", "mode": mode, "rows": rows}
    _atomic_json(out_path, out)
    print(f"[Block 3] Done ({len(rows)} rows)", flush=True)
    return out


# ---- Block 4: 8 Unfamiliar Rule Families (5 Dev + 3 Strictly Held-Out) ----

def run_block4_unfamiliar_rules(ckpt: Path, mode: str, devices: list[str], out_path: Path) -> dict:
    if out_path.is_file() and mode == "full":
        return json.loads(out_path.read_text(encoding="utf-8"))
    fams = ("xor_parity", "nibble_rotate_add") if mode == "quick" else ALL_RULE_FAMILIES
    seeds = (7601,) if mode == "quick" else list(range(7601, 7607))
    modes = ("xavier5_sparse_only", "xavier6_hybrid") if mode == "quick" else ("xavier5_sparse_only", "rolling_neural", "xavier6_hybrid")
    lengths = [32, 48, 32, 48] if mode == "quick" else [420, 560, 420, 560]
    n_steps = 20 if mode == "quick" else 220

    def _job(spec):
        fam, seed, dev = spec
        agent = Xavier6.load(ckpt, dev)
        fam_a, fam_b = make_familiar_law(seed, 0), make_familiar_law(seed, 1)
        unfam = make_rule_family(fam, seed)
        states, actions, phases = _roll_phases([fam_a, unfam, fam_b, unfam], lengths, seed, skip_prob=0.03)
        x = sensor_extended(torch.tensor(states), torch.Generator().manual_seed(seed + 1500), "moderate")
        codes = torch.cat([agent.unified.decode(b.to(dev))[0].cpu() for b in x.split(256)]).tolist()
        agent.unified.close()
        out_rows = []
        for m in modes:
            t6 = Tracker6(use_neural_fallback=(m == "xavier6_hybrid"), device=dev, neural_steps=n_steps)
            t6.previous = codes[0]
            window, rolling_tbl, samples = [], None, []
            for j, a in enumerate(actions):
                if m == "rolling_neural":
                    window.append((codes[j], a, codes[j + 1]))
                    window = window[-240:]
                    if (j + 1) % 32 == 0 and len(window) >= 128:
                        dyn = GeneralNeuralDynamics()
                        if dyn.fit_transitions(window, device=dev, steps=n_steps):
                            rolling_tbl = dyn.render_table()
                    samples.append(rolling_tbl)
                else:
                    t6.update(a, codes[j + 1])
                    samples.append(t6.table)
            p1, p3 = phases[1], phases[3]
            def _eval_phase(ph):
                st, n, tr = ph
                tbl = samples[st + n - 1]
                rec95 = next((it - st + 1 for it in range(st, st + n) if samples[it] is not None and (samples[it] == tr).mean() >= 0.95), None)
                return {"edges": 0 if tbl is None else int((tbl == tr).sum()), "edge_pct": 0.0 if tbl is None else round(100.0 * float((tbl == tr).mean()), 2), "rec95": rec95}
            out_rows.append({
                "family": fam, "held_out": fam in HELD_OUT_RULE_FAMILIES, "seed": seed, "mode": m,
                "p1": _eval_phase(p1), "p3": _eval_phase(p3),
                "neural_acqs": t6.neural_acquisitions if m == "xavier6_hybrid" else 0,
            })
        return out_rows

    jobs = [(f, s, devices[i % len(devices)]) for i, (f, s) in enumerate((f, s) for f in fams for s in seeds)]
    with ThreadPoolExecutor(max_workers=len(devices)) as ex:
        nested = list(ex.map(_job, jobs))
    rows = [r for grp in nested for r in grp]
    out = {"block": "4_unfamiliar_rules", "mode": mode, "rows": rows}
    _atomic_json(out_path, out)
    print(f"[Block 4] Done ({len(rows)} rows)", flush=True)
    return out


# ---- Block 5: Simultaneous Dual-Shift Stress Test (Unfamiliar Rule + Unseen Drift) ----

def run_block5_dual_shift(ckpt: Path, mode: str, devices: list[str], out_path: Path) -> dict:
    if out_path.is_file() and mode == "full":
        return json.loads(out_path.read_text(encoding="utf-8"))
    seeds = (7801,) if mode == "quick" else list(range(7801, 7809))
    lengths = [32, 48, 32] if mode == "quick" else [380, 720, 380]

    def _job(spec):
        seed, dev = spec
        agent = Xavier6.load(ckpt, dev)
        agent.tracker.neural_steps = 20 if mode == "quick" else 180
        valid = agent.learner.memory.answers >= 0
        old_v = agent.learner.memory.views[valid].clone()
        old_y = agent.learner.memory.answers[valid].long().clone()
        gp = torch.Generator().manual_seed(9300 + seed)
        pil_y = torch.randint(256, (64 if mode == "quick" else 512,), generator=gp)
        agent.set_anchors(torch.cat([old_v, sensor_extended(pil_y, gp, "pilot")]), torch.cat([old_y, pil_y]))
        laws = [make_familiar_law(seed, 0), make_rule_family("xor_parity", seed), make_familiar_law(seed, 0)]
        states, actions, _ = _roll_phases(laws, lengths, seed, skip_prob=0.03)
        g = torch.Generator().manual_seed(seed + 400)
        parts, cur = [], 0
        for idx_p, n in enumerate(lengths):
            end = cur + n + (1 if idx_p == len(lengths) - 1 else 0)
            parts.append(sensor_extended(torch.tensor(states[cur:end]), g, ["moderate", "mild_crosstalk", "moderate"][idx_p]))
            cur = end
        views = torch.cat(parts, dim=0)
        agent.observe(views[0], online_learn=False)
        for j, a in enumerate(actions):
            agent.observe(views[j + 1], a, online_learn=True)
        res = {
            "seed": seed,
            "schemas": len(agent.tracker.schemas),
            "neural_acquisitions": agent.tracker.neural_acquisitions,
            "pseudo_accepted": agent.online_pseudo_accepted,
            "pseudo_rejected_world": agent.online_pseudo_rejected_world,
            "online_stats": dict(agent.unified.online_stats),
            "final_ret_archive": agent.unified._exact_acc(old_v, old_y),
            "archive_n": len(old_y),
        }
        agent.unified.close()
        return res

    jobs = [(s, devices[i % len(devices)]) for i, s in enumerate(seeds)]
    with ThreadPoolExecutor(max_workers=len(devices)) as ex:
        rows = list(ex.map(_job, jobs))
    out = {"block": "5_dual_shift", "mode": mode, "rows": rows}
    _atomic_json(out_path, out)
    print(f"[Block 5] Done ({len(rows)} rows)", flush=True)
    return out


# ---- Block 6: Large-Scale Closed-Loop Multi-Milestone Goal Planning ----

def run_block6_live_planning(ckpt: Path, mode: str, devices: list[str], out_path: Path) -> dict:
    if out_path.is_file() and mode == "full":
        return json.loads(out_path.read_text(encoding="utf-8"))
    seeds = (7901,) if mode == "quick" else list(range(7901, 7917))
    explore_fam = 16 if mode == "quick" else 360
    explore_unf = 16 if mode == "quick" else 500
    explore_ret = 16 if mode == "quick" else 180

    def _job(spec):
        seed, dev = spec
        agent = Xavier6.load(ckpt, dev)
        agent.tracker.neural_steps = 20 if mode == "quick" else 160
        valid = agent.learner.memory.answers >= 0
        old_v = agent.learner.memory.views[valid].clone()
        old_y = agent.learner.memory.answers[valid].long().clone()
        gp = torch.Generator().manual_seed(9400 + seed)
        pil_y = torch.randint(256, (64 if mode == "quick" else 512,), generator=gp)
        agent.set_anchors(torch.cat([old_v, sensor_extended(pil_y, gp, "pilot")]), torch.cat([old_y, pil_y]))
        rng = Random(seed)
        gen = torch.Generator().manual_seed(seed + 19)
        fam = make_familiar_law(seed, 0)
        unfam = make_rule_family("xor_parity", seed)
        state = [rng.randrange(256)]
        def mk_step(law):
            def _st(a):
                if rng.random() >= 0.03:
                    state[0] = int(law[state[0], a])
                return state[0]
            return _st
        def mk_obs(reg):
            return lambda st: sensor_extended(torch.tensor([st]), gen, reg)[0]
        agent.observe(mk_obs("moderate")(state[0]))
        for _ in range(explore_fam):
            a = agent.explore_action()
            agent.observe(mk_obs("moderate")(mk_step(fam)(a)), a, online_learn=True)
        m1 = agent.execute_goal_mission(mk_step(fam), mk_obs("moderate"), [rng.randrange(256) for _ in range(3)], max_steps=16 if mode == "quick" else 40, online_learn=True)
        for _ in range(explore_unf):
            a = agent.explore_action()
            agent.observe(mk_obs("mild_crosstalk")(mk_step(unfam)(a)), a, online_learn=True)
        m2 = agent.execute_goal_mission(mk_step(unfam), mk_obs("mild_crosstalk"), [rng.randrange(256) for _ in range(3)], max_steps=16 if mode == "quick" else 40, online_learn=True)
        for _ in range(explore_ret):
            a = agent.explore_action()
            agent.observe(mk_obs("moderate")(mk_step(fam)(a)), a, online_learn=True)
        m3 = agent.execute_goal_mission(mk_step(fam), mk_obs("moderate"), [rng.randrange(256) for _ in range(3)], max_steps=16 if mode == "quick" else 40, online_learn=True)
        m4 = agent.execute_goal_mission(mk_step(fam), mk_obs("moderate"), [rng.randrange(256) for _ in range(3)], max_steps=16 if mode == "quick" else 40, online_learn=True)
        res = {
            "seed": seed, "missions": [m1, m2, m3, m4],
            "completed": sum(m["completed"] for m in (m1, m2, m3, m4)),
            "milestones_hit": sum(m["milestones_hit"] for m in (m1, m2, m3, m4)),
            "neural_acquisitions": agent.tracker.neural_acquisitions,
            "online_stats": dict(agent.unified.online_stats),
        }
        agent.unified.close()
        return res

    jobs = [(s, devices[i % len(devices)]) for i, s in enumerate(seeds)]
    with ThreadPoolExecutor(max_workers=len(devices)) as ex:
        rows = list(ex.map(_job, jobs))
    out = {"block": "6_live_planning", "mode": mode, "rows": rows}
    _atomic_json(out_path, out)
    print(f"[Block 6] Done ({len(rows)} seeds)", flush=True)
    return out


def _zip_outputs(out_dir: Path, zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out_dir.iterdir()):
            if p.is_file() and p.suffix == ".json":
                zf.write(p, arcname=p.name)
    # Mirror to /kaggle/working if running on Kaggle
    kw = Path("/kaggle/working")
    if kw.is_dir() and zip_path.resolve().parent != kw.resolve():
        shutil.copy2(zip_path, kw / zip_path.name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    parser.add_argument("--out", type=Path, default=Path("xavier6_kaggle_out"))
    parser.add_argument("--minutes", type=int, default=450)
    parser.add_argument("--base-ckpt", type=Path, default=None)
    args = parser.parse_args()

    t0 = time.monotonic()
    deadline = t0 + 60.0 * args.minutes
    args.out.mkdir(parents=True, exist_ok=True)

    if args.mode == "full" and torch.cuda.is_available():
        devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    else:
        devices = ["cpu"]
    print(f"[Xavier6-Kaggle] mode={args.mode} devices={devices} budget_min={args.minutes}", flush=True)

    ckpt, base_info = prepare_base_agent(args.mode, devices[0], args.out, args.base_ckpt)
    _atomic_json(args.out / "base_manifest.json", base_info)

    blocks = [
        ("block1_pareto.json", lambda p: run_block1_pareto(ckpt, args.mode, devices, p)),
        ("block2_online_drift.json", lambda p: run_block2_online_drift(ckpt, args.mode, devices, p)),
        ("block3_long_memory.json", lambda p: run_block3_long_memory(ckpt, args.mode, devices, p)),
        ("block4_unfamiliar_rules.json", lambda p: run_block4_unfamiliar_rules(ckpt, args.mode, devices, p)),
        ("block5_dual_shift.json", lambda p: run_block5_dual_shift(ckpt, args.mode, devices, p)),
        ("block6_live_planning.json", lambda p: run_block6_live_planning(ckpt, args.mode, devices, p)),
    ]
    completed = []
    for fname, fn in blocks:
        if args.mode == "full" and time.monotonic() >= deadline:
            print(f"[Xavier6-Kaggle] Budget reached before {fname}; exporting partial verified bundle.", flush=True)
            break
        fn(args.out / fname)
        completed.append(fname)

    summary = {
        "schema": "xavier6-kaggle-t4x2-v1",
        "mode": args.mode,
        "devices": devices,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "completed_blocks": completed,
        "base_info": base_info,
    }
    _atomic_json(args.out / "campaign_summary.json", summary)
    zip_path = args.out / "xavier6_kaggle_t4x2_results.zip"
    _zip_outputs(args.out, zip_path)
    print(f"[Xavier6-Kaggle] Completed {len(completed)}/6 blocks in {summary['elapsed_s']}s -> {zip_path}", flush=True)


if __name__ == "__main__":
    main()
