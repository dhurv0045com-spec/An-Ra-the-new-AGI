"""Six diverse scientific experiences for the Palantiri Level-8 & GAUNTLET v4.0
head-to-head comparison of Xavier 5 (~22M) vs Xavier 7 (~22M).

All experiences accept clean `preset` ("quick" | "full") so local laptop qualification
finishes in seconds while Kaggle 2xT4 runs the full 20M multi-seed campaign.
"""

from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
import math
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .xavier3 import compose
from .xavier5 import Tracker as Tracker5, estimate as estimate5, render as render5
from .xavier5_sensor import sensor as sensor_x5
from .xavier6 import Tracker6
from .xavier6_neural import GeneralNeuralDynamics, sensor_drifted as sensor_x6
from .xavier7 import HuberWalshResidualDynamics, Tracker7, Xavier7
from .xavier7_core import (
    FactoredVoCHead,
    HexCoreMuonV4Torch,
    Xavier7Config,
    Xavier7Core,
    _digit_bits,
)

# ---------------------------------------------------------------------------
# Unseen sensor drift regimes (6 distinct shifts; zero seen in offline train)
# ---------------------------------------------------------------------------
_BASE_PATTERN = torch.tensor(
    [
        [0.0, 1.0, -0.5, 0.2],
        [0.1, -0.2, 1.0, 0.3],
        [-0.5, 0.3, 0.1, 1.0],
        [1.0, 0.1, 0.3, -0.4],
    ],
    dtype=torch.float32,
)

_MILD_X = torch.tensor(
    [
        [1.00, 0.12, -0.05, 0.03],
        [-0.10, 1.00, 0.12, -0.04],
        [0.04, -0.10, 1.00, 0.12],
        [0.11, 0.03, -0.09, 1.00],
    ],
    dtype=torch.float32,
)

_GAIN_X = torch.tensor(
    [
        [1.00, 0.28, -0.10, 0.05],
        [-0.22, 1.00, 0.25, -0.08],
        [0.08, -0.20, 1.00, 0.26],
        [0.24, 0.06, -0.18, 1.00],
    ],
    dtype=torch.float32,
)

_SHEAR_X = torch.tensor(
    [
        [0.95, 0.42, -0.15, 0.10],
        [-0.35, 1.05, 0.35, -0.12],
        [0.12, -0.32, 0.90, 0.40],
        [0.36, 0.14, -0.30, 1.08],
    ],
    dtype=torch.float32,
)

_GAIN_SKEW = torch.tensor([1.35, 0.72, 1.25, 0.78])
_BIAS_DRIFT = torch.tensor([0.55, -0.45, 0.35, -0.50])

DRIFT_REGIMES = (
    "mild_crosstalk",
    "gain_crosstalk",
    "sign_shear",
    "channel_dropout",
    "gradual_random_walk",
    "adversarial_polarity_flip",
)


def sensor_v7(states: torch.Tensor, g: torch.Generator, regime: str = "moderate") -> torch.Tensor:
    digits = (states[:, None] >> torch.tensor([6, 4, 2, 0])) & 3
    clean = _BASE_PATTERN[digits]  # [N, 4, 4]
    if regime == "pilot":
        return (clean + 0.30 * torch.randn(clean.shape, generator=g)).flatten(1)
    if regime == "moderate":
        x = clean + 0.22 * torch.randn(clean.shape, generator=g)
        x += 0.55 * torch.randn(len(states), 4, 1, generator=g)
        return x.flatten(1)
    if regime == "stress":
        x = clean + 0.30 * torch.randn(clean.shape, generator=g)
        x += 0.80 * torch.randn(len(states), 4, 1, generator=g)
        return x.flatten(1)
    if regime == "mild_crosstalk":
        x = torch.einsum("ndc,ck->ndk", clean, _MILD_X)
        x += 0.20 * torch.randn(clean.shape, generator=g) + 0.18 * _BIAS_DRIFT
        return x.flatten(1)
    if regime in ("gain_crosstalk", "sign_shear"):
        return sensor_x6(states, g, regime=regime)
    if regime == "channel_dropout":
        x = torch.einsum("ndc,ck->ndk", clean, _MILD_X)
        mask = torch.ones_like(x)
        drop_ch = torch.randint(4, (len(states),), generator=g)
        mask[torch.arange(len(states)), :, drop_ch] = 0.0
        x = x * mask + 0.22 * torch.randn(clean.shape, generator=g)
        return x.flatten(1)
    if regime == "gradual_random_walk":
        n = len(states)
        t = torch.linspace(0.0, 1.0, n)[:, None, None]
        bias_walk = t * _BIAS_DRIFT[None, None, :] * 1.4
        scale_walk = 1.0 + t * (_GAIN_SKEW[None, None, :] - 1.0)
        x = torch.einsum("ndc,ck->ndk", clean, _MILD_X) * scale_walk + bias_walk
        x += 0.22 * torch.randn(clean.shape, generator=g)
        return x.flatten(1)
    if regime == "adversarial_polarity_flip":
        # Non-trivial sign + gain distortion across two channels
        pol = torch.tensor([1.0, -0.85, 1.15, -0.90])
        x = torch.einsum("ndc,ck->ndk", clean, _MILD_X) * pol[None, None, :] + 0.25 * _BIAS_DRIFT
        x += 0.18 * torch.randn(clean.shape, generator=g)
        return x.flatten(1)
    raise ValueError(f"unknown sensor regime: {regime}")


# ---------------------------------------------------------------------------
# 8 Unfamiliar Non-Sparse 8-bit Dynamics Families (5 dev + 3 strictly held-out)
# ---------------------------------------------------------------------------
DEV_RULE_FAMILIES = (
    "xor_parity",
    "majority_3bit",
    "coupled_swap_copy",
    "modular_add_carry",
    "bit_permutation_cipher",
)
HELDOUT_RULE_FAMILIES = (
    "nibble_rotate_add",
    "cellular_automaton_rule30",
    "feistel_round",
)
ALL_RULE_FAMILIES = DEV_RULE_FAMILIES + HELDOUT_RULE_FAMILIES


def _build_rule_table(family: str, seed: int) -> np.ndarray:
    rng = random.Random(seed)
    tbl = np.empty((256, 8), dtype=np.uint8)
    for a in range(8):
        if family == "xor_parity":
            i, j, k = rng.sample(range(8), 3)
            out_bit = a
            for s in range(256):
                p = ((s >> i) ^ (s >> j) ^ (s >> k)) & 1
                tbl[s, a] = s ^ (p << out_bit)
        elif family == "majority_3bit":
            i, j, k = rng.sample(range(8), 3)
            out_bit = a
            for s in range(256):
                maj = 1 if (((s >> i) & 1) + ((s >> j) & 1) + ((s >> k) & 1)) >= 2 else 0
                tbl[s, a] = s ^ (maj << out_bit)
        elif family == "coupled_swap_copy":
            i, j = rng.sample(range(8), 2)
            for s in range(256):
                bi, bj = (s >> i) & 1, (s >> j) & 1
                ns = s
                if bi != bj:
                    ns ^= (1 << i) | (1 << j)
                if ((s >> ((i + 1) % 8)) & 1) == 1:
                    ns ^= 1 << ((j + 1) % 8)
                tbl[s, a] = ns
        elif family == "modular_add_carry":
            inc = rng.choice([1, 3, 5, 7, 11, 13, 17, 19])
            for s in range(256):
                tbl[s, a] = (s + inc) & 0xFF
        elif family == "bit_permutation_cipher":
            perm = list(range(8))
            rng.shuffle(perm)
            mask = rng.randrange(256)
            for s in range(256):
                ns = 0
                for idx_b, p_b in enumerate(perm):
                    if (s >> idx_b) & 1:
                        ns |= 1 << p_b
                tbl[s, a] = ns ^ mask
        elif family == "nibble_rotate_add":
            rot = rng.choice([1, 2, 3])
            k_add = rng.randrange(1, 16)
            for s in range(256):
                lo, hi = s & 0x0F, (s >> 4) & 0x0F
                lo_r = ((lo << rot) | (lo >> (4 - rot))) & 0x0F
                hi_n = (hi + k_add) & 0x0F
                tbl[s, a] = (hi_n << 4) | lo_r
        elif family == "cellular_automaton_rule30":
            shift = rng.choice([1, 2, 3])
            mask = rng.choice([0x0F, 0x3C, 0x55, 0xFF])
            for s in range(256):
                left = ((s << shift) | (s >> (8 - shift))) & 0xFF
                right = ((s >> shift) | (s << (8 - shift))) & 0xFF
                ns = left ^ (s | right)
                tbl[s, a] = (s & (~mask & 0xFF)) | (ns & mask)
        elif family == "feistel_round":
            k1 = rng.randrange(1, 16)
            k2 = rng.randrange(1, 16)
            for s in range(256):
                l, r = (s >> 4) & 0x0F, s & 0x0F
                f = ((r * 3 + k1) ^ (r >> 1) ^ k2) & 0x0F
                tbl[s, a] = (r << 4) | (l ^ f)
        else:
            raise ValueError(f"unknown rule family: {family}")
    return tbl


def _build_sparse_table(seed: int) -> np.ndarray:
    """Ergodic 256-state conditional-XOR world law (no absorbing OR sinks).

    Actions 0..3 toggle 4 distinct base bits unconditionally (guaranteeing full
    256-state reachability across worlds), and actions 4..7 toggle the remaining
    4 distinct bits conditioned on permuted control bits + polarity.
    """
    rng = random.Random(seed)
    perm = list(range(8))
    rng.shuffle(perm)
    ctrls = [rng.sample(perm[:4], 1)[0] for _ in range(4)]
    pols = [rng.randrange(2) for _ in range(4)]
    tbl = np.empty((256, 8), dtype=np.uint8)
    for s in range(256):
        for a in range(8):
            target = perm[a]
            if a < 4:
                tbl[s, a] = s ^ (1 << target)
            else:
                cb = ctrls[a - 4]
                pv = pols[a - 4]
                tbl[s, a] = s ^ ((1 << target) if ((s >> cb) & 1) == pv else 0)
    return tbl


def _stream_hash(examples: torch.Tensor, labels: torch.Tensor) -> str:
    h = sha256()
    h.update(examples.detach().cpu().numpy().tobytes())
    h.update(labels.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def _make_x5_tiny_stream(seed: int = 1):
    """Lightweight matched Xavier5-style plain Transformer for quick local checks ONLY."""
    torch.manual_seed(seed)
    core = nn.Sequential(
        nn.Linear(30, 64),
        *(
            nn.TransformerEncoderLayer(
                64, 4, 128, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
            )
            for _ in range(2)
        ),
        nn.LayerNorm(64),
        nn.Linear(64, 5),
    )

    class _TinyX5(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.core = c
            self.context = nn.Sequential(nn.Linear(16, 32), nn.Tanh(), nn.Linear(32, 12)).requires_grad_(False)
            self.register_buffer("place", torch.eye(4))
            self.register_buffer("digits", torch.tensor([64, 16, 4, 1]))

        def forward(self, x):
            if not x.is_floating_point():
                x = F.pad(x[:, :16].float() / 128.0 - 0.5, (0, max(0, 16 - x.shape[1])))
            z = F.normalize(self.context(x), dim=1)
            missing = F.one_hot(torch.zeros(len(x), 4, dtype=torch.long, device=x.device), 5)
            toks = torch.cat(
                (x.reshape(-1, 4, 4), self.place.expand(len(x), -1, -1), z[:, None].expand(-1, 4, -1), missing, missing),
                -1,
            )
            return self.core(toks).flatten(1)

        def decode(self, x):
            out = self(x).reshape(-1, 4, 5)
            return (out[:, :, :4].argmax(2) * self.digits).sum(1), out[:, :, 4].sigmoid().amax(1)

    return _TinyX5(core)


def make_x5_model(scale: str, seed: int, device: str):
    if scale == "20m":
        from .xavier2 import Xavier2
        from .xavier5_sensor import StreamEncoder

        torch.manual_seed(seed)
        learner = Xavier2()
        net = StreamEncoder(learner).to(device)
        return net
    return _make_x5_tiny_stream(seed).to(device)


@torch.no_grad()
def _eval_model(model: nn.Module, views: torch.Tensor, targets: torch.Tensor, device: str, batch_size: int = 128):
    model.eval()
    preds_all = []
    for x in views.split(batch_size):
        out = model.decode(x.to(device))
        preds_all.append(out[0].cpu())
    preds = torch.cat(preds_all)
    correct_vec = (preds == targets.cpu()).tolist()
    return sum(correct_vec), len(correct_vec), correct_vec


def _train_one_arm(
    model: nn.Module,
    opt: torch.optim.Optimizer,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    anchor_x: torch.Tensor,
    anchor_y: torch.Tensor,
    eval_sets: dict[str, tuple[torch.Tensor, torch.Tensor]],
    *,
    steps: int,
    batch_size: int,
    device: str,
    seed: int,
    label: str = "",
    use_cosine: bool = False,
    warmup_steps: int = 100,
    milestone_steps: tuple[int, ...] = (),
) -> dict:
    g = torch.Generator().manual_seed(seed + 500)
    t0 = time.perf_counter()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)
    base_lrs = [pg["lr"] for pg in opt.param_groups]
    curve = []
    milestone_set = set(milestone_steps)
    model.train()
    for step in range(steps):
        if use_cosine and steps > 1:
            s_cur = step + 1
            if s_cur <= warmup_steps:
                mult = max(0.05, float(s_cur) / float(max(1, warmup_steps)))
            else:
                prog = float(s_cur - warmup_steps) / float(max(1, steps - warmup_steps))
                mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            for pg, blr in zip(opt.param_groups, base_lrs, strict=True):
                pg["lr"] = blr * mult
        s_idx = (step * batch_size) % max(1, len(train_x) - batch_size)
        xb_new = train_x[s_idx : s_idx + batch_size]
        yb_new = train_y[s_idx : s_idx + batch_size]
        a_idx = torch.randint(len(anchor_x), (min(16, len(anchor_x)),), generator=g)
        xb = torch.cat([xb_new, anchor_x[a_idx]]).to(device)
        yb = torch.cat([yb_new, anchor_y[a_idx]]).to(device)
        out = model(xb).reshape(-1, 4, 5)
        logits = out[:, :, :4]
        digits = _digit_bits(yb)
        errors = (logits.argmax(-1) != digits).float()
        loss = F.cross_entropy(logits.flatten(0, 1), digits.flatten()) + 0.2 * F.binary_cross_entropy_with_logits(
            out[:, :, 4], errors
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0, error_if_nonfinite=True
        )
        opt.step()
        s_cur = step + 1
        if s_cur in milestone_set or s_cur in (1, steps // 2, steps) or (steps >= 40 and s_cur % (steps // 4) == 0):
            entry = {"step": s_cur, "loss": round(float(loss.detach().item()), 5)}
            if s_cur in milestone_set:
                mh, mn, _ = _eval_model(model, *eval_sets["moderate"], device)
                sh, sn, _ = _eval_model(model, *eval_sets["stress"], device)
                ph, pn, _ = _eval_model(model, *eval_sets["pilot"], device)
                ah, an, _ = _eval_model(model, *eval_sets["archive"], device)
                model.train()
                entry["pilot"] = round(ph / max(1, pn), 4)
                entry["moderate"] = round(mh / max(1, mn), 4)
                entry["stress"] = round(sh / max(1, sn), 4)
                entry["archive"] = round(ah / max(1, an), 4)
                if label:
                    vram_mb = (
                        torch.cuda.max_memory_allocated(device) / (1024**2)
                        if (device.startswith("cuda") and torch.cuda.is_available())
                        else 0.0
                    )
                    print(
                        f"  [Exp1 {label}] step={s_cur}/{steps} loss={entry['loss']:.4f} "
                        f"pilot={entry['pilot']:.3f} mod={entry['moderate']:.3f} "
                        f"stress={entry['stress']:.3f} arch={entry['archive']:.3f} "
                        f"t={time.perf_counter()-t0:.1f}s vram={vram_mb:.0f}MB",
                        flush=True,
                    )
            curve.append(entry)
    wall_s = round(time.perf_counter() - t0, 3)
    peak_vram = (
        int(torch.cuda.max_memory_allocated(device))
        if (device.startswith("cuda") and torch.cuda.is_available())
        else 0
    )
    scores = {}
    correct_vecs = {}
    for name, (vx, vy) in eval_sets.items():
        hits, total, cvec = _eval_model(model, vx, vy, device)
        scores[name] = {"hits": hits, "total": total, "acc": round(hits / max(1, total), 5)}
        correct_vecs[name] = cvec
    return {
        "wall_s": wall_s,
        "peak_vram_bytes": peak_vram,
        "curve": curve,
        "scores": scores,
        "correct_vecs": correct_vecs,
    }


def weight_digest(model: nn.Module) -> str:
    h = sha256()
    for name, t in sorted(model.state_dict().items()):
        h.update(name.encode("utf-8"))
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Experience 1: Matched ~22M Training Arena (Xavier 5 vs Xavier 7 MuonV4 vs AdamW)
# ---------------------------------------------------------------------------
def exp1_matched_20m_training_arena(
    *,
    preset: str = "quick",
    device: str = "cpu",
    seeds: list[int] | None = None,
) -> dict:
    scale = "20m" if preset == "full" else "tiny"
    steps = 1600 if preset == "full" else 10
    batch_size = 64 if preset == "full" else 16
    n_eval = 1024 if preset == "full" else 64
    n_arch = 256 if preset == "full" else 32
    seed_list = seeds if seeds is not None else ([7101, 7201, 7301] if preset == "full" else [7101])
    milestones = (1, 200, 400, 800, 1200, 1600) if preset == "full" else ()
    use_cosine = preset == "full"

    # Shared deterministic stream across ALL arms (exposure-matched!)
    g_data = torch.Generator().manual_seed(9001)
    n_train = max(steps * batch_size + batch_size, 256)
    train_y = torch.randint(256, (n_train,), generator=g_data)
    train_x = sensor_v7(train_y, g_data, "moderate")
    anchor_y = torch.randint(256, (n_arch,), generator=g_data)
    anchor_x = sensor_v7(anchor_y, g_data, "pilot")
    eval_sets = {
        "pilot": (sensor_v7(torch.randint(256, (n_eval,), generator=g_data), g_data, "pilot"), None),
        "moderate": (sensor_v7(torch.randint(256, (n_eval,), generator=g_data), g_data, "moderate"), None),
        "stress": (sensor_v7(torch.randint(256, (n_eval,), generator=g_data), g_data, "stress"), None),
        "archive": (anchor_x, anchor_y),
    }
    # Rebuild labels cleanly with matching generator draws
    g_eval = torch.Generator().manual_seed(9002)
    for key, reg in (("pilot", "pilot"), ("moderate", "moderate"), ("stress", "stress")):
        ey = torch.randint(256, (n_eval,), generator=g_eval)
        ex = sensor_v7(ey, g_eval, reg)
        eval_sets[key] = (ex, ey)
    eval_sets["archive"] = (anchor_x, anchor_y)
    stream_sha = _stream_hash(train_x, train_y)

    # Report exact 20M parameter parity even in quick mode (construct config math without heavy train)
    runs = []
    trained_models = {}
    for seed in seed_list:
        x5 = make_x5_model(scale, seed, device)
        x7_muon = Xavier7Core(scale=scale, context_net=x5.context).to(device)
        x7_adam = Xavier7Core(scale=scale, context_net=x5.context).to(device)
        # Share identical initial weights between x7_muon and x7_adam for pure optimizer contrast
        x7_adam.load_state_dict(deepcopy(x7_muon.state_dict()))

        x5_params = sum(p.numel() for p in x5.core.parameters())
        x7_params = sum(p.numel() for p in x7_muon.parameters() if p.requires_grad)

        lr_x5 = 1.2e-4 if preset == "full" else 1.5e-3
        lr_x7_adam = 1.5e-4 if preset == "full" else 1.5e-3

        opt_x5 = torch.optim.AdamW(x5.core.parameters(), lr=lr_x5, foreach=False)
        opt_x7_muon = HexCoreMuonV4Torch(
            x7_muon,
            lr_muon=(1.8e-3 if preset == "full" else 8e-3),
            lr_adamw=(3.5e-4 if preset == "full" else 2e-3),
            lr_gate=(8e-4 if preset == "full" else 3e-3),
        )
        opt_x7_adam = torch.optim.AdamW(
            [p for p in x7_adam.parameters() if p.requires_grad], lr=lr_x7_adam, foreach=False
        )

        r_x5 = _train_one_arm(
            x5, opt_x5, train_x, train_y, anchor_x, anchor_y, eval_sets,
            steps=steps, batch_size=batch_size, device=device, seed=seed,
            label=f"s={seed} x5_adamw" if preset == "full" else "",
            use_cosine=use_cosine, warmup_steps=100, milestone_steps=milestones,
        )
        r_x7m = _train_one_arm(
            x7_muon, opt_x7_muon, train_x, train_y, anchor_x, anchor_y, eval_sets,
            steps=steps, batch_size=batch_size, device=device, seed=seed,
            label=f"s={seed} x7_muonv4" if preset == "full" else "",
            use_cosine=use_cosine, warmup_steps=100, milestone_steps=milestones,
        )
        r_x7a = _train_one_arm(
            x7_adam, opt_x7_adam, train_x, train_y, anchor_x, anchor_y, eval_sets,
            steps=steps, batch_size=batch_size, device=device, seed=seed,
            label=f"s={seed} x7_adamw" if preset == "full" else "",
            use_cosine=use_cosine, warmup_steps=100, milestone_steps=milestones,
        )
        r_x7m["muon_weyl"] = {
            "checks": opt_x7_muon.weyl_checks,
            "projections": opt_x7_muon.weyl_projections,
            "max_spectral_ratio": round(opt_x7_muon.max_spectral_ratio, 4),
        }

        # Calibrate Q1 protected subspace on anchor activations for Exp 2/6
        x7_muon.calibrate_subspace(anchor_x, energy_threshold=0.88)
        x7_adam.calibrate_subspace(anchor_x, energy_threshold=0.88)
        x7_muon.snapshot_adapters()
        x7_adam.snapshot_adapters()

        runs.append(
            {
                "seed": seed,
                "scale": scale,
                "x5_trainable_params": x5_params,
                "x5_dual_backbone_total_est": x5_params * 2,
                "x7_trainable_params": x7_params,
                "arms": {
                    "xavier5_adamw": {k: v for k, v in r_x5.items() if k != "correct_vecs"},
                    "xavier7_muonv4": {k: v for k, v in r_x7m.items() if k != "correct_vecs"},
                    "xavier7_adamw": {k: v for k, v in r_x7a.items() if k != "correct_vecs"},
                },
                "correct_vecs": {
                    "xavier5_adamw": r_x5["correct_vecs"],
                    "xavier7_muonv4": r_x7m["correct_vecs"],
                    "xavier7_adamw": r_x7a["correct_vecs"],
                },
            }
        )
        if seed == seed_list[0]:
            trained_models = {
                "xavier5": x5,
                "xavier7_muonv4": x7_muon,
                "xavier7_adamw": x7_adam,
                "anchor_x": anchor_x,
                "anchor_y": anchor_y,
                "eval_sets": eval_sets,
            }

    return {
        "experience": "exp1_matched_20m_training_arena",
        "preset": preset,
        "scale": scale,
        "steps": steps,
        "batch_size": batch_size,
        "stream_sha256": stream_sha,
        "runs": runs,
        "_artifacts": trained_models,
    }


# ---------------------------------------------------------------------------
# Experience 2: Online Sensor Drift + Viterbi-HMM + Zero-Forgetting Adaptation
# ---------------------------------------------------------------------------
def exp2_online_sensor_drift_adaptation(
    x5_model: nn.Module,
    x7_base: Xavier7Core,
    anchor_x: torch.Tensor,
    anchor_y: torch.Tensor,
    *,
    preset: str = "quick",
    device: str = "cpu",
) -> dict:
    n_stream = 384 if preset == "full" else 48
    n_eval = 512 if preset == "full" else 48
    adapt_steps = 24 if preset == "full" else 2
    regimes = DRIFT_REGIMES if preset == "full" else ("mild_crosstalk", "gain_crosstalk", "sign_shear")

    # Verify M-THM-07 SFPE exact 0.0 logit drift on a cloned model
    sfpe_check = deepcopy(x7_base).to(device).eval()
    probe_x = anchor_x[:16].to(device)
    with torch.no_grad():
        logits_before = sfpe_check(probe_x)
    grown = 0
    for layer in sfpe_check.subspace_layers().values():
        grown += layer.expand_if_saturated(add_rank=4, force=True, max_total_rank=96)
    with torch.no_grad():
        logits_after = sfpe_check(probe_x)
    sfpe_drift = float((logits_before - logits_after).abs().max().item())

    # Known simple sparse world for evaluating Viterbi-HMM temporal decoding lift
    world_tbl = _build_sparse_table(seed=33)

    per_regime = {}
    for reg_i, regime in enumerate(regimes):
        g = torch.Generator().manual_seed(8100 + reg_i * 17)
        # Build coherent trajectory from world_tbl
        states_traj = [int(torch.randint(256, (1,), generator=g).item())]
        acts_traj = []
        for _ in range(n_stream - 1):
            a = int(torch.randint(8, (1,), generator=g).item())
            acts_traj.append(a)
            states_traj.append(int(world_tbl[states_traj[-1], a]))
        sy = torch.tensor(states_traj, dtype=torch.long)
        sx = sensor_v7(sy, g, regime)
        ey = torch.randint(256, (n_eval,), generator=g)
        ex = sensor_v7(ey, g, regime)

        # Evaluate Xavier 5 frozen
        x5_hits, x5_tot, _ = _eval_model(x5_model, ex, ey, device)

        # Evaluate 4 controlled Xavier 7 arms
        arm_results = {"xavier5_frozen": {"stream_acc": round(x5_hits / x5_tot, 5)}}
        for mode in ("frozen", "naive_online", "replay_only", "xavier7_consolidated"):
            m = deepcopy(x7_base).to(device)
            if mode == "xavier7_consolidated":
                m.calibrator.reset_online()
                m.calibrator.observe_batch(sx[: min(64, len(sx))])
            else:
                m.calibrator.set_enabled(False)

            pre_h, pre_n, _ = _eval_model(m, ex, ey, device)
            arch_pre, arch_n, _ = _eval_model(m, anchor_x, anchor_y, device)

            # Viterbi-HMM decode on drifted stream for temporal-consistency lift
            v_lift = 0.0
            if mode == "xavier7_consolidated":
                raw_s = m.decode(sx.to(device))[0].cpu()
                vit_s = m.decode_viterbi_sequence(sx, acts_traj, world_tbl).cpu()
                raw_acc = float((raw_s == sy).float().mean().item())
                vit_acc = float((vit_s == sy).float().mean().item())
                v_lift = round(vit_acc - raw_acc, 5)
                pseudo_y = vit_s
            else:
                pseudo_y = m.decode(sx.to(device))[0].cpu()

            if mode != "frozen":
                for k in range(adapt_steps):
                    sl = slice((k * 24) % max(1, len(sx) - 24), (k * 24) % max(1, len(sx) - 24) + 24)
                    m.online_adapt_step(
                        sx[sl], pseudo_y[sl], anchor_x, anchor_y,
                        mode=mode, lr=4e-4, consolidate_every=2,
                    )

            post_h, post_n, _ = _eval_model(m, ex, ey, device)
            arch_post, _, _ = _eval_model(m, anchor_x, anchor_y, device)
            arm_results[f"xavier7_{mode}"] = {
                "pre_acc": round(pre_h / pre_n, 5),
                "post_acc": round(post_h / post_n, 5),
                "archive_pre": round(arch_pre / arch_n, 5),
                "archive_post": round(arch_post / arch_n, 5),
                "archive_retention": round(arch_post / max(1, arch_pre), 5),
                "viterbi_lift": v_lift,
                "expansions": m.online_stats["expansions"],
                "rollbacks": m.online_stats["rollbacks"],
            }
        per_regime[regime] = arm_results

    return {
        "experience": "exp2_online_sensor_drift_adaptation",
        "preset": preset,
        "sfpe_expanded_rank": grown,
        "sfpe_exact_logit_drift": sfpe_drift,
        "regimes": per_regime,
    }


# ---------------------------------------------------------------------------
# Experience 3: Paid Active VOI Counterfactual Switching (Zero-Overlap OOD)
# ---------------------------------------------------------------------------
def _exact_voi_oracle(p: float, cost: float, q_sensor: float, rc: float, rw: float, ra: float) -> str:
    ev_a = p * rc - (1.0 - p) * rw
    ev_b = (1.0 - p) * rc - p * rw
    ev_ans = max(ev_a, ev_b)
    ev_abs = ra
    # Expected value after querying noisy binary sensor of reliability q_sensor
    p_z1 = p * q_sensor + (1.0 - p) * (1.0 - q_sensor)
    p_z0 = 1.0 - p_z1
    p_post1 = (p * q_sensor) / max(1e-12, p_z1)
    p_post0 = (p * (1.0 - q_sensor)) / max(1e-12, p_z0)
    ev_post1 = max(p_post1 * rc - (1.0 - p_post1) * rw, (1.0 - p_post1) * rc - p_post1 * rw, ra)
    ev_post0 = max(p_post0 * rc - (1.0 - p_post0) * rw, (1.0 - p_post0) * rc - p_post0 * rw, ra)
    ev_q = p_z1 * ev_post1 + p_z0 * ev_post0 - cost
    best = max((ev_ans, "ANSWER"), (ev_q, "QUERY"), (ev_abs, "ABSTAIN"), key=lambda kv: kv[0])
    return best[1]


def _build_voi_pairs(seed: int, n_train: int, n_confirm: int):
    rng = random.Random(seed)
    seen_hashes: set[str] = set()

    def make_split(n_pairs: int, split_name: str):
        pairs = []
        types = ("Q<->A", "Q<->Ab", "A<->Ab")
        for i in range(n_pairs):
            ptype = types[i % 3]
            for _ in range(500):
                rc = 1.2
                rw = 1.2
                ra = 0.25
                q_s = 0.94
                if ptype == "Q<->A":
                    p0 = round(rng.uniform(0.70, 0.85), 3)
                    c_l = round(rng.uniform(0.05, 0.22), 3)
                    c_r = round(rng.uniform(0.50, 0.90), 3)
                    pl, pr = p0, p0
                elif ptype == "Q<->Ab":
                    p0 = round(rng.uniform(0.42, 0.58), 3)
                    c_l = round(rng.uniform(0.08, 0.35), 3)
                    c_r = round(rng.uniform(0.75, 1.10), 3)
                    pl, pr = p0, p0
                else:
                    c0 = round(rng.uniform(0.90, 1.20), 3)
                    c_l, c_r = c0, c0
                    pl = round(rng.uniform(0.78, 0.92), 3)
                    pr = round(rng.uniform(0.42, 0.58), 3)
                al = _exact_voi_oracle(pl, c_l, q_s, rc, rw, ra)
                ar = _exact_voi_oracle(pr, c_r, q_s, rc, rw, ra)
                if al == ar:
                    continue
                if ptype == "Q<->A" and {al, ar} != {"QUERY", "ANSWER"}:
                    continue
                if ptype == "Q<->Ab" and {al, ar} != {"QUERY", "ABSTAIN"}:
                    continue
                if ptype == "A<->Ab" and {al, ar} != {"ANSWER", "ABSTAIN"}:
                    continue
                hl = sha256(f"{pl}:{c_l}:{q_s}".encode()).hexdigest()
                hr = sha256(f"{pr}:{c_r}:{q_s}".encode()).hexdigest()
                if hl in seen_hashes or hr in seen_hashes or hl == hr:
                    continue
                seen_hashes.add(hl)
                seen_hashes.add(hr)
                y_true = 1 if rng.random() < pl else 0
                z_draw = y_true if rng.random() < q_s else (1 - y_true)
                pairs.append(
                    (
                        {"p": pl, "cost": c_l, "q": q_s, "rc": rc, "rw": rw, "ra": ra, "y": y_true, "z": z_draw, "opt": al, "type": ptype, "hash": hl, "split": split_name},
                        {"p": pr, "cost": c_r, "q": q_s, "rc": rc, "rw": rw, "ra": ra, "y": y_true, "z": z_draw, "opt": ar, "type": ptype, "hash": hr, "split": split_name},
                    )
                )
                break
        return pairs

    train = make_split(n_train, "train")
    confirm = make_split(n_confirm, "confirm")
    tr_h = {side["hash"] for pair in train for side in pair}
    cf_h = {side["hash"] for pair in confirm for side in pair}
    assert len(tr_h & cf_h) == 0, "OOD firewall violation!"
    return train, confirm


def exp3_paid_active_voi_counterfactual(
    x7_core: Xavier7Core,
    *,
    preset: str = "quick",
    device: str = "cpu",
) -> dict:
    n_train = 240 if preset == "full" else 48
    n_confirm = 96 if preset == "full" else 24
    train_epochs = 80 if preset == "full" else 25
    train_pairs, confirm_pairs = _build_voi_pairs(5501, n_train, n_confirm)

    act_to_idx = {"ANSWER": 0, "QUERY": 1, "ABSTAIN": 2}
    voc_head = FactoredVoCHead(x7_core.cfg.d_model).to(device)
    opt = torch.optim.AdamW(voc_head.parameters(), lr=3e-3, weight_decay=1e-3, foreach=False)

    def feat_row(item: dict) -> torch.Tensor:
        p = item["p"]
        ent = -(p * math.log(max(p, 1e-6)) + (1 - p) * math.log(max(1 - p, 1e-6))) / math.log(2.0)
        margin = abs(2.0 * p - 1.0)
        err = 1.0 - max(p, 1.0 - p)
        return torch.tensor(
            [ent, margin, err, max(p, 1.0 - p), 0.0, item["cost"], item["rc"], item["ra"]],
            dtype=torch.float32,
        )

    tr_stats = torch.stack([feat_row(s) for pair in train_pairs for s in pair]).to(device)
    tr_y = torch.tensor([act_to_idx[s["opt"]] for pair in train_pairs for s in pair], dtype=torch.long, device=device)
    tr_h = torch.zeros(len(tr_stats), x7_core.cfg.d_model, device=device)

    voc_head.train()
    for _ in range(train_epochs):
        logits, p_corr = voc_head(tr_h, tr_stats)
        loss = F.cross_entropy(logits[:, :3], tr_y) + 0.2 * F.mse_loss(p_corr, tr_stats[:, 3])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    def realized_utility(item: dict, action: str) -> float:
        if action == "ANSWER":
            return item["rc"] if item["y"] == 1 else -item["rw"]
        if action == "ABSTAIN":
            return item["ra"]
        # Real QUERY execution: pay cost, observe noisy z, pick Bayes-optimal terminal action
        z = item["z"]
        q = item["q"]
        p = item["p"]
        p_post = (p * q) / max(1e-12, p * q + (1 - p) * (1 - q)) if z == 1 else (p * (1 - q)) / max(1e-12, p * (1 - q) + (1 - p) * q)
        if p_post * item["rc"] - (1 - p_post) * item["rw"] >= item["ra"]:
            return (item["rc"] if item["y"] == 1 else -item["rw"]) - item["cost"]
        return item["ra"] - item["cost"]

    voc_head.eval()
    policies = ("xavier7_voc", "xavier5_confidence", "fixed_answer", "always_query", "exact_voi_oracle")
    both_ok = {p: 0 for p in policies}
    util_sum = {p: 0.0 for p in policies}
    pair_correct_vec = {p: [] for p in policies}

    with torch.no_grad():
        for left, right in confirm_pairs:
            for pol in policies:
                acts = []
                for side in (left, right):
                    if pol == "xavier7_voc":
                        st = feat_row(side)[None].to(device)
                        lg, _ = voc_head(torch.zeros(1, x7_core.cfg.d_model, device=device), st)
                        act = ("ANSWER", "QUERY", "ABSTAIN")[int(lg[:, :3].argmax(-1).item())]
                    elif pol == "xavier5_confidence":
                        # Xavier 5 lacks VoC cost head -> fixed confidence threshold
                        act = "ANSWER" if max(side["p"], 1 - side["p"]) >= 0.72 else "QUERY"
                    elif pol == "fixed_answer":
                        act = "ANSWER"
                    elif pol == "always_query":
                        act = "QUERY"
                    else:
                        act = side["opt"]
                    acts.append(act)
                    util_sum[pol] += realized_utility(side, act)
                ok = acts[0] == left["opt"] and acts[1] == right["opt"]
                both_ok[pol] += int(ok)
                pair_correct_vec[pol].append(ok)

    n_p = len(confirm_pairs)
    return {
        "experience": "exp3_paid_active_voi_counterfactual",
        "preset": preset,
        "firewall_zero_overlap": True,
        "n_train_pairs": len(train_pairs),
        "n_confirm_pairs": n_p,
        "policies": {
            p: {
                "both_sides_hits": both_ok[p],
                "both_sides_acc": round(both_ok[p] / max(1, n_p), 5),
                "mean_realized_utility": round(util_sum[p] / max(1, 2 * n_p), 5),
            }
            for p in policies
        },
        "pair_correct_vec": pair_correct_vec,
    }


# ---------------------------------------------------------------------------
# Experience 4: 8 Unfamiliar Non-Sparse Dynamics + Active EIG Exploration
# ---------------------------------------------------------------------------
def exp4_unfamiliar_dynamics_and_eig(*, preset: str = "quick", device: str = "cpu") -> dict:
    families = ALL_RULE_FAMILIES if preset == "full" else ("xor_parity", "nibble_rotate_add", "feistel_round")
    n_fit = 256 if preset == "full" else 160
    fista_steps = 240 if preset == "full" else 90
    mlp_steps = 200 if preset == "full" else 60
    seeds = [101, 202, 303, 404, 505] if preset == "full" else [101]

    by_family = {}
    for fam in families:
        f_x5, f_x6, f_x7 = [], [], []
        for sd in seeds:
            rng = random.Random(sd * 97 + len(fam))
            tbl = _build_rule_table(fam, seed=sd * 31 + len(fam))
            rows = []
            s = rng.randrange(256)
            for _ in range(n_fit):
                a = rng.randrange(8)
                t = int(tbl[s, a])
                rows.append((s, a, t))
                s = t
            # Xavier 5: sparse symbolic estimator
            c5 = estimate5(rows, robust=True)
            if c5 is not None:
                f_x5.append(float((render5(c5) == tbl).mean()))
            else:
                f_x5.append(0.0)
            # Xavier 6: standard Walsh-Fourier FISTA + GELU residual
            d6 = GeneralNeuralDynamics()
            if d6.fit_transitions(rows, device=device, steps=fista_steps):
                f_x6.append(float((d6.render_table() == tbl).mean()))
            else:
                f_x6.append(0.0)
            # Xavier 7: Huber-robust Walsh-Fourier FISTA + Action-FiLM residual
            d7 = HuberWalshResidualDynamics()
            if d7.fit_transitions(rows, device=device, steps=fista_steps, mlp_steps=mlp_steps):
                f_x7.append(float((d7.render_table() == tbl).mean()))
            else:
                f_x7.append(0.0)
        by_family[fam] = {
            "split": "heldout" if fam in HELDOUT_RULE_FAMILIES else "dev",
            "xavier5_sparse": round(float(np.mean(f_x5)), 5),
            "xavier6_walsh": round(float(np.mean(f_x6)), 5),
            "xavier7_huber_film": round(float(np.mean(f_x7)), 5),
        }

    # Active EIG vs Random exploration ablation on xor_parity
    exp_tbl = _build_rule_table("xor_parity", seed=777)
    exp_steps = 256 if preset == "full" else 96
    curve_pts = (64, 96, 128, 160, 192, 256) if preset == "full" else (48, 96)
    eig_scores = {}
    for strat in ("active_eig", "random"):
        rng = random.Random(4242)
        tr = Tracker7(device=device, use_neural_fallback=True, neural_steps=100, mlp_steps=50)
        s = rng.randrange(256)
        tr.previous = s
        first_good = -1
        curve_e = []
        for step in range(1, exp_steps + 1):
            a = tr.explore_action_eig() if strat == "active_eig" else rng.randrange(8)
            t = int(exp_tbl[s, a])
            tr.update(a, t)
            s = t
            acc_now = float((tr.table == exp_tbl).mean()) if tr.table is not None else 0.0
            if first_good < 0 and acc_now >= 0.85:
                first_good = step
            if step in curve_pts:
                curve_e.append({"step": step, "acc": round(acc_now, 5)})
        final_acc = float((tr.table == exp_tbl).mean()) if tr.table is not None else 0.0
        eig_scores[strat] = {"final_acc": round(final_acc, 5), "steps_to_85pct": first_good, "curve": curve_e}

    return {
        "experience": "exp4_unfamiliar_dynamics_and_eig",
        "preset": preset,
        "families": by_family,
        "exploration_ablation": eig_scores,
    }


# ---------------------------------------------------------------------------
# Experience 5: 64-World Tombstone Memory + Compositional Depth 2..12 Planning
# ---------------------------------------------------------------------------
def exp5_long_horizon_tombstone_and_compositional(*, preset: str = "quick", device: str = "cpu") -> dict:
    n_distinct = 52 if preset == "full" else 20
    n_returns = 12 if preset == "full" else 4
    phase_steps = 256 if preset == "full" else 160
    worlds = [_build_sparse_table(1000 + i * 17) for i in range(n_distinct)]
    rng = random.Random(2025)

    def run_tracker(kind: str):
        if kind == "x5":
            tr = Tracker5(robust=True)
        elif kind == "x6":
            tr = Tracker6(capacity=64, robust=True, use_neural_fallback=False, device=device)
        else:
            tr = Tracker7(capacity=96, robust=True, use_neural_fallback=False, device=device)
        s = rng.randrange(256)
        tr.previous = s
        late_ok = 0
        return_ok = 0
        for wi, tbl in enumerate(worlds):
            for _ in range(phase_steps):
                a = rng.randrange(8)
                t = int(tbl[s, a])
                tr.update(a, t)
                s = t
            if wi >= max(0, n_distinct - 16) and tr.table is not None and float((tr.table == tbl).mean()) >= 0.90:
                late_ok += 1
        for r_i in range(n_returns):
            tbl = worlds[r_i]
            for _ in range(phase_steps):
                a = rng.randrange(8)
                t = int(tbl[s, a])
                tr.update(a, t)
                s = t
            if tr.table is not None and float((tr.table == tbl).mean()) >= 0.90:
                return_ok += 1

        # Explicit revocation / tombstone test (4 worlds in full, 2 in quick)
        ghost_leaks = 0
        n_revoke = 4 if preset == "full" else 2
        if kind == "x7":
            for idx in range(min(n_revoke, len(tr.schemas))):
                tr.tombstone_world(idx, reason="explicit_revocation")
            # Confirm tombstoned schemas are NEVER recalled even on their exact old transitions
            for idx in range(min(n_revoke, len(tr.schemas))):
                if tr.active == idx:
                    ghost_leaks += 1
            for _ in range(64):
                tbl = worlds[0]
                a = rng.randrange(8)
                t = int(tbl[s, a])
                tr.update(a, t)
                s = t
                if tr.active in range(n_revoke) and tr.schemas[tr.active].tombstoned:
                    ghost_leaks += 1
        return {
            "stored_schemas": len(tr.models),
            "late_worlds_hit": late_ok,
            "late_worlds_total": min(16, n_distinct),
            "returns_hit": return_ok,
            "returns_total": n_returns,
            "refusals": int(getattr(tr, "refusals", 0)),
            "tombstones": int(getattr(tr, "tombstones", 0)),
            "ghost_leaks": ghost_leaks,
        }

    mem = {k: run_tracker(k) for k in ("x5", "x6", "x7")}

    # 5B: Compositional planning at depths 2, 4, 6, 8, 10, 12 on learned world
    depths = (2, 4, 6, 8, 10, 12) if preset == "full" else (2, 4, 8)
    tbl_p = _build_sparse_table(444)
    planning = {}
    for d in depths:
        solved = 0
        n_trials = 12 if preset == "full" else 4
        for tr_i in range(n_trials):
            start = (tr_i * 19 + d) % 256
            cur = start
            for _ in range(d):
                cur = int(tbl_p[cur, rng.randrange(8)])
            plan = compose(tbl_p.tolist(), start, [cur])
            if plan is not None:
                sim = start
                for seg in plan:
                    for op in seg:
                        sim = int(tbl_p[sim, op])
                solved += int(sim == cur)
        planning[f"depth_{d}"] = {"solved": solved, "total": n_trials}

    return {
        "experience": "exp5_long_horizon_tombstone_and_compositional",
        "preset": preset,
        "memory_and_tombstones": mem,
        "compositional_planning": planning,
    }


# ---------------------------------------------------------------------------
# Experience 6: Palantiri Frozen-Weight Causal Ablations (SHA-256 Custody)
# ---------------------------------------------------------------------------
def exp6_palantiri_causal_ablations(
    x7_core: Xavier7Core,
    anchor_x: torch.Tensor,
    anchor_y: torch.Tensor,
    *,
    preset: str = "quick",
    device: str = "cpu",
) -> dict:
    model = deepcopy(x7_core).to(device).eval()
    g = torch.Generator().manual_seed(6601)
    n_eval = 256 if preset == "full" else 48
    ey = torch.randint(256, (n_eval,), generator=g)
    ex = sensor_v7(ey, g, "gain_crosstalk")
    model.calibrator.reset_online()
    model.calibrator.observe_batch(ex)

    sha_before = weight_digest(model)
    base_h, base_n, _ = _eval_model(model, ex, ey, device)
    base_acc = base_h / max(1, base_n)

    ablations = {}
    for name, kwargs in (
        ("disable_state_scan", {"disable_state_scan": True}),
        ("disable_subspace_adapters", {"disable_subspace_adapters": True}),
        ("disable_whitening", {"disable_whitening": True}),
    ):
        with model.causal_ablation_context(**kwargs):
            ah, an, _ = _eval_model(model, ex, ey, device)
            acc = ah / max(1, an)
            ablations[name] = {
                "acc": round(acc, 5),
                "causal_delta": round(base_acc - acc, 5),
            }

    # Check logit sensitivity even on small quick models
    with torch.no_grad():
        ref_logits = model(ex[:16].to(device))
        with model.causal_ablation_context(disable_state_scan=True):
            noscan_logits = model(ex[:16].to(device))
        with model.causal_ablation_context(disable_whitening=True):
            nowhite_logits = model(ex[:16].to(device))
    ablations["disable_state_scan"]["max_logit_delta"] = round(
        float((ref_logits - noscan_logits).abs().max().item()), 6
    )
    ablations["disable_whitening"]["max_logit_delta"] = round(
        float((ref_logits - nowhite_logits).abs().max().item()), 6
    )

    sha_after = weight_digest(model)
    assert sha_before == sha_after, "Palantiri custody violation: weights mutated during causal ablation!"

    return {
        "experience": "exp6_palantiri_causal_ablations",
        "preset": preset,
        "weights_sha256_before": sha_before,
        "weights_sha256_after": sha_after,
        "weights_immutable_verified": sha_before == sha_after,
        "baseline_gain_crosstalk_acc": round(base_acc, 5),
        "ablations": ablations,
    }
