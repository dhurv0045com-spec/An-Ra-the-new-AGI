"""DIA-85: Lifelong Memory Across 120-Episode Interleaved Streams (`K_max = 12`).

Leaves all prior modules untouched. Compares 5 continual architectures:
  1. fresh_no_memory             - Scratch compositional_predict per episode.
  2. naive_fifo_bank             - FIFO (K=12), no noise gate, loose pooling.
  3. lru_skillbank_v2            - LRU (K=12), structured-pooling guard, no consolidation/drift.
  4. consolidated_lifelong_memory - Admission gate + dual episodic/GF(2) consolidation +
                                   obsolete-belief conflict replacement + LFU-recency utility eviction.
  5. ewc_mlp_continual           - Shared MLP trained across 120 episodes with diagonal Fisher EWC.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .compositional_lib import compositional_predict, predict_gf2, ransac_gf2_discover
from .continual_hbma import calibrated_meta_bma
from .neuro_bma import WIDE_FAMILIES, build_wide_world

MEM_ARMS = (
    "fresh_no_memory",
    "naive_fifo_bank",
    "lru_skillbank_v2",
    "consolidated_lifelong_memory",
    "ewc_mlp_continual",
)


@dataclass
class MemorySlot:
    slot_id: int
    x_buf: np.ndarray
    y_buf: np.ndarray
    log_marginal: float
    w_null: float
    gf2: dict[str, Any] = field(default_factory=dict)
    use_count: int = 1
    last_used: int = 0
    conflict_strikes: int = 0
    tag: str = ""


def _fast_slot_screen_agree(slot: MemorySlot, x_cur: np.ndarray, y_cur: np.ndarray) -> float:
    """Fast proxy agreement score in [0, 1] used to pre-rank slots before exact BMA check."""
    if slot.gf2.get("found"):
        ws = list(slot.gf2["wires"])
        pred = np.bitwise_xor.reduce(x_cur[:, ws], axis=1) ^ int(slot.gf2["inv"])
        return float((pred == y_cur).mean())
    # Nearest-neighbor Hamming agreement fallback
    xb = slot.x_buf.astype(np.float32)
    xc = x_cur.astype(np.float32)
    dists = np.abs(xc[:, None, :] - xb[None, :, :]).sum(axis=2)
    nn_idx = np.argmin(dists, axis=1)
    return float((slot.y_buf[nn_idx] == y_cur).mean())


class LifelongMemoryBank:
    """Unified bounded-slot memory supporting `naive_fifo`, `lru_v2`, and `consolidated` modes."""

    def __init__(self, mode: str, *, max_slots: int = 12, max_buf: int = 96) -> None:
        if mode not in ("naive_fifo", "lru_v2", "consolidated"):
            raise ValueError(f"Unknown mode: {mode!r}")
        self.mode = mode
        self.max_slots = int(max_slots)
        self.max_buf = int(max_buf)
        self._slots: list[MemorySlot] = []
        self._next_id = 0
        self._step = 0
        self.noise_admitted = 0
        self.max_len_seen = 0

    def __len__(self) -> int:
        return len(self._slots)

    def _evict_one(self) -> None:
        if not self._slots:
            return
        if self.mode == "naive_fifo":
            self._slots.pop(0)
        elif self.mode == "lru_v2":
            vi = min(range(len(self._slots)), key=lambda i: (self._slots[i].last_used, self._slots[i].slot_id))
            self._slots.pop(vi)
        else:  # consolidated: LFU + recency utility minus conflict penalty
            vi = min(
                range(len(self._slots)),
                key=lambda i: (
                    2.0 * math.log1p(self._slots[i].use_count)
                    + 0.03 * self._slots[i].last_used
                    - 1.5 * self._slots[i].conflict_strikes,
                    self._slots[i].slot_id,
                ),
            )
            self._slots.pop(vi)

    def process_episode(
        self,
        x_tr: np.ndarray,
        y_tr: np.ndarray,
        x_te: np.ndarray,
        *,
        seed: int = 8501,
        is_noise: bool = False,
    ) -> dict[str, Any]:
        """Query memory, predict on `x_te`, and consolidate/admit/evict strictly within `K_max`."""
        self._step += 1
        xi = np.asarray(x_tr, dtype=np.intp)
        yi = np.asarray(y_tr, dtype=np.intp)
        qi = np.asarray(x_te, dtype=np.intp)

        # Compute fresh baseline on current episode (fast RANSAC-GF(2) + BMA)
        cur_bma = calibrated_meta_bma(xi, yi, qi, use_retrieval=False, return_components=True)
        cur_gf = ransac_gf2_discover(xi, yi, n_trials=48, seed=seed, min_log_bf=3.5)
        cur_ll = float(cur_bma["log_marginal"])
        cur_wn = float(cur_bma["w_null"])

        # Candidate recall: rank slots by fast agreement, check exact Bayes factor on top-3!
        recalled_slot: MemorySlot | None = None
        best_bf = -1e18
        if self._slots:
            ranked = sorted(
                self._slots,
                key=lambda s: _fast_slot_screen_agree(s, xi, yi),
                reverse=True,
            )[:3]
            for slot in ranked:
                # Obsolete-belief conflict check for consolidated mode on GF(2) slots
                if self.mode == "consolidated" and slot.gf2.get("found"):
                    ag = _fast_slot_screen_agree(slot, xi, yi)
                    if ag < 0.65:
                        # Conflicting evidence — skip stale recall!
                        continue
                xp = np.vstack([slot.x_buf, xi])
                yp = np.concatenate([slot.y_buf, yi])
                rp = calibrated_meta_bma(xp, yp, None, use_retrieval=False, return_components=True)
                indep_ll = cur_ll + slot.log_marginal
                wn_p = float(rp["w_null"])
                if self.mode == "naive_fifo":
                    bf = float(rp["log_marginal"]) - indep_ll
                    ok = bf > 1.5
                else:
                    bf = float(rp["ll_struct"]) - indep_ll
                    ok = (bf > 3.0) and (wn_p < 0.25)
                if ok and bf > best_bf:
                    best_bf = bf
                    recalled_slot = slot

        # Also check pure GF(2) exact procedural match (super fast & sharp for parity3/4!)
        if recalled_slot is None and self.mode == "consolidated" and self._slots:
            for slot in self._slots:
                if slot.gf2.get("found"):
                    ag = _fast_slot_screen_agree(slot, xi, yi)
                    if ag >= 0.78:
                        # Compute exact Binomial LLR vs null for recalled mask
                        n_ag = round(ag * len(yi))
                        if n_ag >= len(yi) - 10:
                            recalled_slot = slot
                            best_bf = 10.0
                            break

        recalled = recalled_slot is not None
        if recalled_slot is not None:
            recalled_slot.last_used = self._step
            recalled_slot.use_count += 1
            xp = np.vstack([recalled_slot.x_buf, xi])
            yp = np.concatenate([recalled_slot.y_buf, yi])
            if self.mode == "consolidated" and recalled_slot.gf2.get("found"):
                # Verify pooled GF(2) hypothesis vs pooled BMA
                ws = list(recalled_slot.gf2["wires"])
                n_ag_all = int(((np.bitwise_xor.reduce(xp[:, ws], axis=1) ^ int(recalled_slot.gf2["inv"])) == yp).sum())
                eps_pool = max(0.02, min(0.45, 1.0 - n_ag_all / len(yp)))
                p_pred = np.where((np.bitwise_xor.reduce(qi[:, ws], axis=1) ^ int(recalled_slot.gf2["inv"])) == 1, 1.0 - eps_pool, eps_pool)
                if self.mode == "consolidated":
                    recalled_slot.x_buf = xp[-self.max_buf :].copy()
                    recalled_slot.y_buf = yp[-self.max_buf :].copy()
                    recalled_slot.gf2["eps_hat"] = eps_pool
            else:
                pred_res = calibrated_meta_bma(xp, yp, qi, use_retrieval=False)
                p_pred = np.asarray(pred_res["p"], dtype=np.float64)
                if self.mode == "consolidated":
                    recalled_slot.x_buf = xp[-self.max_buf :].copy()
                    recalled_slot.y_buf = yp[-self.max_buf :].copy()
                    recalled_slot.log_marginal = float(pred_res["log_marginal"])
                    recalled_slot.w_null = float(pred_res["w_null"])
        else:
            # No slot recalled: use compositional GF(2) + BMA prediction
            if cur_gf["found"] and float(cur_gf["log_bf"]) >= float(cur_bma["log_bf_struct"]):
                p_pred = predict_gf2(cur_gf, qi)
            else:
                p_pred = np.asarray(cur_bma["p"], dtype=np.float64)

            # Admission decision
            admit = True
            if self.mode == "consolidated":
                admit = (cur_wn < 0.30) or (bool(cur_gf["found"]) and float(cur_gf["log_bf"]) >= 4.0)
            if admit:
                if is_noise:
                    self.noise_admitted += 1
                if len(self._slots) >= self.max_slots:
                    self._evict_one()
                self._slots.append(
                    MemorySlot(
                        slot_id=self._next_id,
                        x_buf=xi[-self.max_buf :].copy(),
                        y_buf=yi[-self.max_buf :].copy(),
                        log_marginal=cur_ll,
                        w_null=cur_wn,
                        gf2=dict(cur_gf) if self.mode == "consolidated" else {},
                        use_count=1,
                        last_used=self._step,
                    )
                )
                self._next_id += 1

        self.max_len_seen = max(self.max_len_seen, len(self._slots))
        assert len(self._slots) <= self.max_slots
        return {
            "p": np.asarray(p_pred, dtype=np.float64),
            "recalled": recalled,
            "n_slots": len(self._slots),
            "w_null": cur_wn,
        }


class EWCContinualMLP:
    """Shared PyTorch MLP (`width=64`) trained continually with diagonal Fisher EWC."""

    def __init__(self, d: int = 16, width: int = 64, lam: float = 25.0, seed: int = 85) -> None:
        torch.manual_seed(int(seed))
        self.net = nn.Sequential(
            nn.Linear(d, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1)
        )
        self.lam = float(lam)
        self.fisher: dict[str, torch.Tensor] | None = None
        self.prev_p: dict[str, torch.Tensor] | None = None

    def process_episode(self, x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray) -> np.ndarray:
        xt = torch.from_numpy((x_tr.astype(np.float32) * 2.0) - 1.0)
        yt = torch.from_numpy(y_tr.astype(np.float32))
        xq = torch.from_numpy((x_te.astype(np.float32) * 2.0) - 1.0)
        opt = torch.optim.AdamW(self.net.parameters(), lr=8e-3, weight_decay=1e-2)
        self.net.train()
        for _ in range(35):
            loss = F.binary_cross_entropy_with_logits(self.net(xt).squeeze(-1), yt)
            if self.fisher is not None and self.prev_p is not None:
                ewc = torch.tensor(0.0)
                for n, p in self.net.named_parameters():
                    ewc = ewc + (self.fisher[n] * (p - self.prev_p[n]) ** 2).sum()
                loss = loss + 0.5 * self.lam * ewc
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        # Update running Fisher & anchor params
        self.net.eval()
        self.net.zero_grad(set_to_none=True)
        loss_f = F.binary_cross_entropy_with_logits(self.net(xt).squeeze(-1), yt)
        loss_f.backward()
        new_f = {n: (p.grad.detach().clone() ** 2) for n, p in self.net.named_parameters() if p.grad is not None}
        if self.fisher is None:
            self.fisher = new_f
        else:
            self.fisher = {n: 0.85 * self.fisher[n] + 0.15 * new_f[n] for n in new_f}
        self.prev_p = {n: p.detach().clone() for n, p in self.net.named_parameters()}
        with torch.no_grad():
            return torch.sigmoid(self.net(xq).squeeze(-1)).numpy().astype(np.float64)


def build_120_episode_stream(stream_idx: int) -> list[dict[str, Any]]:
    """Generate one deterministic 120-episode interleaved stream (8 core + 2 drift + 48 novel + 12 noise)."""
    base = 985000000 + int(stream_idx) * 100000
    rng = np.random.default_rng(base)
    fams = ("parity3", "xor_pair_and", "novel", "cascade", "major_pairs")

    # 8 recurring core skills
    core_defs = []
    for ci in range(8):
        kind = "parity3" if ci in (0, 1) else ("xor_pair_and" if ci in (2, 3) else fams[ci % len(fams)])
        core_defs.append((ci, kind, base + 100 + ci))

    # 2 drifted/obsolete skills (switch oracle at episode >= 60!)
    drift_defs = [
        (0, "parity3", base + 500, base + 600),
        (1, "xor_pair_and", base + 501, base + 601),
    ]

    # Schedule: 48 recurring (6 each) + 12 drifted (6 each) + 48 novel + 12 noise = 120
    first_half: list[tuple[str, int]] = []
    second_half: list[tuple[str, int]] = []
    for ci in range(8):
        first_half.extend([("core", ci)] * 3)
        second_half.extend([("core", ci)] * 3)
    for di in range(2):
        first_half.extend([("drift_pre", di)] * 3)
        second_half.extend([("drift_post", di)] * 3)
    for ni in range(24):
        first_half.append(("novel", ni))
        second_half.append(("novel", 24 + ni))
    for zi in range(6):
        first_half.append(("noise", zi))
        second_half.append(("noise", 6 + zi))

    rng.shuffle(first_half)
    rng.shuffle(second_half)
    schedule = first_half + second_half
    assert len(schedule) == 120

    episodes: list[dict[str, Any]] = []
    for ep_i, (etype, tid) in enumerate(schedule):
        esid = base + 10000 + ep_i
        if etype == "core":
            _, kind, osid = core_defs[tid]
            _, _, _, _, co, _ = build_wide_world(osid, kind, 16, 0.0, 8, 8)
            erng = np.random.default_rng(esid)
            x_all = erng.integers(0, 2, size=(100, 16), dtype=np.intp)
            yc = np.array([co(r) for r in x_all], dtype=np.intp)
        elif etype in ("drift_pre", "drift_post"):
            _, kind, pre_sid, post_sid = drift_defs[tid]
            osid = pre_sid if etype == "drift_pre" else post_sid
            _, _, _, _, co, _ = build_wide_world(osid, kind, 16, 0.0, 8, 8)
            erng = np.random.default_rng(esid)
            x_all = erng.integers(0, 2, size=(100, 16), dtype=np.intp)
            yc = np.array([co(r) for r in x_all], dtype=np.intp)
        elif etype == "novel":
            kind = WIDE_FAMILIES[tid % len(WIDE_FAMILIES)]
            erng = np.random.default_rng(esid)
            _, _, _, _, co, _ = build_wide_world(base + 2000 + tid, kind, 16, 0.0, 8, 8)
            x_all = erng.integers(0, 2, size=(100, 16), dtype=np.intp)
            yc = np.array([co(r) for r in x_all], dtype=np.intp)
        else:  # fair Bernoulli(0.5) noise
            erng = np.random.default_rng(esid)
            x_all = erng.integers(0, 2, size=(100, 16), dtype=np.intp)
            yc = erng.integers(0, 2, size=100, dtype=np.intp)

        x_tr, x_te = x_all[:36], x_all[36:]
        y_tr = yc[:36] ^ (erng.random(36) < 0.12).astype(np.intp) if etype != "noise" else yc[:36]
        y_te = yc[36:]
        episodes.append({
            "ep": ep_i,
            "etype": etype,
            "tid": tid,
            "sid": esid,
            "x_tr": x_tr,
            "y_tr": y_tr,
            "x_te": x_te,
            "y_te": y_te,
        })
    return episodes


def run_fresh_episode(ep: dict[str, Any]) -> np.ndarray:
    res = compositional_predict(ep["x_tr"], ep["y_tr"], ep["x_te"], seed=ep["sid"], n_gf2_trials=48)
    return np.asarray(res["p"], dtype=np.float64)


__all__ = [
    "MEM_ARMS",
    "EWCContinualMLP",
    "LifelongMemoryBank",
    "MemorySlot",
    "build_120_episode_stream",
    "run_fresh_episode",
]
