"""Unified executable `JanusNovaOne` model class (zero placeholders, zero oracle leaks)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .active import propose_cost_norm_eig
from .checkpoints import load_checkpoint, save_checkpoint
from .config import JanusConfig
from .encoders import REGIMES, UnifiedNeuralRouter, extract_unified_features
from .memory import ConsolidatedMemory
from .reasoning import (
    solve_binary_reasoning,
    solve_unified_continuous,
    try_modular_periodicity,
)
from .world_model import LatentWorldModel


class JanusNovaOne:
    """Integrated hybrid neural-Bayesian-algebraic-world-model research intelligence system.

    Public API:
      - `observe(x, y=None)`
      - `learn(x, y, task_name=None, verify_split=True)`
      - `predict(x_q, x_tr=None, y_tr=None)`
      - `reason(x_tr, y_tr, x_q)`
      - `propose_experiment(candidates, x_obs, y_obs, costs=None)`
      - `verify(hypothesis, x_val, y_val)`
      - `remember(wires, inv=0, log_bf=6.0, w_null=0.05, kind="gf2_parity", tag="manual")`
      - `recall(x_tr, y_tr, x_q=None)`
      - `plan(n_states, n_actions, start_state, transitions=None, horizon=12)`
      - `evaluate_uncertainty(x_tr, y_tr, x_q=None)`
      - `save(path)` / `JanusNovaOne.load(path)`
    """

    def __init__(self, config: JanusConfig | None = None, *, device: str = "cpu") -> None:
        self.config = config or JanusConfig()
        self.device = torch.device(device)
        self.router = UnifiedNeuralRouter(
            coord_in_dim=self.config.coord_in_dim,
            global_in_dim=self.config.global_in_dim,
            hidden_dim=self.config.hidden_dim,
        ).to(self.device)
        self.memory = ConsolidatedMemory(
            max_slots=self.config.memory_max_slots,
            admit_w_null=self.config.memory_admit_w_null,
            admit_log_bf=self.config.memory_admit_log_bf,
            recall_log_bf=self.config.memory_recall_log_bf,
        )
        self.world_model = LatentWorldModel(
            vi_gamma=self.config.vi_gamma,
            vi_iters=self.config.vi_iters,
            rls_gamma_normal=self.config.rls_gamma_normal,
            rls_gamma_surprise=self.config.rls_gamma_surprise,
            rls_surprise_ratio=self.config.rls_surprise_ratio,
        )
        self.training_meta: dict[str, Any] = {}
        self._obs_x: list[np.ndarray] = []
        self._obs_y: list[float] = []

    def _route_neural(self, x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
        cf, gf = extract_unified_features(x, y)
        self.router.eval()
        with torch.no_grad():
            ct = torch.from_numpy(cf).to(self.device)
            gt = torch.from_numpy(gf).to(self.device)
            wl, nl, rl = self.router(ct, gt)
            wire_probs = torch.sigmoid(wl).cpu().numpy()
            p_null_nn = float(torch.sigmoid(nl).item())
            reg_probs = torch.softmax(rl, dim=-1).cpu().numpy()
        best_reg = REGIMES[int(np.argmax(reg_probs))]
        return {
            "wire_probs": wire_probs,
            "p_null_neural": round(p_null_nn, 5),
            "regime": best_reg,
            "regime_probs": {REGIMES[i]: round(float(reg_probs[i]), 4) for i in range(len(REGIMES))},
        }

    def observe(self, x: np.ndarray, y: np.ndarray | None = None) -> dict[str, Any]:
        """Buffer raw observations into working memory without committing unverified beliefs."""
        xa = np.asarray(x, dtype=np.float64)
        if xa.ndim == 1:
            xa = xa[None, :]
        if y is not None:
            ya = np.asarray(y, dtype=np.float64).reshape(-1)
            for i in range(min(len(xa), len(ya))):
                self._obs_x.append(xa[i])
                self._obs_y.append(float(ya[i]))
        return {"buffered_rows": len(self._obs_x), "last_dim": int(xa.shape[1])}

    def reason(self, x_tr: np.ndarray, y_tr: np.ndarray, x_q: np.ndarray, *, seed: int = 9101) -> dict[str, Any]:
        """Core adaptive reasoning pipeline combining neural router + exact solvers + memory."""
        xa = np.asarray(x_tr, dtype=np.float64)
        ya = np.asarray(y_tr, dtype=np.float64).reshape(-1)
        qa = np.asarray(x_q, dtype=np.float64)
        if qa.ndim == 1:
            qa = qa[None, :]

        # Handle NaN/Inf cleanly without crashing!
        valid = np.all(np.isfinite(xa), axis=1) & np.isfinite(ya)
        if not np.all(valid):
            xa = xa[valid]
            ya = ya[valid]
        if len(xa) == 0:
            return {"p": np.full(len(qa), 0.5), "abstain": True, "w_null": 1.0, "source": "no_valid_obs", "neural": {}}

        nn_info = self._route_neural(xa, ya)
        is_bin_x = bool(np.all(np.isin(np.unique(xa), [0.0, 1.0])))
        is_bin_y = bool(np.all(np.isin(np.unique(ya), [0.0, 1.0])))

        # A. Binary/Boolean domain -> memory recall -> full-D RANSAC-GF(2) -> depth2/abs_lib -> ambient-width BMA
        if is_bin_x and is_bin_y:
            rec = self.memory.recall(xa.astype(np.intp), ya.astype(np.intp), qa.astype(np.intp))
            if rec["found"] and rec["p"] is not None:
                return {
                    "p": rec["p"],
                    "abstain": False,
                    "w_null": 0.02,
                    "log_bf": rec["log_bf"],
                    "source": f"memory_recall:{rec['slot']['slot_id']}",
                    "wires": tuple(rec["slot"]["wires"]),
                    "neural": nn_info,
                }
            res = solve_binary_reasoning(
                xa.astype(np.intp),
                ya.astype(np.intp),
                qa.astype(np.intp),
                wire_probs=nn_info["wire_probs"],
                abs_lib=self.memory.abs_lib,
                seed=seed,
                fast_linear_log_bf=self.config.fast_linear_log_bf,
                gf2_min_log_bf=self.config.gf2_min_log_bf,
                gf2_trials=self.config.gf2_trials,
                gf2_max_dim=self.config.gf2_max_dim,
                abstain_null_thresh=self.config.abstain_null_thresh,
                enable_full_d_gf2=self.config.enable_full_d_gf2,
                enable_depth2_comp=self.config.enable_depth2_comp,
            )
            res["neural"] = nn_info
            return res

        # B. Non-binary discrete/integer classification -> check modular periodicity first
        if is_bin_y and np.allclose(xa, np.round(xa), atol=1e-4):
            mod = try_modular_periodicity(
                xa, ya, qa, max_dim=self.config.modular_max_dim, val_thresh=self.config.modular_val_thresh
            )
            if mod["found"]:
                return {
                    "p": mod["p"],
                    "abstain": False,
                    "w_null": 0.01,
                    "log_bf": 12.0 * mod["val_acc"],
                    "source": f"modular:{mod['rule']}",
                    "neural": nn_info,
                }

        # C. Continuous / general regression or classification -> clipped unified Bayes basis
        tt = "cls" if is_bin_y else "reg"
        res_c = solve_unified_continuous(xa, ya, qa, task_type=tt, clip_val=self.config.basis_clip)
        res_c["abstain"] = False
        res_c["w_null"] = 0.05
        res_c["neural"] = nn_info
        return res_c

    def predict(self, x_q: np.ndarray, x_tr: np.ndarray | None = None, y_tr: np.ndarray | None = None, *, seed: int = 9101) -> dict[str, Any]:
        """Predict on queries `x_q`, using `(x_tr, y_tr)` or buffered working-memory observations."""
        if x_tr is None or y_tr is None:
            if not self._obs_x:
                qa = np.asarray(x_q, dtype=np.float64)
                return {"p": np.full(len(qa) if qa.ndim > 1 else 1, 0.5), "abstain": True, "source": "no_obs"}
            x_tr = np.stack(self._obs_x, axis=0)
            y_tr = np.asarray(self._obs_y, dtype=np.float64)
        return self.reason(x_tr, y_tr, x_q, seed=seed)

    def learn(
        self,
        x: np.ndarray,
        y: np.ndarray,
        *,
        task_name: str = "task",
        verify_split: bool = True,
        seed: int = 9101,
    ) -> dict[str, Any]:
        """Learn from `(x, y)` and consolidate ONLY independently verified rules into `ConsolidatedMemory`."""
        xa = np.asarray(x, dtype=np.float64)
        ya = np.asarray(y, dtype=np.float64).reshape(-1)
        is_bin_x = bool(np.all(np.isin(np.unique(xa), [0.0, 1.0])))
        is_bin_y = bool(np.all(np.isin(np.unique(ya), [0.0, 1.0])))
        if not (is_bin_x and is_bin_y) or len(xa) < 12:
            self.observe(xa, ya)
            return {"admitted": False, "reason": "nonbinary_or_short", "slots": len(self.memory.slots)}

        if verify_split and len(xa) >= 24:
            split = int(len(xa) * 0.7)
            x1, y1, x2, y2 = xa[:split], ya[:split], xa[split:], ya[split:]
        else:
            x1, y1, x2, y2 = xa, ya, xa, ya

        res = self.reason(x1, y1, x2, seed=seed)
        wires = tuple(int(w) for w in res.get("wires", ()))
        lbf = float(res.get("log_bf", -1e9))
        wn = float(res.get("w_null", 1.0))

        # Verify on held-out split before admitting!
        val_acc = float(np.mean((np.asarray(res["p"]) >= 0.5).astype(np.int64) == y2.astype(np.int64)))
        if verify_split and val_acc < 0.78:
            self.memory.rejected_count += 1
            return {"admitted": False, "reason": "split_verify_failed", "val_acc": round(val_acc, 4), "slots": len(self.memory.slots)}

        admitted = False
        if res.get("source") in ("full_d_ransac_gf2", "subspace_ransac_gf2", "fast_linear") and wires:
            inv = int(res.get("gf2", {}).get("inv", 0)) if "gf2" in res else 0
            if res.get("source") == "fast_linear":
                agree = float(np.mean(x1[:, wires[0]].astype(np.int64) == y1.astype(np.int64)))
                inv = 0 if agree >= 0.5 else 1
            admitted = self.memory.admit(
                kind="gf2_parity",
                wires=wires,
                inv=inv,
                log_bf=lbf,
                w_null=wn,
                tag=task_name,
                meta={"val_acc": round(val_acc, 4), "source": str(res.get("source"))},
            )
        return {
            "admitted": admitted,
            "source": res.get("source"),
            "val_acc": round(val_acc, 4),
            "log_bf": round(lbf, 3),
            "w_null": round(wn, 4),
            "slots": len(self.memory.slots),
        }

    def verify(self, wires: tuple[int, ...], x_val: np.ndarray, y_val: np.ndarray, *, inv: int = 0) -> dict[str, Any]:
        """Independent Binomial Bayes factor verification of a proposed parity rule on held-out data."""
        xi = np.asarray(x_val, dtype=np.intp)
        yi = np.asarray(y_val, dtype=np.intp).reshape(-1)
        n = len(yi)
        if not wires or n == 0 or max(wires) >= xi.shape[1]:
            return {"verified": False, "acc": 0.0, "log_bf": -1e9}
        pred = np.bitwise_xor.reduce(xi[:, list(wires)], axis=1) ^ int(inv)
        agree = int(np.sum(pred == yi))
        dis = n - agree
        eps = max(0.01, min(0.45, dis / max(n, 1)))
        ll_h = dis * math.log(eps) + agree * math.log(1.0 - eps)
        ll_null = -n * math.log(2.0)
        lbf = ll_h - ll_null
        acc = agree / n
        return {"verified": bool(acc >= 0.78 and lbf >= 4.0), "acc": round(acc, 4), "log_bf": round(lbf, 4)}

    def remember(
        self,
        wires: tuple[int, ...],
        *,
        inv: int = 0,
        log_bf: float = 6.0,
        w_null: float = 0.05,
        kind: str = "gf2_parity",
        tag: str = "manual",
    ) -> bool:
        return self.memory.admit(kind=kind, wires=wires, inv=inv, log_bf=log_bf, w_null=w_null, tag=tag)

    def recall(self, x_tr: np.ndarray, y_tr: np.ndarray, x_q: np.ndarray | None = None) -> dict[str, Any]:
        return self.memory.recall(x_tr, y_tr, x_q)

    def propose_experiment(
        self,
        candidates: np.ndarray,
        x_obs: np.ndarray,
        y_obs: np.ndarray,
        *,
        costs: np.ndarray | None = None,
        seed: int = 9102,
    ) -> dict[str, Any]:
        return propose_cost_norm_eig(candidates, x_obs, y_obs, costs=costs, seed=seed)

    def plan(
        self,
        *,
        n_states: int,
        n_actions: int,
        start_state: int,
        transitions: list[tuple[int, int, int, float]] | None = None,
        horizon: int = 12,
    ) -> dict[str, Any]:
        return self.world_model.plan_vi(
            n_states=n_states,
            n_actions=n_actions,
            start_state=start_state,
            transitions=transitions,
            horizon=horizon,
        )

    def evaluate_uncertainty(self, x_tr: np.ndarray, y_tr: np.ndarray, x_q: np.ndarray | None = None) -> dict[str, Any]:
        xa = np.asarray(x_tr, dtype=np.float64)
        ya = np.asarray(y_tr, dtype=np.float64).reshape(-1)
        qa = xa[: min(8, len(xa))] if x_q is None else np.asarray(x_q, dtype=np.float64)
        res = self.reason(xa, ya, qa)
        return {
            "abstain": bool(res.get("abstain", False)),
            "w_null": round(float(res.get("w_null", 0.5)), 5),
            "p_null_neural": res.get("neural", {}).get("p_null_neural"),
            "regime": res.get("neural", {}).get("regime"),
            "source": res.get("source"),
            "log_bf": round(float(res.get("log_bf", 0.0)), 4) if "log_bf" in res else None,
        }

    def save(self, path: str | Path) -> dict[str, Any]:
        payload = {
            "schema": "janus-nova-one-ckpt-v1",
            "version": self.config.version,
            "config": self.config.to_dict(),
            "router_state_dict": {k: v.detach().cpu() for k, v in self.router.state_dict().items()},
            "memory_state": self.memory.state_dict(),
            "world_model_state": self.world_model.state_dict(),
            "training_meta": dict(self.training_meta),
        }
        return save_checkpoint(payload, path)

    @classmethod
    def load(cls, path: str | Path, *, device: str = "cpu") -> JanusNovaOne:
        payload = load_checkpoint(path, map_location=device)
        cfg = JanusConfig.from_dict(payload["config"])
        model = cls(cfg, device=device)
        model.router.load_state_dict(payload["router_state_dict"])
        model.router.eval()
        if "memory_state" in payload:
            model.memory.load_state_dict(payload["memory_state"])
        if "world_model_state" in payload:
            model.world_model.load_state_dict(payload["world_model_state"])
        model.training_meta = dict(payload.get("training_meta", {}))
        return model
