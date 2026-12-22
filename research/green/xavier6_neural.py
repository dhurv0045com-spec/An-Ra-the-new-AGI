"""Xavier 6 unified single-backbone subspace-protected neural core & general dynamics."""

from contextlib import contextmanager
from copy import deepcopy
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _digit_bits(targets):
    shifts = torch.tensor([6, 4, 2, 0], device=targets.device)
    return (targets[:, None] >> shifts) & 3


class SubspaceLinearAdapter(nn.Module):
    """Two-timescale low-rank residual adapter projected orthogonal to protected subspace Q1.

    For any input h in span(Q1), (h - h @ Q1 @ Q1.T) == 0, so the residual delta is
    identically zero on established representations while leaving ker(Q1.T) fully plastic.
    """

    def __init__(self, in_features, out_features, rank=32, max_prot_rank=64):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(min(rank, max(1, min(in_features, out_features))))
        self.max_prot_rank = int(min(max_prot_rank, max(1, in_features // 2)))

        # Fast online adaptation weights (tiny nonzero b_fast so A02 step-0 grad flows to a_fast)
        self.a_fast = nn.Parameter(
            torch.randn(self.rank, self.in_features) / math.sqrt(self.in_features)
        )
        self.b_fast = nn.Parameter(torch.randn(self.out_features, self.rank) * 1e-4)
        # Slow consolidated weights (updated only after zero-regression anchor gate)
        self.register_buffer("a_slow", self.a_fast.detach().clone())
        self.register_buffer("b_slow", self.b_fast.detach().clone())
        # Protected orthonormal basis Q1 [in_features, r_prot]
        self.register_buffer("q1", torch.zeros(self.in_features, 0))
        self.register_buffer("prot_rank", torch.tensor(0, dtype=torch.long))
        # Optional blend factor (used by calibration / consolidation)
        self.scale = 1.0

    def project_input(self, x):
        if self.q1.shape[1] == 0:
            return x
        q = self.q1.to(dtype=x.dtype, device=x.device)
        return x - (x @ q) @ q.T

    def delta(self, x):
        xp = self.project_input(x)
        h = F.linear(xp, self.a_fast)
        return self.scale * F.linear(h, self.b_fast)

    @torch.no_grad()
    def set_subspace(self, activations, energy_threshold=0.85, max_rank=None):
        """Extract protected orthonormal basis Q1 via FP32 SVD of established activations."""
        cap = self.max_prot_rank if max_rank is None else min(int(max_rank), self.max_prot_rank)
        flat = activations.detach().float().reshape(-1, self.in_features)
        if flat.shape[0] == 0 or cap <= 0:
            self.q1 = torch.zeros(self.in_features, 0, device=self.a_fast.device)
            self.prot_rank.zero_()
            return 0
        # Work on CPU if very large or use GPU SVD for speed
        _, s, vh = torch.linalg.svd(flat, full_matrices=False)
        energy = s.square()
        total = float(energy.sum().item())
        if total <= 1e-12:
            self.q1 = torch.zeros(self.in_features, 0, device=self.a_fast.device)
            self.prot_rank.zero_()
            return 0
        cum = torch.cumsum(energy, dim=0) / total
        k = int((cum < energy_threshold).sum().item()) + 1
        k = max(1, min(k, cap, vh.shape[0]))
        q = vh[:k].T.contiguous().to(device=self.a_fast.device, dtype=torch.float32)
        self.q1 = q
        self.prot_rank.fill_(k)
        # Keep fast & slow orthogonal to Q1 so weights also carry zero Q1 component
        self.project_fast_weights_()
        self.a_slow.copy_(self.a_fast.detach())
        return k

    @torch.no_grad()
    def project_fast_weights_(self):
        if self.q1.shape[1] == 0:
            return
        q = self.q1.to(dtype=self.a_fast.dtype, device=self.a_fast.device)
        self.a_fast.sub_((self.a_fast @ q) @ q.T)

    @torch.no_grad()
    def project_fast_grads_(self):
        if self.q1.shape[1] == 0 or self.a_fast.grad is None:
            return
        q = self.q1.to(dtype=self.a_fast.grad.dtype, device=self.a_fast.grad.device)
        self.a_fast.grad.sub_((self.a_fast.grad @ q) @ q.T)

    @torch.no_grad()
    def consolidate_fast_to_slow_(self, eta=0.5):
        self.a_slow.lerp_(self.a_fast.detach(), eta)
        self.b_slow.lerp_(self.b_fast.detach(), eta)

    @torch.no_grad()
    def snapshot_fast_to_slow_(self):
        self.a_slow.copy_(self.a_fast.detach())
        self.b_slow.copy_(self.b_fast.detach())

    @torch.no_grad()
    def rollback_fast_to_slow_(self):
        self.a_fast.copy_(self.a_slow)
        self.b_fast.copy_(self.b_slow)


class UnifiedStreamBackbone(nn.Module):
    """Single 22M backbone shared with Xavier 4 + compact Q1-orthogonal subspace adapters.

    No second copy of the 22M Transformer is allocated or saved. Forward hooks add
    adapter deltas only while `use_adapters` is enabled, keeping `learner.core`
    state_dict keys 100% compatible with Xavier 4/5.
    """

    HOOK_TARGETS = (
        ("in_proj", lambda c: c[0], 16, 12),
        ("l5_fc1", lambda c: c[5].linear1, 32, 64),
        ("l5_fc2", lambda c: c[5].linear2, 32, 64),
        ("l6_fc1", lambda c: c[6].linear1, 32, 64),
        ("l6_fc2", lambda c: c[6].linear2, 32, 64),
        ("l7_fc1", lambda c: c[7].linear1, 32, 64),
        ("l7_fc2", lambda c: c[7].linear2, 32, 64),
        ("head", lambda c: c[9], 5, 64),
    )

    def __init__(self, learner, use_hooks=True):
        super().__init__()
        self.core = learner.core  # SHARED reference — never deepcopy!
        self.context = deepcopy(learner.memory.bank.net).requires_grad_(False)
        self.register_buffer("place", torch.eye(4))
        self.register_buffer("digits", torch.tensor([64, 16, 4, 1]))

        self.adapters = nn.ModuleDict()
        self._targets = {}
        self._handles = []
        self._active = False
        self._capture = None

        for key, getter, rank, max_prot in self.HOOK_TARGETS:
            mod = getter(self.core)
            self.adapters[key] = SubspaceLinearAdapter(
                mod.in_features, mod.out_features, rank=rank, max_prot_rank=max_prot
            )
            self._targets[key] = mod
            if use_hooks:
                self._handles.append(mod.register_forward_hook(self._make_hook(key)))

        self._fast_opt = None
        self._fast_lr = None
        self._naive_opt = None
        self._naive_lr = None
        self.online_stats = {
            "updates": 0,
            "consolidations": 0,
            "rollbacks": 0,
            "naive_steps": 0,
        }

    def _make_hook(self, key):
        def _hook(_mod, inputs, output):
            if self._capture is not None:
                self._capture.setdefault(key, []).append(inputs[0].detach().cpu())
            if not self._active:
                return output
            return output + self.adapters[key].delta(inputs[0])

        return _hook

    @contextmanager
    def _adapters_enabled(self, flag=True):
        prev = self._active
        self._active = flag
        try:
            yield
        finally:
            self._active = prev

    def _encode_tokens(self, x):
        if not x.is_floating_point():
            x = F.pad(x[:, :16].float() / 128 - 0.5, (0, max(0, 16 - x.shape[1])))
        z = F.normalize(self.context(x), dim=1)
        missing = F.one_hot(
            torch.zeros(len(x), 4, dtype=torch.long, device=x.device), 5
        )
        return torch.cat(
            (
                x.reshape(-1, 4, 4),
                self.place.expand(len(x), -1, -1),
                z[:, None].expand(-1, 4, -1),
                missing,
                missing,
            ),
            -1,
        )

    def forward(self, x):
        tokens = self._encode_tokens(x)
        with self._adapters_enabled(True):
            return self.core(tokens).flatten(1)

    def forward_base(self, x):
        tokens = self._encode_tokens(x)
        with self._adapters_enabled(False):
            return self.core(tokens).flatten(1)

    def decode(self, x):
        out = self(x).reshape(-1, 4, 5)
        logits = out[:, :, :4]
        probs = logits.softmax(-1)
        labels = logits.argmax(2)
        states = (labels * self.digits).sum(1)
        err_prob = out[:, :, 4].sigmoid().amax(1)
        conf = probs.amax(-1).amin(-1)
        return states, err_prob, conf, logits

    def adapter_parameters(self):
        return list(self.adapters.parameters())

    def param_summary(self):
        core_p = sum(p.numel() for p in self.core.parameters())
        ad_p = sum(p.numel() for p in self.adapters.parameters())
        ctx_p = sum(p.numel() for p in self.context.parameters())
        prot_ranks = {k: int(v.prot_rank.item()) for k, v in self.adapters.items()}
        return {
            "core_params_shared": core_p,
            "adapter_params_trainable": ad_p,
            "context_params_frozen": ctx_p,
            "total_params": core_p + ad_p + ctx_p,
            "protected_ranks": prot_ranks,
        }

    @torch.no_grad()
    def calibrate_subspace(self, anchor_views, energy_threshold=0.85, batch_size=128):
        """Compute protected orthonormal basis Q1 on established archive + pilot activations."""
        device = self.place.device
        was_training = self.training
        self.eval()
        self._capture = {}
        try:
            with self._adapters_enabled(False):
                for batch in anchor_views.split(batch_size):
                    self.core(self._encode_tokens(batch.to(device)))
            captured = self._capture
        finally:
            self._capture = None

        ranks = {}
        for key, mod in self.adapters.items():
            acts = torch.cat(captured[key], dim=0)
            ranks[key] = mod.set_subspace(acts, energy_threshold=energy_threshold)
        self.train(was_training)
        return ranks

    @torch.no_grad()
    def _exact_acc(self, views, targets, batch_size=128):
        device = self.place.device
        was_training = self.training
        self.eval()
        hits = 0
        for xv, yv in zip(views.split(batch_size), targets.split(batch_size), strict=True):
            preds = self.decode(xv.to(device))[0].cpu()
            hits += int((preds == yv.cpu()).sum().item())
        self.train(was_training)
        return hits

    @torch.no_grad()
    def snapshot_adapters(self):
        for ad in self.adapters.values():
            ad.snapshot_fast_to_slow_()

    @torch.no_grad()
    def rollback_adapters(self):
        for ad in self.adapters.values():
            ad.rollback_fast_to_slow_()

    def _compute_loss(self, views, targets):
        device = self.place.device
        out = self(views.to(device)).reshape(-1, 4, 5)
        logits = out[:, :, :4]
        digits = _digit_bits(targets.to(device))
        errors = (logits.argmax(-1) != digits).float()
        return F.cross_entropy(
            logits.flatten(0, 1), digits.flatten()
        ) + 0.2 * F.binary_cross_entropy_with_logits(out[:, :, 4], errors)

    def online_adapt_step(
        self,
        views,
        targets,
        anchor_views=None,
        anchor_targets=None,
        *,
        mode="xavier6_consolidated",
        lr=3e-4,
        anchor_weight=0.5,
        anchor_drop_tol=0.0,
        consolidate_every=4,
    ):
        """One online adaptation step supporting controlled forgetting/protection ablations."""
        if mode == "frozen":
            return "frozen"
        device = self.place.device
        was_training = self.training

        if mode == "naive_online":
            self.train()
            all_params = list(self.core.parameters()) + self.adapter_parameters()
            n_lr = lr * 0.15
            if self._naive_opt is None or self._naive_lr != n_lr:
                self._naive_opt = torch.optim.AdamW(all_params, lr=n_lr, foreach=False)
                self._naive_lr = n_lr
            loss = self._compute_loss(views, targets)
            self._naive_opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            self._naive_opt.step()
            self.online_stats["naive_steps"] += 1
            self.online_stats["updates"] += 1
            self.train(was_training)
            return "naive_update"

        if mode == "replay_only":
            self.train()
            all_params = list(self.core.parameters()) + self.adapter_parameters()
            n_lr = lr * 0.15
            if self._naive_opt is None or self._naive_lr != n_lr:
                self._naive_opt = torch.optim.AdamW(all_params, lr=n_lr, foreach=False)
                self._naive_lr = n_lr
            if anchor_views is not None and len(anchor_views) > 0:
                idx = torch.randint(len(anchor_views), (min(16, len(anchor_views)),))
                xb = torch.cat([views.cpu(), anchor_views[idx].cpu()])
                yb = torch.cat([targets.cpu(), anchor_targets[idx].cpu()])
            else:
                xb, yb = views.cpu(), targets.cpu()
            loss = self._compute_loss(xb, yb)
            self._naive_opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            self._naive_opt.step()
            self.online_stats["updates"] += 1
            self.train(was_training)
            return "replay_update"

        if mode != "xavier6_consolidated":
            raise ValueError(f"unknown online_adapt mode: {mode}")

        # Xavier 6: Q1-orthogonal fast adapter update + optional anchor consistency + rollback gate
        self.train()
        if self._fast_opt is None or self._fast_lr != lr:
            self._fast_opt = torch.optim.AdamW(
                self.adapter_parameters(), lr=lr, weight_decay=0.0, foreach=False
            )
            self._fast_lr = lr

        if anchor_views is not None and len(anchor_views) > 0:
            # Measure anchor baseline accuracy before a consolidation window
            pre_step = self.online_stats["updates"]
            if pre_step % consolidate_every == 0:
                self._window_anchor_hits = self._exact_acc(anchor_views, anchor_targets)
                self._window_stream_loss_before = float(
                    self._compute_loss(views, targets).detach().item()
                )

        loss = self._compute_loss(views, targets)
        if anchor_views is not None and len(anchor_views) > 0 and anchor_weight > 0:
            idx = torch.randint(len(anchor_views), (min(16, len(anchor_views)),))
            loss = loss + anchor_weight * self._compute_loss(
                anchor_views[idx], anchor_targets[idx]
            )

        self._fast_opt.zero_grad(set_to_none=True)
        loss.backward()
        for ad in self.adapters.values():
            ad.project_fast_grads_()
        torch.nn.utils.clip_grad_norm_(self.adapter_parameters(), 1.0)
        self._fast_opt.step()
        for ad in self.adapters.values():
            ad.project_fast_weights_()
        self.online_stats["updates"] += 1

        event = "adapted"
        if (
            anchor_views is not None
            and len(anchor_views) > 0
            and self.online_stats["updates"] % consolidate_every == 0
        ):
            post_hits = self._exact_acc(anchor_views, anchor_targets)
            min_ok = int(getattr(self, "_window_anchor_hits", post_hits) - anchor_drop_tol)
            if post_hits >= min_ok:
                for ad in self.adapters.values():
                    ad.consolidate_fast_to_slow_(eta=0.5)
                self.online_stats["consolidations"] += 1
                event = "consolidated"
            else:
                self.rollback_adapters()
                self._fast_opt = None
                self.online_stats["rollbacks"] += 1
                event = "rolled_back"
        self.train(was_training)
        return event

    def adapter_state_dict(self):
        return {
            "adapters": {k: v.state_dict() for k, v in self.adapters.items()},
            "context": self.context.state_dict(),
            "online_stats": dict(self.online_stats),
        }

    def load_adapter_state_dict(self, state):
        for k, sd in state["adapters"].items():
            # q1 can have dynamic column count (r_prot) -> resize buffer before load
            q_shape = sd["q1"].shape
            self.adapters[k].q1 = torch.zeros(
                q_shape, dtype=sd["q1"].dtype, device=self.place.device
            )
            self.adapters[k].load_state_dict(sd)
        if "context" in state:
            self.context.load_state_dict(state["context"])
        if "online_stats" in state:
            self.online_stats = dict(state["online_stats"])

    def close(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()


# Precompute universal orthonormal Walsh-Hadamard Fourier basis on {-1,+1}^8 up to degree 3
# (1 + 8 + 28 + 56 = 93 generic monomials — ZERO rule-specific templates!)
from itertools import combinations as _combinations

_FOURIER_INDICES = [list(c) for _deg in range(1, 4) for c in _combinations(range(8), _deg)]
_FOURIER_DEGS = [0.0] + [float(len(c)) for c in _FOURIER_INDICES]


class GeneralNeuralDynamics(nn.Module):
    """Domain-agnostic sparse Walsh-Fourier + neural residual 8-bit dynamics learner.

    Stage 1: Exact GPU proximal gradient (FISTA) over the canonical degree-<=3 orthonormal
             Walsh-Hadamard basis on {-1,+1}^8 (93 universal monomials, zero rule templates)
             with mild Occam degree-weighted L1 sparsity and noise-robust logistic loss.
    Stage 2: Optional compact residual GELU MLP fit on remaining disagreements if Stage 1
             still leaves substantial unexplained error (degree-4+ / global nonlinearities).
    """

    def __init__(self, hidden=64):
        super().__init__()
        self.register_buffer("bits", 1 << torch.arange(8))
        self.register_buffer("degs", torch.tensor(_FOURIER_DEGS, dtype=torch.float32))
        self.w_fourier = nn.Parameter(torch.zeros(8, len(_FOURIER_DEGS), 8))
        self.mlp = nn.Sequential(
            nn.Linear(8 + 8, hidden),
            nn.GELU(),
            nn.Linear(hidden, 8),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.use_residual_mlp = False

    def _fourier_features(self, states):
        x = ((states[:, None] & self.bits) != 0).float() * 2.0 - 1.0  # [N, 8]
        cols = [torch.ones(len(states), 1, device=states.device, dtype=torch.float32)]
        for idxs in _FOURIER_INDICES:
            v = x[:, idxs[0]]
            for k in idxs[1:]:
                v = v * x[:, k]
            cols.append(v[:, None])
        return torch.cat(cols, dim=1)  # [N, 93]

    def forward(self, states, actions):
        f = self._fourier_features(states)
        logits = (f[:, :, None] * self.w_fourier[actions]).sum(1)
        if self.use_residual_mlp:
            x = ((states[:, None] & self.bits) != 0).float() * 2.0 - 1.0
            a_oh = F.one_hot(actions, 8).float()
            logits = logits + self.mlp(torch.cat((x, a_oh), dim=1))
        return logits

    @torch.no_grad()
    def _fit_fista_stage(self, s, a, t, steps=220, l1=0.055, deg_weight=0.15, step_lr=0.25):
        y_pm = (((s ^ t)[:, None] & self.bits) != 0).float() * 2.0 - 1.0  # {-1, +1}
        f = self._fourier_features(s)
        # Mild Occam prior: zero penalty on constant bias, gentle growth with degree
        pen = l1 * (1.0 + deg_weight * self.degs)[:, None]
        pen[0] = 0.0
        w_out = torch.zeros_like(self.w_fourier)
        for act in range(8):
            m = a == act
            na = int(m.sum().item())
            if na < 3:
                return False
            fa_m = f[m]
            ya_m = y_pm[m]
            wa = torch.zeros(f.shape[1], 8, device=f.device, dtype=torch.float32)
            z = wa.clone()
            tf = 1.0
            for _ in range(steps):
                logits = fa_m @ z
                grad = (fa_m.T @ (-ya_m * torch.sigmoid(-ya_m * logits))) / na
                nxt = z - step_lr * grad
                thresh = step_lr * pen
                nxt = torch.sign(nxt) * torch.clamp(nxt.abs() - thresh, min=0.0)
                t_new = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * tf * tf))
                z = nxt + ((tf - 1.0) / t_new) * (nxt - wa)
                wa = nxt
                tf = t_new
            w_out[act] = wa
        self.w_fourier.copy_(w_out)
        return True

    def fit_transitions(self, rows, device="cuda", steps=220, l1=0.055, deg_weight=0.15):
        """Fit (state, action, next_state) triples using universal sparse Walsh-Fourier FISTA."""
        arr = np.asarray(rows, dtype=np.int64)
        if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) < 24:
            return False
        self.to(device)
        self.use_residual_mlp = False
        s = torch.from_numpy(arr[:, 0]).to(device)
        a = torch.from_numpy(arr[:, 1]).to(device)
        t = torch.from_numpy(arr[:, 2]).to(device)
        if int(torch.bincount(a, minlength=8).min().item()) < 3:
            return False

        ok = self._fit_fista_stage(s, a, t, steps=steps, l1=l1, deg_weight=deg_weight)
        if not ok:
            return False

        # Stage 2: residual neural MLP only if Stage 1 leaves high unexplained transition error
        with torch.no_grad():
            flips_true = (((s ^ t)[:, None] & self.bits) != 0).long()
            flips_pred = (self(s, a) > 0).long()
            err_rate = float((flips_pred != flips_true).any(dim=1).float().mean().item())
        if err_rate > 0.12:
            self.use_residual_mlp = True
            with torch.no_grad():
                base_logits = self._fourier_features(s)
                base_logits = (base_logits[:, :, None] * self.w_fourier[a]).sum(1).detach()
            x = ((s[:, None] & self.bits) != 0).float() * 2.0 - 1.0
            a_oh = F.one_hot(a, 8).float()
            mlp_in = torch.cat((x, a_oh), dim=1)
            y = flips_true.float() * 0.96 + 0.02
            opt = torch.optim.AdamW(self.mlp.parameters(), lr=0.02, weight_decay=2e-2, foreach=False)
            self.train()
            for _ in range(120):
                loss = F.binary_cross_entropy_with_logits(base_logits + self.mlp(mlp_in), y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            with torch.no_grad():
                new_pred = (base_logits + self.mlp(mlp_in) > 0).long()
                new_err = float((new_pred != flips_true).any(dim=1).float().mean().item())
            if new_err >= err_rate - 0.02:
                self.use_residual_mlp = False
        self.eval()
        return True

    @torch.no_grad()
    def render_table(self):
        dev = self.bits.device
        idx = torch.arange(2048, device=dev)
        s = idx // 8
        a = idx % 8
        logits = self(s, a)
        flips = ((logits > 0).long() * self.bits).sum(1)
        return (s ^ flips).reshape(256, 8).cpu().numpy().astype(np.uint8)


# ---- Unseen Sensor Drift Regimes (NEVER seen during offline Xavier 5 training) ----

_BASE_PATTERN = torch.tensor(
    [
        [0.0, 1.0, -0.5, 0.2],
        [0.1, -0.2, 1.0, 0.3],
        [-0.5, 0.3, 0.1, 1.0],
        [1.0, 0.1, 0.3, -0.4],
    ]
)

_CROSSTALK_MAT = torch.tensor(
    [
        [1.00, 0.28, -0.10, 0.05],
        [-0.22, 1.00, 0.25, -0.08],
        [0.08, -0.20, 1.00, 0.26],
        [0.24, 0.06, -0.18, 1.00],
    ]
)

_GAIN_SKEW = torch.tensor([1.35, 0.72, 1.25, 0.78])
_BIAS_DRIFT = torch.tensor([0.55, -0.45, 0.35, -0.50])


def sensor_drifted(states, g, regime="moderate"):
    """Generate 16-channel observations under familiar or genuinely unseen sensor drift."""
    digits = (states[:, None] >> torch.tensor([6, 4, 2, 0])) & 3
    clean = _BASE_PATTERN[digits]  # [N, 4, 4]
    if regime == "pilot":
        return clean.flatten(1) + 0.30 * torch.randn(len(states), 16, generator=g)
    if regime == "moderate":
        x = clean + 0.22 * torch.randn(len(states), 4, 4, generator=g)
        x += 0.55 * torch.randn(len(states), 4, 1, generator=g)
        return x.flatten(1)
    if regime == "stress":
        x = clean + 0.30 * torch.randn(len(states), 4, 4, generator=g)
        x += 0.80 * torch.randn(len(states), 4, 1, generator=g)
        return x.flatten(1)
    if regime == "gain_crosstalk":
        # Unseen multiplicative gain skew + inter-channel cross-talk + asymmetric bias drift
        x = torch.einsum("ndc,ck->ndk", clean, _CROSSTALK_MAT)
        x = x * _GAIN_SKEW[None, None, :] + _BIAS_DRIFT[None, None, :]
        x += 0.20 * torch.randn(len(states), 4, 4, generator=g)
        return x.flatten(1)
    if regime == "sign_shear":
        # Unseen stronger channel shear + DC drift + correlated fault noise
        shear = torch.tensor(
            [
                [0.95, 0.42, -0.15, 0.10],
                [-0.35, 1.05, 0.35, -0.12],
                [0.12, -0.32, 0.90, 0.40],
                [0.36, 0.14, -0.30, 1.08],
            ]
        )
        x = torch.einsum("ndc,ck->ndk", clean, shear)
        x += 0.95 * torch.randn(len(states), 4, 1, generator=g)
        x += 0.25 * torch.randn(len(states), 4, 4, generator=g)
        return x.flatten(1)
    raise ValueError(f"unknown sensor regime: {regime}")


def load_unified_stream(checkpoint_path, device, io_contract):
    """GAUNTLET v4 loader entrypoint for Xavier 6 unified single-backbone adapter bundle."""
    from research.green.xavier2 import Xavier2

    payload = torch.load(checkpoint_path, weights_only=True, map_location="cpu")
    learner = Xavier2()
    learner.core.load_state_dict(payload["core"])
    learner.core.to(device)
    backbone = UnifiedStreamBackbone(learner).to(device)
    backbone.load_adapter_state_dict(payload["unified"])
    return backbone.eval()
