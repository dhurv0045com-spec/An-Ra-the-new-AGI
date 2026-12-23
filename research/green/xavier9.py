"""Xavier 9. Separate observation updates from pure, batch-independent inference."""

from itertools import product

import torch

from .xavier7_core import OnlineSensorCalibrator, Xavier7Config, Xavier7Core


class SignedCalibration(OnlineSensorCalibrator):
    """Learn signed channel alignment from prior frames and clean digit prototypes."""

    def __init__(self):
        super().__init__()
        self.register_buffer(
            "templates",
            torch.tensor(
                [
                    [0.0, 1.0, -0.5, 0.2],
                    [0.1, -0.2, 1.0, 0.3],
                    [-0.5, 0.3, 0.1, 1.0],
                    [1.0, 0.1, 0.3, -0.4],
                ]
            ),
        )
        self.register_buffer(
            "signs", torch.tensor(list(product([1.0, -1.0], repeat=4)))
        )
        self.register_buffer("gain", torch.ones(4))
        self.register_buffer("bias", torch.zeros(4))
        self.register_buffer("pending", torch.zeros(64, 16))
        self.register_buffer("used", torch.zeros((), dtype=torch.long))

    def set_window(self, frames):
        """Select a calibration interval before beginning a new stream."""
        if frames not in (16, 32, 64) or int(self.seen_count):
            raise ValueError("use 16, 32 or 64 frames on a fresh stream")
        self.pending = self.pending.new_zeros((frames, 16))

    @torch.no_grad()
    def reset_online(self):
        super().reset_online()
        self.gain.fill_(1)
        self.bias.zero_()
        self.used.zero_()
        self.pending.zero_()

    def apply(self, x):
        if not self.enabled:
            return x
        return (x.reshape(-1, 4) * self.gain + self.bias).reshape_as(x)

    @torch.no_grad()
    def _fit(self):
        x = self.pending.reshape(-1, 4)
        p = self.templates
        centered = x - x.mean(0)
        self.gain.fill_(1)
        self.bias.zero_()
        self.align_active.fill_(False)
        # Shared additive noise is handled by the backbone. Do not rescale it.
        if centered.mean(1).std() > 0.4 or x.std(0).min() < 0.16:
            return
        scale = p.std(0, unbiased=False) / x.std(0).clamp_min(0.18)
        aligned = centered[None] * scale * self.signs[:, None] + p.mean(0)
        errors = (aligned[:, :, None] - p).square().sum(-1).min(-1)
        loss = errors.values.clamp_max(1.0).mean(1)
        scores, idx = loss.topk(2, largest=False)
        if scores[1] - scores[0] < 0.025 or scores[0] > 0.31:
            return
        labels = errors.indices[idx[0]]
        groups = torch.nn.functional.one_hot(labels, 4).float()
        counts = groups.sum(0)
        if counts.min() < len(self.pending) * 3 / 16:
            return
        # Regress prototype means on observed clusters, avoiding noise attenuation.
        means = groups.T @ x / counts[:, None]
        u = means - means.mean(0)
        gain = (u * (p - p.mean(0))).sum(0) / u.square().sum(0).clamp_min(1e-6)
        if gain.abs().min() < 0.4 or gain.abs().max() > 2.3:
            return
        bias = p.mean(0) - means.mean(0) * gain
        if (means * gain + bias - p).square().mean() > 0.04:
            return
        self.gain.copy_(gain)
        self.bias.copy_(bias)
        self.align_active.fill_(True)

    @torch.no_grad()
    def observe_batch(self, x):
        if x.ndim != 2 or x.shape[1] != 16 or not torch.isfinite(x).all():
            raise ValueError("expected finite frames of width 16")
        while len(x):
            n = int(self.used)
            k = min(len(self.pending) - n, len(x))
            self.pending[n : n + k].copy_(x[:k])
            self.used.add_(k)
            self.seen_count.add_(k)
            x = x[k:]
            if n + k == len(self.pending):
                self._fit()
                self.pending.zero_()
                self.used.zero_()
        self.last_drift.copy_((self.gain - 1).norm() + self.bias.norm())
        return float(self.last_drift)


class Xavier9Core(Xavier7Core):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calibrator = SignedCalibration()

    def restore_state(self, payload):
        state = payload["state_dict"]
        size = len(state["calibrator.pending"])
        if not 0 <= int(state["calibrator.used"]) < size:
            raise ValueError("invalid pending frame count")
        self.calibrator.reset_online()
        self.calibrator.set_window(size)
        # Initial Xavier 9 runs predate these inherited X7-only buffers.
        state = dict(state)
        for key in ("canon_proto", "sign_grid", "best_sign"):
            state.setdefault("calibrator." + key, getattr(self.calibrator, key))
        super().restore_state({**payload, "state_dict": state})

    @torch.no_grad()
    def stream_states(self, x):
        """Predict before observing. Chunking the same ordered stream is immaterial."""
        if (
            self.training
            or x.ndim != 2
            or x.shape[1] != 16
            or not len(x)
            or not torch.isfinite(x).all()
        ):
            raise ValueError("expected eval mode and nonempty finite [N,16] frames")
        result = []
        while len(x):
            k = len(self.calibrator.pending) - int(self.calibrator.used)
            block, x = x[:k], x[k:]
            result.append(self.decode(block)[0])
            self.calibrator.observe_batch(block)
        return torch.cat(result)

    @torch.no_grad()
    def numeric(self, prompts):
        values = [list(p.encode()[:16].ljust(16, b"\0")) for p in prompts]
        return self.decode(torch.tensor(values, device=self.place.device))[0].tolist()


def load_xavier9(checkpoint_path, device, io_contract):
    data = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = Xavier9Core(cfg=Xavier7Config(**data["cfg"])).to(device)
    model.restore_state(data)
    model.eval()
    return {"module": model, "predict_numeric_fn": model.numeric}
