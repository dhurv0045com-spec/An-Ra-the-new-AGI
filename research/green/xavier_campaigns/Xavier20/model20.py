"""X20. Neural primitives and a four-way recurrent belief readout."""
import torch
from torch import nn
from torch.nn import functional as F
from types import SimpleNamespace
from hyperion20 import _MultiHypothesisBeliefBank
from model19 import Xavier19, metrics
from tasks19 import world, OLD, NEW, DOMAINS

ARMS = ("uniform", "uniform_bank", "adaptive", "adaptive_bank")


class Hypotheses(nn.Module):
    """Hyperion-inspired competing slots, recurrent update and FiLM feedback."""
    def __init__(self, baseline, dim):
        super().__init__()
        self.base = baseline
        self.bank = _MultiHypothesisBeliefBank(SimpleNamespace(
            d_model=dim, d_hyp=64, n_hypotheses=4, use_multi_hyp=True))
        self.norm = nn.LayerNorm(dim)
        self.film = nn.Linear(64, 2 * dim)
        self.enabled = True

    def forward(self, z):
        base = self.base(z)
        if not self.enabled:
            return base
        h,w = self.bank.init_state(len(z), 1, z.device, z.dtype)
        state = z[:,None]
        for _ in range(2):
            feedback,h,w,belief,_ = self.bank(self.norm(state),h,w)
            state = state + feedback
        scale, shift = self.film(belief[:,0]).chunk(2, -1)
        return base * (1 + .25 * scale.tanh()) + shift + feedback[:,0]


class Xavier20(Xavier19):
    def __init__(self, size):
        super().__init__(size)
        self.mix = Hypotheses(self.mix, self.project.out_features)
        # Shared bit dynamics, learned from the visible action demonstrations.
        self.transition = nn.Sequential(nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 1))
        # Local stop decision has no access to the requested depth.
        self.stop = nn.Sequential(nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 1))

    def predict(self, a, disable=False):
        # Context rows have spare feature columns. Feed inferred transition
        # signs and learned key/query agreement to the shared transformer.
        obs = a
        a = obs.clone()
        a[:, :4, 48:56] = self.effects(obs).tanh()
        a[:, :-1, 56] = self.halt(obs[:, :-1, :16], obs[:, -1:, :16]).sigmoid()
        return super().predict(a, disable)

    def effects(self, x):
        obs = torch.stack((x[:, :4, :8], x[:, :4, 16:24]), -1)
        return self.transition(obs).squeeze(-1)

    def halt(self, current, marker):
        features = torch.stack(((current * marker).sum(-1), (current-marker).abs().sum(-1)), -1)
        return self.stop(features).squeeze(-1)

    def auxiliary(self, x, task):
        z = self(x)
        if task == "graph":
            a = x[:, -1, :16]
            b = torch.where((torch.arange(len(a), device=a.device) % 2 == 0)[:, None],
                            a, x[:, 0, :16])
            stop_loss = F.binary_cross_entropy_with_logits(self.halt(a, b), (a == b).all(-1).float())
            return z, stop_loss * .5
        if task != "tools":
            return z, 0.
        change = x[:, :4, :8] * x[:, :4, 16:24]
        model_loss = F.binary_cross_entropy_with_logits(self.effects(x), (change > 0).float())
        valid, _ = actions(change, x[:, -1, :8], x[:, -1, 16:24])
        # Maximize the mass on ALL shortest next actions. Already solved means stop.
        p = z[:, :16].log_softmax(-1)[:, :5]
        return z, model_loss - p.masked_fill(~valid, -torch.inf).logsumexp(-1).mean()


def actions(change, state, goal):
    """Explicit model-based search over four involutions. Return ties and distance."""
    masks = torch.arange(16, device=state.device)[:, None]
    take = (masks >> torch.arange(4, device=state.device)) & 1
    effects = torch.where(take[None, :, :, None].bool(), change[:, None], 1.).prod(2)
    feasible = (state[:, None] * effects == goal[:, None]).all(-1)
    costs = take.sum(-1)[None].masked_fill(~feasible, 99)
    length = costs.min(1).values
    best = (costs == length[:, None]) & feasible
    valid = (best[:, :, None] & take.bool()[None]).any(1)
    return torch.cat((valid, length[:, None] == 0), 1), length


def occurrence(task, visit):
    """Independent counters. Avoid locking depth and width to replay turns."""
    if task == "graph":
        return 1 + int(visit % 4 == 3)
    if task in ("language", "tools"):
        return (1, 2, 1, 3)[visit % 4]
    return 1


def schedule(arm, step, quality):
    # Three new updates, then one old. Every other old cycle is protected.
    if step % 4 != 3:
        return NEW[(step - step // 4) % len(NEW)]
    cycle, slot = divmod(step // 4, len(OLD))
    if arm.startswith("adaptive") and cycle % 2:
        return min(OLD, key=quality.get)
    return OLD[slot]


def sample(task, visit, seed, n, warm=False):
    # Independent seed spaces per domain and phase. No step modulo decides difficulty.
    stream = seed * 10**9 + (0 if warm else 10**8) + DOMAINS.index(task) * 10**6
    if visit >= 10**6:
        raise ValueError("domain stream exhausted")
    key = stream + visit
    depth = occurrence(task, visit)
    return world(task, key, n, "cuda", depth=depth, width=(8, 12, 8)[visit % 3])
