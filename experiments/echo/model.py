"""A bit sequence is the entire public interface. Each object lasts 16 reports."""
import torch
from torch import nn
from torch.nn import functional as F

BLOCK = 16
ARMS = ("local", "recurrent", "lag1", "echo", "recent", "rates")


def traces(s):
    # [lives, objects, time] -> [lives, objects, moments]. Completed objects only.
    moments = torch.stack([(s[:, :, d:] * s[:, :, :-d]).mean(-1)
                           for d in (1, 2)], -1)
    total = F.pad(moments.cumsum(1)[:, :-1], (0, 0, 1, 0))
    count = torch.arange(s.size(1), device=s.device).view(1, -1, 1)
    recent = total - F.pad(total, (0, 0, 3, 0))[:, :s.size(1)]
    return total/count.clamp_min(1), recent/count.clamp(1, 3)


def infer_rates(history):
    """Two-moment plug-in estimator, constrained to persistent binary worlds."""
    c1, c2 = history.unbind(-1)
    rho = (c2 / c1.clamp_min(.01)).clamp(.02, 1.)
    noise = (1-(c1 / rho).clamp(0., 1.).sqrt()) / 2
    hazard = (1-rho)/2
    empty = (history == 0).all(-1)
    return torch.where(empty[..., None], torch.full_like(history, .15),
                       torch.stack((hazard, noise), -1))


class Echo(nn.Module):
    def __init__(self, arm, width):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm, self.width = arm, width
        self.encoder = nn.Sequential(nn.Linear(6, width), nn.SiLU())
        self.core = nn.GRU(width, width, batch_first=True)
        self.read = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))

    def forward(self, tokens, intervention="none"):
        b, t = tokens.shape
        x = F.pad(tokens % 2, (0, -t % BLOCK)).reshape(b, -1, BLOCK)
        signs = x.float()*2-1
        # Relative coordinates impose exact invariance to swapping both symbols.
        ref = signs[:, :, :1]
        local = signs * ref
        pos = torch.arange(BLOCK, device=x.device).float().expand_as(local) / (BLOCK-1)
        history, recent = traces(signs)
        if self.arm == "lag1":
            history = history * history.new_tensor([1., 0.])
        elif self.arm == "recent":
            history = recent
        elif self.arm in ("local", "recurrent"):
            history = torch.zeros_like(history)
        if intervention == "erase":
            history = torch.zeros_like(history)
        elif intervention == "permute":
            history = history.roll(1, 0)
        elif intervention == "no_lag2":
            history = history * history.new_tensor([1., 0.])
        elif intervention != "none":
            raise ValueError(intervention)
        if self.arm == "rates":
            history = infer_rates(history)
        a, c = history.unbind(-1)
        # Controls replace missing moment channels with redundant public features.
        a = a.unsqueeze(-1).expand_as(local)
        c = c.unsqueeze(-1).expand_as(local)
        f = torch.stack((local, pos, local*pos, local.cumsum(-1)/(1+pos*(BLOCK-1)),
                         local+a, pos+c), -1)
        length = x.size(1)*BLOCK if self.arm == "recurrent" else BLOCK
        seq = self.encoder(f).reshape(-1, length, self.width)
        out, _ = self.core(seq)
        logits = self.read(out).reshape_as(signs)*ref
        return logits.reshape(b, -1, 1)[:, :t]


def adapter(model, name):
    from anra_v5.palantiri import GauntletBridge
    device = next(model.parameters()).device

    @torch.no_grad()
    def read(prompts):
        # Generic prompts are outside the training language. Numeric schema only.
        bits = [list(str(p).encode("utf8")[-128:]) or [0] for p in prompts]
        x = torch.tensor([r+[0]*(128-len(r)) for r in bits], device=device)
        p = model(x).sigmoid()
        return [round(float(v), 5) for v in
                p[range(len(bits)), [len(r)-1 for r in bits], 0].cpu()]

    return GauntletBridge.build_live_adapter(
        model_id=name, architecture_id="echo-"+model.arm, io_contract="numeric_readout",
        module=model, device=str(device), predict_numeric_fn=read, batch_size=64)


def restore(checkpoint_path, device, io_contract, **kwargs):
    obj = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    m = Echo(obj["arm"], obj["width"])
    m.load_state_dict(obj["weights"])
    return adapter(m.to(device).eval(), obj["name"])
