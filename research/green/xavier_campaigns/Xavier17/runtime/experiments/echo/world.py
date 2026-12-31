"""Hidden binary Markov process, independent label corruption, no teacher metadata."""
import torch
from torch.nn import functional as F
from .model import BLOCK, infer_rates, traces

NOISY = (.01, .12)
VOLATILE = ((1-(1-2*NOISY[0])*(1-2*NOISY[1])**2)/2, 0.)
REGIMES = {"stable": NOISY, "volatile": VOLATILE, "outside": (.025, .29),
           "mixed": (.11, .08)}


def stream(seed, b, objects, device, regime="train", switching=False):
    rng = torch.Generator(device=device).manual_seed(seed)

    def rand(*shape):
        return torch.rand(*shape, device=device, generator=rng)

    if regime == "train":
        # Rates resampled per life. Only the public stream reaches forward().
        params = rand(b, 2, 2)*torch.tensor([.32, .21], device=device)
        pivot = (rand(b, 1)*.5+.25)*objects
        use = torch.arange(objects, device=device)[None, :] >= pivot
        rates = torch.where(use[..., None], params[:, 1:2], params[:, :1]) if switching else params[:, :1]
    else:
        first, last = (regime.split(">") if ">" in regime else (regime, regime))
        rates = torch.tensor([REGIMES[first], REGIMES[last]], device=device)
        rates = rates[(torch.arange(objects, device=device) >= objects//2).long()][None]
    h, e = rates.unbind(-1)
    flips = rand(b, objects, BLOCK) < h[..., None]
    flips[:, :, 0] = rand(b, objects) < .5
    hidden = flips.long().cumsum(-1) % 2
    public = hidden ^ (rand(b, objects, BLOCK) < e[..., None]).long()
    return public, hidden


def loss(logits, tokens):
    pred = logits.reshape_as(tokens)[:, :, :-1]
    return F.binary_cross_entropy_with_logits(pred, tokens[:, :, 1:].float())


def oracle(public, regime):
    # Only used by the judge. It knows the two true rates at each time.
    first, last = (regime.split(">") if ">" in regime else (regime, regime))
    o = public.size(1)
    rates = torch.tensor([REGIMES[first], REGIMES[last]], device=public.device)
    h, e = rates[(torch.arange(o, device=public.device) >= o//2).long()].unbind(-1)
    return filter_reports(public, h, e)


def estimated(public):
    moments, _ = traces(public.float()*2-1)
    h, e = infer_rates(moments).unbind(-1)
    return filter_reports(public, h, e)


def adaptive(public):
    """Mix three memory horizons using past predictive loss, without change flags."""
    hist = torch.stack([(a*b).float().mean(-1) for a,b in [
        (2*public[:,:,1:]-1, 2*public[:,:,:-1]-1),
        (2*public[:,:,2:]-1, 2*public[:,:,:-2]-1)]], -1)
    sums = F.pad(hist.cumsum(1)[:, :-1], (0,0,1,0))
    t = torch.arange(public.size(1),device=public.device)
    estimates = []
    for horizon in (3, 9, public.size(1)):
        diff = sums-sums[:, (t-horizon).clamp_min(0)]
        theta = infer_rates(diff/t.clamp(1,horizon)[None,:,None])
        estimates.append(filter_reports(public,*theta.unbind(-1)))
    forecasts = torch.stack(estimates, -1)
    p = forecasts[:, :, :-1].clamp(.001,.999)
    correct = torch.where(public[:, :, 1:, None].bool(), p, 1-p)
    evidence = correct.log().sum(2)
    belief = torch.zeros_like(evidence[:,0])
    weights = []
    for past in evidence.unbind(1):
        weights.append(belief.softmax(-1))
        belief = .65*belief + past
    return (forecasts*torch.stack(weights,1)[:,:,None,:]).sum(-1)


def filter_reports(public, h, e):
    prior = .5
    forecasts = []
    for obs in public.unbind(-1):
        likelihood = torch.where(obs.bool(), 1-e, e)
        denom = prior*likelihood+(1-prior)*(1-likelihood)
        # Estimated zero-error models can encounter impossible events.
        post = torch.where(denom > 0, prior*likelihood/denom.clamp_min(1e-12), obs.float())
        prior = h+(1-2*h)*post
        forecasts.append(e+(1-2*e)*prior)
    return torch.stack(forecasts, -1)


def data_fixture():
    rows = {}
    for split, seed in (("train", 122), ("eval", 677)):
        x, _ = stream(seed, 32, 2, "cpu")
        rows[split] = [dict(prompt=row[:-1], parent_id=f"{split}-{i}",
                            gold=str(row[-1]), oracle_expected=str(int(x[i, -1, -1])))
                       for i, row in enumerate(x.flatten(1).tolist())]
    return rows
