"""Trained text-token decision, verification and revision experiments."""
import random
import torch
from torch import nn
from torch.nn import functional as F

ARMS = {'Mthink': ('adaptive', 'direct', 'verifier', 'confidence', 'lcb', 'bridge', 'revision')}


def make_cases(seed, n, drill=0):
    rng = random.Random(seed)
    result = []
    for _ in range(n):
        start = rng.randrange(8)
        base = [rng.randrange(3) for _ in range(4)]
        ops = base[:2] if drill == 0 else ([base[0], 3] if drill == 1 else base)
        hops = len(ops)
        state = start
        for op in ops:
            state = ((state + 1) % 8 if op == 0 else (state + 3) % 8 if op == 1
                     else 7 - state if op == 2 else (state * 3 + 1) % 8)
        names = ('increment', 'advance three', 'invert', 'triple then increment')
        prompt = 'start %d; %s; answer?' % (start, '; '.join(names[o] for o in ops))
        result.append((prompt, state, hops))
    return result


def encode(rows, device):
    # Character IDs preserve the original public text and position.
    x = torch.zeros(len(rows), 128, dtype=torch.long, device=device)
    for i, (text, _, _) in enumerate(rows):
        b = text.encode('utf8')[:128]
        x[i, :len(b)] = torch.tensor([c + 1 for c in b], device=device)
    return x


class Decision(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('stop_threshold', torch.tensor(1.01))
        self.tokens = nn.Embedding(257, 8, padding_idx=0)
        self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(128 * 8, 64), nn.Tanh())
        self.heads = nn.ModuleList(nn.Linear(64, 8) for _ in range(3))
        self.verify = nn.Sequential(nn.Linear(64 + 8, 32), nn.Tanh(), nn.Linear(32, 1))

    def forward(self, x):
        h = self.encoder(self.tokens(x))
        return h, torch.stack([head(h) for head in self.heads], dim=1)

    def verification(self, h, candidate):
        return self.verify(torch.cat((h, F.one_hot(candidate, 8).float()), dim=-1)).squeeze(-1)


def decide(model, x, block, arm):
    if arm == 'direct':
        h = model.encoder(model.tokens(x))
        pred = model.heads[0](h).argmax(-1)
        return pred, torch.zeros_like(pred), torch.zeros(len(x), 3, device=x.device)
    if arm == 'adaptive':
        h = model.encoder(model.tokens(x))
        pred = torch.zeros(len(x), dtype=torch.long, device=x.device)
        index = torch.zeros_like(pred)
        conf = torch.zeros(len(x), 3, device=x.device)
        active = torch.ones(len(x), dtype=torch.bool, device=x.device)
        for k in range(3):
            ids = active.nonzero(as_tuple=True)[0]
            if not len(ids):
                break
            candidate = model.heads[k](h[ids]).argmax(-1)
            certainty = torch.sigmoid(model.verification(h[ids], candidate))
            pred[ids] = candidate
            index[ids] = k
            conf[ids, k] = certainty
            active[ids] = certainty < model.stop_threshold if k < 2 else False
        return pred, index, conf
    h, logits = model(x)
    probs = logits.softmax(-1)
    candidates = logits.argmax(-1)
    conf = torch.sigmoid(torch.stack([model.verification(h, candidates[:, k]) for k in range(3)], 1))
    index = torch.zeros(len(x), dtype=torch.long, device=x.device)
    if arm == 'verifier':
        index = conf.argmax(1)
    elif arm == 'confidence':
        index = probs.max(-1).values.argmax(1)
    elif arm == 'lcb':
        # Wilson lower confidence bound for each candidate's votes; no labels
        # or evaluation-set tuning enter this selection.
        votes = (candidates[:, :, None] == candidates[:, None, :]).float().sum(-1)
        n, z = 3., 1.96
        p = votes / n
        lower = (p + z*z/(2*n) - z * torch.sqrt(p*(1-p)/n + z*z/(4*n*n))) / (1+z*z/n)
        index = (lower + .01 * conf).argmax(1)
    elif arm == 'bridge':
        index.fill_(2)
    elif arm == 'revision':
        # A proposed revision is accepted only if its learned verification
        # score exceeds the initial answer by a margin accounting for cost.
        best = conf[:, 1:].argmax(1) + 1
        proposal = conf.gather(1, best[:, None]).squeeze(1)
        index = torch.where(proposal > conf[:, 0] + .05, best, index)
    pred = candidates.gather(1, index[:, None]).squeeze(1)
    return pred, index, conf


def run(block, arm, seed, steps, device, scale, log):
    if block not in ARMS or arm not in ARMS[block]:
        raise ValueError((block, arm))
    torch.manual_seed(seed)
    model = Decision().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    def predict(prompts):
        rows = [(str(p), 0, 0) for p in prompts]
        with torch.no_grad():
            return decide(model, encode(rows, device), block, arm)[0].float().cpu().tolist()
    log.bind(model, predict)
    start = log.restore(model, opt)
    model.train()
    for step in range(start, steps):
        rows = make_cases(seed * 100000 + step, 16)
        x = encode(rows, device)
        y = torch.tensor([r[1] for r in rows], device=device)
        h, logits = model(x)
        ce = sum(F.cross_entropy(logits[:, k], y) for k in range(3)) / 3
        # Balanced true/false candidate verification gives a measurable
        # supervised correctness signal even before the decision heads learn.
        wrong = (y + 1 + (step % 7)) % 8
        verify = (F.binary_cross_entropy_with_logits(model.verification(h, y), torch.ones_like(y, dtype=torch.float)) +
                  F.binary_cross_entropy_with_logits(model.verification(h, wrong), torch.zeros_like(y, dtype=torch.float))) / 2
        opt.zero_grad(set_to_none=True)
        (ce + .3 * verify).backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if step % 64 == 0 or step + 1 == steps:
            log(step + 1, loss=float((ce + .3 * verify).detach()))
        log.checkpoint(step + 1, model, opt)
    model.eval()
    # Choose an early-stop threshold from a separate deterministic calibration
    # set. If no threshold has eight examples and >=75% accuracy, never stop
    # early. This does not claim a statistical coverage guarantee.
    calibration = make_cases(8000000 + seed, 128)
    with torch.no_grad():
        h, logits = model(encode(calibration, device))
        candidate = logits[:, 0].argmax(-1)
        certainty = torch.sigmoid(model.verification(h, candidate))
        target = torch.tensor([r[1] for r in calibration], device=device)
        threshold = 1.01
        for t in (.5, .6, .7, .8, .9):
            selected = certainty >= t
            if int(selected.sum()) >= 8 and float((candidate[selected] == target[selected]).float().mean()) >= .75:
                threshold = t
                break
        model.stop_threshold.fill_(threshold)
    n = 16 if steps <= 4 else 128
    # Every arm sees the same three drills: ordinary stopping, distribution
    # shift, and shifted longer-hop chains.
    rows = sum((make_cases(9000000 + seed, n, drill=k) for k in range(3)), [])
    with torch.no_grad():
        pred, depth, confidence = decide(model, encode(rows, device), block, arm)
    cases = []
    for i, ((prompt, target, hops), p, d) in enumerate(zip(rows, pred.cpu().tolist(), depth.cpu().tolist())):
        score = int(p == target)
        cost = .02 * (d if arm == 'adaptive' else (0 if arm == 'direct' else 2))
        cases.append(dict(id=f'{block}-{seed}-{i}', prompt=prompt, prediction=p, target=target,
                          score=score, utility=score-cost, computation_cost=cost, hops=hops,
                          drill=('stopping', 'drift', 'bridge')[i // n]))
    metrics = dict(primary=sum(c['score'] for c in cases)/len(cases),
                   utility=sum(c['utility'] for c in cases)/len(cases),
                   mean_cost=sum(c['computation_cost'] for c in cases)/len(cases),
                   stop_threshold=float(model.stop_threshold))
    return metrics, cases, model.state_dict()
