"""Small, public synthetic acquisition and transfer experiments."""
import math
import hashlib
import torch
import torch.nn.functional as F
try:
    from .scale_core import ProgramCore
except ImportError:
    from scale_core import ProgramCore


def _core_state(core):
    return {f'core.{k}': v.detach() for k,v in core.state_dict().items()}


def _optimizer(parameters, core, lr):
    return torch.optim.AdamW([{'params': list(parameters), 'lr': lr},
                              {'params': core.parameters(), 'lr': 0.0003}])


def _gen(seed, device):
    return torch.Generator(device=device).manual_seed(int(seed))


def _rand(shape, g, d):
    return torch.randn(shape, generator=g, device=d)


def _perm(n, g, d):
    return torch.randperm(n, generator=g, device=d)


def _one(x, n):
    return F.one_hot(x.long(), n).float()


def _emit(log, step, **metrics):
    if log is not None:
        log(step, **{k: float(v) for k, v in metrics.items()})


def _case(name, score, **kw):
    return dict(id=name, score=float(score), **kw)


def _bind(log, forward, *parameters):
    if not hasattr(log, 'bind'):
        return
    class TaskModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.params = torch.nn.ParameterList(parameters)
        def forward(self, digest):
            return forward(digest)
    module = TaskModule()
    def predict(prompts):
        with torch.no_grad():
            values = []
            for prompt in prompts:
                digest = hashlib.sha256(str(prompt).encode()).digest()
                values.append(float(module(digest)))
            return values
    log.bind(module, predict)


def _prefix(arm, seed, steps, device, scale, log):
    d = device
    g = _gen(seed, d)
    n, m = 2 * (int(str(scale).lstrip('S')) // 2), 3
    tables = torch.stack([_perm(n, g, d) for _ in range(m)])
    identity = torch.arange(n, device=d)
    gauge = torch.stack([_perm(n, g, d) for _ in range(m)])
    order = _perm(n, g, d)
    global_gauge = torch.empty_like(order)
    global_gauge[order] = order.roll(1)
    if arm in ('true_prefix', 'terminal_only', 'per_example_shuffle', 'nonisometric'):
        gauge = identity.repeat(m, 1)
    elif arm == 'bijective':
        gauge = global_gauge.repeat(m, 1)
    elif arm == 'inverse_adapter':
        gauge = global_gauge.repeat(m, 1)
    elif arm == 'collision_2to1':
        gauge = (identity // 2).repeat(m, 1)
    else:
        raise ValueError(arm)
    # A shared state distribution and operator-conditioned prefix head.
    base = torch.nn.Parameter(_rand((m, n, n), g, d) * .08)
    core = ProgramCore([n*n]*m,seed,scale,d)
    def get_w():
        return base + .1 * torch.stack(core()).reshape(m,n,n)
    head = torch.nn.Parameter(torch.eye(n, device=d) + .01 * _rand((n, n), g, d))
    opt = _optimizer([base, head], core, .035)
    shuffle_g = _gen(seed+12345, d)
    def predict(digest):
        w = get_w()
        p = _one(torch.tensor([digest[0] % n], device=d), n)
        for j in range(1, 4):
            p = p @ w[digest[j] % m]
        return p.max()
    _bind(log, predict, base, head, *core.parameters())
    def roll(start, ops):
        w = get_w()
        truth = start
        p = _one(start, n)
        prefix_loss = p.sum() * 0
        for j in range(ops.shape[1]):
            op = ops[:, j]
            truth = tables[op, truth]
            p = torch.bmm(p[:, None, :], w[op]).squeeze(1)
            logits = p @ head
            target = gauge[op, truth]
            if arm == 'inverse_adapter':
                # Explicitly invert the label encoding before supervising the shared state.
                target = gauge[op].argsort(1).gather(1,target[:,None]).squeeze(1)
            if arm == 'per_example_shuffle':
                target = target[torch.randperm(len(target), generator=shuffle_g, device=d)]
            if arm == 'nonisometric':
                # Fixed unequal coordinate scales alter loss geometry.
                logits = logits * torch.linspace(.5, 2., n, device=d)
            if arm != 'terminal_only':
                prefix_loss = prefix_loss + F.cross_entropy(logits, target)
        terminal = F.cross_entropy(p, truth)
        return terminal + prefix_loss / max(1, ops.shape[1]), p, truth
    start = log.restore(log.module,opt) if hasattr(log,'restore') else 0
    if start:
        g.set_state(log.extra['g'])
        shuffle_g.set_state(log.extra['shuffle'])
    for t in range(start,steps):
        x = torch.randint(n, (16,), generator=g, device=d)
        ops = torch.randint(m, (16, 2), generator=g, device=d)
        loss, _, _ = roll(x, ops)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if t == steps-1 or (t+1) % 256 == 0:
            _emit(log, t+1, loss=loss.detach())
        if hasattr(log,'checkpoint'):
            log.checkpoint(t+1,log.module,opt,extra=dict(g=g.get_state(),shuffle=shuffle_g.get_state()))
    ev = _gen(seed+9001, d)
    cases = []
    with torch.no_grad():
        w = get_w()
        for label, depth in [('iid', 2), ('plus1', 3), ('plus2', 4), ('cross', 4)]:
            x = torch.randint(n, (192,), generator=ev, device=d)
            ops = torch.randint(m, (192, depth), generator=ev, device=d)
            if label == 'cross':
                ops[:, 0::2] = 0
                ops[:, 1::2] = 1
            truth = x.clone()
            p = _one(x, n)
            for j in range(depth):
                op = ops[:, j]
                truth = tables[op, truth]
                p = torch.bmm(p[:, None, :], w[op]).squeeze(1)
            ok = (p.argmax(1) == truth).float()
            labels, predictions, starts, programs = truth.tolist(), p.argmax(1).tolist(), x.tolist(), ops.tolist()
            for i, v in enumerate(ok.tolist()):
                cases.append(_case(f'{label}:{i}', v, endpoint=label, target=labels[i], prediction=predictions[i], start=starts[i], program=programs[i]))
        # Readout diagnostics use the actual supervised target distribution.
        pref = (w @ head).argmax(-1)
        bottleneck = (pref == gauge.gather(1, tables)).float().mean().item()
        inverse = torch.argsort(gauge, dim=-1)
        rescue = 0.
        if arm != 'collision_2to1':
            rescue = (inverse.gather(1, pref) == tables).float().mean().item()
        full = (w.argmax(-1) == tables).float().mean().item()
        # Fit a terminal decoder using only the supervised prefix code and
        # operator identity. A collision cannot be resolved by this decoder.
        counts = torch.zeros(m,n,n,device=d)
        for op in range(m):
            for state in range(n):
                counts[op,gauge[op,state],state] += 1
        decoded = counts.argmax(-1).gather(1,pref)
        bottleneck_terminal = (decoded == tables).float().mean().item()
    scores = {k: sum(c['score'] for c in cases if c['endpoint']==k)/192 for k in ('iid','plus1','plus2','cross')}
    return dict(primary=(scores['plus1']+scores['plus2']+scores['cross'])/3, **scores,
                bottleneck=bottleneck, bottleneck_terminal=bottleneck_terminal,
                inverse_readout=rescue, full_readout=full), cases, dict(w=w.detach(), base=base.detach(), head=head.detach(), tables=tables, gauge=gauge, **_core_state(core))


def _factor(arm, seed, steps, device, scale, log):
    if arm not in ('lift','bptt','so_only','both_parities','l2_l4_sham','shuffled_catalyst'):
        raise ValueError(arm)
    d = device
    g = _gen(seed, d)
    groups = []
    params = []
    for n in (4, 6):
        eye = torch.eye(n, device=d)
        odd = torch.roll(torch.arange(n, device=d), 1)
        even = torch.arange(n, device=d)
        even[:3] = torch.tensor([1,2,0], device=d)
        targets, singulars, cats = [], [], []
        for parity in (0, 1):
            for condition in (1., 20.):
                perm = odd if parity else even
                conj = _perm(n,g,d)
                p = eye[perm][conj][:,conj]
                s = p.clone()
                s[-1] = s[-2]
                c = eye[_perm(n,g,d)] @ torch.diag(torch.linspace(1.,1./condition,n,device=d))
                targets.append(p); singulars.append(s); cats.append(c)
        target, singular, cat = map(torch.stack, (targets,singulars,cats))
        obs_cat = cat.roll(1,0) if arm == 'shuffled_catalyst' else cat
        # Fixed observation noise on singular catalyst products.
        noise = _rand((4,n,n),g,d) * .005
        product = cat @ singular + noise
        p2 = target @ target
        p3 = p2 @ target
        p4 = p2 @ p2
        recovered = torch.linalg.solve(p2,p3)
        singular_fit = torch.nn.Parameter(_rand((4,n,n),g,d)*.05)
        raw = torch.nn.Parameter(_rand((4,n,n),g,d)*.05)
        params.extend((raw,singular_fit))
        groups.append((n,eye,target,singular,cat,obs_cat,product,p2,p3,p4,recovered,raw,singular_fit))
    core = ProgramCore([2*n*n for n in (4,6) for _ in range(4)],seed,scale,d)
    def effective():
        features = core()
        out = []
        for k,group in enumerate(groups):
            n = group[0]
            delta = torch.stack(features[4*k:4*k+4]).reshape(4,2,n,n)
            out.append((group[-2]+.1*delta[:,0],group[-1]+.1*delta[:,1]))
        return out
    def predict(digest):
        k = digest[0] % len(groups)
        group = groups[k]
        raw = matrix(effective()[k][0],group[2],group[1])[digest[1] % 4]
        return torch.linalg.matrix_power(raw, 3)[digest[2] % raw.shape[0],digest[3] % raw.shape[0]]
    opt = _optimizer(params, core, .05)
    def matrix(raw, target, eye):
        if arm in ('so_only','both_parities'):
            a = torch.matrix_exp(raw-raw.transpose(-1,-2))
            if arm == 'both_parities':
                reflect = eye.repeat(4,1,1)
                reflect[2:,0,0] = -1
                a = a @ reflect
            return a
        return raw
    _bind(log,predict,*params,*core.parameters())
    start = log.restore(log.module,opt) if hasattr(log,'restore') else 0
    for t in range(start,steps):
        loss = torch.zeros((),device=d)
        fitted = effective()
        for group, (raw,sfit) in zip(groups,fitted):
            n,eye,target,singular,cat,obs_cat,product,p2,p3,p4,recovered,_,_ = group
            a = matrix(raw,target,eye)
            if arm in ('lift','shuffled_catalyst'):
                loss = loss + F.mse_loss(a,recovered)
            else:
                a2 = a @ a
                loss = loss + F.mse_loss(a2,p2)
                loss = loss + F.mse_loss(a2 @ a2,p4) if arm == 'l2_l4_sham' else loss + F.mse_loss(a2 @ a,p3)
            loss = loss + F.mse_loss(obs_cat @ sfit,product)
        opt.zero_grad(); loss.backward(); opt.step()
        if t == steps-1 or (t+1)%256 == 0:
            _emit(log,t+1,loss=loss.detach())
        if hasattr(log,'checkpoint'):
            log.checkpoint(t+1,log.module,opt)
    cases, endpoint = [], {'l1':[], 'mixed':[], 'singular':[]}
    states = {}
    residuals, energies = [], []
    with torch.no_grad():
        fitted = effective()
        for group, (raw,sfit) in zip(groups,fitted):
            n,eye,target,singular,cat,obs_cat,product,p2,p3,p4,recovered,base,sbase = group
            a = matrix(raw,target,eye)
            mixed = torch.roll(eye,1,0)
            preds = (a, torch.linalg.matrix_power(a @ mixed,4), sfit)
            golds = (target, torch.linalg.matrix_power(target @ mixed,4), singular)
            residuals.append((obs_cat @ sfit-product).square().mean().item())
            energies.extend(torch.linalg.svdvals(cat).amin(-1).tolist())
            for label,pred,gold in zip(endpoint,preds,golds):
                ok = (pred.argmax(-1)==gold.argmax(-1)).float().tolist()
                labels, predictions = gold.argmax(-1).tolist(), pred.argmax(-1).tolist()
                for j,row in enumerate(ok):
                    endpoint[label].extend(row)
                    for i,v in enumerate(row):
                        cases.append(_case(f'{n}:{label}:{j}:{i}',v,endpoint=label,target=labels[j][i],prediction=predictions[j][i],parity=j//2,condition=(1 if j%2==0 else 20)))
            states[f'raw{n}'] = raw.detach()
            states[f'singular{n}'] = sfit.detach()
            states[f'base{n}'] = base.detach()
            states[f'singular_base{n}'] = sbase.detach()
    states.update(_core_state(core))
    vals = {k:sum(v)/len(v) for k,v in endpoint.items()}
    split = {}
    for label in ('l1','mixed','singular'):
        for parity in (0,1):
            subset = [c['score'] for c in cases if c['endpoint']==label and c['parity']==parity]
            split[f'{label}_parity{parity}'] = sum(subset)/len(subset)
    return dict(primary=(vals['l1']+vals['mixed'])/2,**vals,**split,
                quotient_residual=sum(residuals)/len(residuals),min_catalyst_sv=min(energies)),cases,states


def _transfer(block, arm, seed, steps, device, scale, log):
    if arm not in ('canonical_transfer','scratch','rescrambled','low_rank','frozen_permutation'):
        raise ValueError(arm)
    d = device
    g = _gen(seed,d)
    n = int(str(scale).lstrip('S'))
    basis, _ = torch.linalg.qr(_rand((n,n),g,d))
    skill = basis[:,:2]
    direction = (basis[:,0]+.5*basis[:,1])[:,None]
    prior, target = (skill,direction) if block == 'E03' else (direction,skill)
    enc = torch.nn.Parameter(_rand((n,2),g,d)*.1)
    core = ProgramCore([n*2],seed,scale,d)
    def get_enc():
        return enc + .1 * core()[0].reshape(n,2)
    dec = torch.nn.Parameter(_rand((2,prior.shape[1]),g,d)*.1)
    target_g = _gen(seed+25000,d)
    read = torch.nn.Parameter(_rand((2,target.shape[1]),target_g,d)*.1)
    opt = _optimizer([enc, dec], core, .04)
    fixed_enc = None
    def predict(digest):
        x = torch.tensor([(v-127.5)/127.5 for v in digest[:n]],device=d)
        return (x @ (fixed_enc if fixed_enc is not None else get_enc()) @ read).mean()
    _bind(log,predict,enc,dec,read,*core.parameters())
    pre_steps = 0 if arm == 'scratch' else steps//2
    steps -= pre_steps
    # Identify the saved optimizer phase before loading its parameter groups.
    saved=max([int(p.name) for p in log.directory.glob('*') if p.name.isdigit()] or [0]) if hasattr(log,'directory') else 0
    start=0
    if saved>pre_steps:
        opt=torch.optim.AdamW([read],lr=.04) if arm!='scratch' else _optimizer([enc,read],core,.04)
    if hasattr(log,'restore'):
        start=log.restore(log.module,opt)
    if start:
        g.set_state(log.extra['g'])
    for t in range(start,pre_steps):
        x = _rand((16,n),g,d)
        loss = F.mse_loss(x @ get_enc() @ dec,x @ prior)
        opt.zero_grad(); loss.backward(); opt.step()
        if hasattr(log,'checkpoint'):
            log.checkpoint(t+1,log.module,opt,extra=dict(g=g.get_state()))
    prior_rng = g.get_state()
    old_read = dec.detach().clone()
    with torch.no_grad():
        pretrained_enc = get_enc().detach().clone()
        if arm == 'rescrambled':
            pretrained_enc = pretrained_enc[_perm(n,g,d)]
        if arm == 'low_rank':
            pretrained_enc[:,1].zero_()
        if arm == 'frozen_permutation':
            pretrained_enc = pretrained_enc.flip(1)
    frozen = arm != 'scratch'
    enc.requires_grad_(not frozen)
    core.requires_grad_(not frozen)
    fixed_enc = pretrained_enc if frozen else None
    def active_enc():
        return fixed_enc if frozen else get_enc()
    g = target_g
    if start<=pre_steps:
        opt = torch.optim.AdamW([read], lr=.04) if frozen else _optimizer([enc, read], core, .04)
    else:
        g.set_state(log.extra['target_g'])
    testg = _gen(seed+801,d)
    xt = _rand((256,n),testg,d)
    yt = xt @ target
    prior_y = xt @ prior
    def accuracy(pred,y):
        return (pred.sign()==y.sign()).float().mean().item()
    streak, crossing = 0,-1
    if start>pre_steps:
        streak,crossing=log.extra['crossing']
    for t in range(max(0,start-pre_steps),steps):
        x = _rand((16,n),g,d)
        loss = F.mse_loss(x @ active_enc() @ read,x @ target)
        opt.zero_grad(); loss.backward(); opt.step()
        if (t+1)%16 == 0 or t == steps-1:
            with torch.no_grad():
                acc = accuracy(xt @ active_enc() @ read,yt)
            streak = streak+1 if acc >= .85 else 0
            if streak >= 2 and crossing < 0:
                crossing = t+1
        if t == steps-1 or (t+1)%256 == 0:
            _emit(log,t+1,loss=loss.detach(),accuracy=accuracy((xt @ active_enc() @ read).detach(),yt))
        if hasattr(log,'checkpoint'):
            log.checkpoint(pre_steps+t+1,log.module,opt,extra=dict(g=prior_rng,target_g=g.get_state(),crossing=(streak,crossing)))
    with torch.no_grad():
        fitted_enc = active_enc()
        pred = xt @ fitted_enc @ read
        correct = (pred.sign()==yt.sign()).float().mean(1).tolist()
        retention = accuracy(xt @ fitted_enc @ old_read,prior_y) if pre_steps else 0.
        projector = fitted_enc @ torch.linalg.pinv(fitted_enc)
        lost = ((torch.eye(n,device=d)-projector) @ target).square().sum().item()
        floor = lost / target.shape[1]
        score = sum(correct)/len(correct)
    labels, predictions = yt.sign().tolist(), pred.sign().tolist()
    cases = [_case(f'target:{i}',v,target=labels[i],prediction=predictions[i]) for i,v in enumerate(correct)]
    return dict(primary=score,accuracy=score,crossing_steps=crossing,
                censored=float(crossing < 0),pre_samples=16*pre_steps,
                target_samples=16*steps,total_samples=16*(pre_steps+steps),
                retention=retention,lost_direction_energy=lost,
                isotropic_mse_floor=floor),cases,dict(encoder=fitted_enc.detach(),encoder_base=enc.detach(),
                readout=read.detach(),prior_readout=old_read,prior=prior,target=target,**_core_state(core))


def run(block, arm, seed, steps, device, scale, log=None):
    torch.set_num_threads(1)
    if steps < 1:
        raise ValueError('steps must be positive')
    if block == 'E01':
        return _prefix(arm,seed,steps,device,scale,log)
    if block == 'E02':
        return _factor(arm,seed,steps,device,scale,log)
    if block in ('E03','E03-reverse'):
        return _transfer(block,arm,seed,steps,device,scale,log)
    raise ValueError(block)
