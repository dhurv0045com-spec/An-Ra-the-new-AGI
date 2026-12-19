"""Synthetic continual learning and episodic memory screens."""
import os
import math
import random
import copy
import time
import sys
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

# Import the repository's production block directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'gen_c_v10_nextgen'))
from hexblock_v8 import HexBlockV8, HexBlockV8Config


def _blocks(scale, steps):
    tiny = steps <= 4
    width, heads, layers = (32, 4, 2) if tiny else (408, 6, 10)
    cfg = HexBlockV8Config(d_model=width, n_heads=heads, n_kv_heads=2,
                           d_state=width//2)
    return width, nn.ModuleList([HexBlockV8(cfg) for _ in range(layers)])


def _encode(blocks, x):
    for block in blocks:
        x = block(x)
    return x


def _rand(g, *shape):
    return torch.randn(*shape, generator=g)


def _basis(x, tol=1e-5):
    if x.numel() == 0:
        return x.new_empty(x.shape[-1], 0)
    _, s, v = torch.linalg.svd(x, full_matrices=False)
    return v[s > s.max() * tol].T.contiguous()


class Continual(nn.Module):
    def __init__(self, scale='S20', steps=1024):
        super().__init__()
        width, self.blocks = _blocks(scale, steps)
        self.input = nn.Linear(40, width)
        self.query = nn.Parameter(torch.zeros(width))
        self.extra = nn.Linear(40, width // 2)
        self.out = nn.Linear(width + width // 2, 6, bias=False)
        self.value = nn.Linear(width + width // 2, 1)
        self.width = width
        self.expanded = False

    def features(self, x):
        tokens = torch.stack((self.input(x), self.query.expand(x.shape[0], -1)), dim=1)
        h = _encode(self.blocks, tokens)[:, -1]
        e = torch.tanh(self.extra(x)) if self.expanded else x.new_zeros(x.shape[0], self.width // 2)
        return torch.cat((h, e), -1)

    def forward(self, x):
        h = self.features(x)
        return self.out(h), self.value(h).squeeze(-1)


def continual(arm, seed, steps, device, scale, log):
    g = torch.Generator().manual_seed(seed + 102)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    m = Continual(scale, steps).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=.0003, weight_decay=0)
    # Disjoint task subspaces plus shared coordinates create controlled interference.
    teachers = _rand(g, 4, 40, 6).to(device)
    masks = torch.zeros(4, 40, device=device)
    masks[:, :8] = 1
    for t in range(4):
        masks[t, 8+8*t:16+8*t] = 1
    def batch(task, n, gen):
        x = _rand(gen, n, 40).to(device) * masks[task]
        y = (x @ teachers[task]).argmax(-1)
        return x, y
    eg = torch.Generator().manual_seed(100000 + seed)
    tests = [batch(t, 256, eg) for t in range(4)]
    anchors = [batch(t, 32, eg)[0] for t in range(4)]
    replay_rng = random.Random(seed + 501)
    reservoir_rng = random.Random(seed + 502)
    reservoir = []
    seen = 0
    rx_store = torch.zeros(256,40,device=device)
    ry_store = torch.zeros(256,dtype=torch.long,device=device)
    projected = arm in ('post_project_replay_expand','post_only','no_replay','pre_project')
    expand = arm in ('post_project_replay_expand','pre_project','dead_expand','expansion_only','no_replay')
    replay = arm in ('post_project_replay_expand','dead_expand','replay_only','pre_project')
    phase = arm != 'joint_ce_value'
    def predict(prompts):
        x = torch.zeros(len(prompts), 40, device=device)
        for i, prompt in enumerate(prompts):
            x[i, sum(prompt.encode('utf8')) % 40] = 1
        with torch.no_grad():
            return m(x)[0].amax(-1).cpu().tolist()
    if hasattr(log, 'bind'):
        log.bind(m, predict)
    opt.zero_grad()
    metrics = {}
    cases = []
    parent = None
    old_tasks = []
    px = ph = None
    protected = {}
    maxdrift = 0.
    leak = 0.
    cosine = 0.
    value_loss = 0.
    eval_step = max(1, steps // 4)
    schedule = [0, 1, 2, 3]
    switch_scores = []
    def accuracy(t):
        with torch.no_grad():
            x, y = tests[t]
            return (m(x)[0].argmax(-1) == y).float().mean().item()
    def protect():
        nonlocal px, ph, protected
        if not old_tasks or not projected:
            px = ph = None
            return
        xs = torch.cat([anchors[t] for t in sorted(set(old_tasks))])
        captured = {}
        hooks = []
        for mod in m.modules():
            if isinstance(mod, nn.Linear):
                def capture(module, inputs, output):
                    captured[module.weight] = inputs[0].detach().reshape(-1, module.in_features)
                hooks.append(mod.register_forward_hook(capture))
        with torch.no_grad():
            px = _basis(xs)
            ph = _basis(m.features(xs))
            m(xs)
            captured[m.extra.weight] = xs
            protected = {}
            for param, inp in captured.items():
                # QR gives an orthonormal basis of observed input directions.
                q, r = torch.linalg.qr(inp.T.contiguous(), mode='reduced')
                keep = r.diagonal().abs() > 1e-5 * r.abs().max().clamp_min(1e-8)
                protected[param] = q[:, keep].contiguous()
        for hook in hooks:
            hook.remove()
    def project_grad(param, basis):
        if param.grad is not None and basis is not None:
            param.grad.sub_((param.grad @ basis) @ basis.T)
    start=log.restore(m,opt) if hasattr(log,'restore') else 0
    if start:
        saved=log.extra
        g.set_state(saved['g'])
        replay_rng.setstate(saved['replay'])
        reservoir_rng.setstate(saved['reservoir_rng'])
        reservoir,seen,old_tasks,switch_scores=saved['history']
        rx_store.copy_(saved['x'])
        ry_store.copy_(saved['y'])
        m.expanded,parent,maxdrift,leak,cosine,value_loss=saved['statistics']
        protected={dict(m.named_parameters())[name]:v.to(device) for name,v in saved['bases'].items()}
        px=protected.get(m.input.weight)
    for step in range(start,steps):
        stage = min(3, step // eval_step)
        task = schedule[stage]
        if step and step % eval_step == 0:
            switch_scores.append([accuracy(t) for t in range(4)])
            old_tasks.append(schedule[stage-1])
            if stage == 1:
                parent = accuracy(0)
                if expand:
                    with torch.no_grad():
                        before = m(tests[0][0])[0].clone()
                        if arm == 'dead_expand':
                            m.extra.weight.zero_()
                            m.extra.bias.zero_()
                        m.out.weight[:, m.width:].zero_()
                        m.value.weight[:, m.width:].zero_()
                        m.expanded = True
                        maxdrift = (m(tests[0][0])[0] - before).abs().max().item()
            protect()
        x, y = batch(task, 16, g)
        eligible = [i for i,t in enumerate(reservoir) if t != task]
        if replay and stage and eligible:
            # Independent reservoir RNG leaves the current-task stream matched.
            indices = replay_rng.choices(eligible, k=3)
            rx, ry = rx_store[indices], ry_store[indices]
        elif stage and os.environ.get('HEX_GREEN')=='1':
            # Match replay's three additional examples without exposing old tasks.
            rx,ry=batch(task,3,torch.Generator().manual_seed(seed*1000000+step))
        else:
            rx = ry = None
        opt.zero_grad()
        logits, v = m(x)
        ce = F.cross_entropy(logits, y)
        if rx is not None:
            ce = .85 * ce + .15 * F.cross_entropy(m(rx)[0], ry)
        vl = F.binary_cross_entropy_with_logits(v, (logits.detach().argmax(-1) == y).float())
        params = list(m.parameters())
        cg = torch.autograd.grad(ce, params, retain_graph=True, allow_unused=True)
        vg = torch.autograd.grad(vl, params, allow_unused=True)
        cc = sum((a*a).sum() for a in cg if a is not None)
        vv = sum((a*a).sum() for a in vg if a is not None)
        dot = sum((a*b).sum() for a,b in zip(cg,vg) if a is not None and b is not None)
        cosine = float(dot / (cc.sqrt()*vv.sqrt()+1e-12))
        # Phased value fitting projects its gradient off the task gradient.
        weight = .25 if (not phase or step >= steps // 2) else 0.
        coeff = dot / (cc + 1e-12) if phase else 0.
        for p,a,b in zip(params,cg,vg):
            if a is None and b is None:
                continue
            p.grad = (torch.zeros_like(p) if a is None else a.clone())
            if b is not None:
                p.grad.add_(weight * (b - coeff * (a if a is not None else torch.zeros_like(p))))
        if arm == 'pre_project' and stage and protected:
            for p in params:
                if p in protected:
                    project_grad(p, protected[p])
                elif p.grad is not None:
                    p.grad.zero_()
        before_params = [p.detach().clone() for p in params] if projected and stage else None
        opt.step()
        # Algorithm R over all observed examples, with fixed storage capacity.
        replacements = {}
        for j in range(16):
            seen += 1
            slot = len(reservoir) if len(reservoir) < 256 else reservoir_rng.randrange(seen)
            if slot < 256:
                if slot == len(reservoir):
                    reservoir.append(task)
                else:
                    reservoir[slot] = task
                replacements[slot] = j
        if replacements:
            slots, rows = list(replacements), list(replacements.values())
            rx_store[slots] = x[rows].detach()
            ry_store[slots] = y[rows]
        if projected and arm != 'pre_project' and stage and px is not None:
            old = dict(zip(params, before_params))
            with torch.no_grad():
                for p in params:
                    if p in protected:
                        basis = protected[p]
                        delta = p - old[p]
                        p.sub_((delta @ basis) @ basis.T)
                    else:
                        p.copy_(old[p])
        if px is not None and stage and before_params is not None:
            old = dict(zip(params, before_params))
            with torch.no_grad():
                leak = float(((m.input.weight-old[m.input.weight]) @ px).norm())
        value_loss = float(vl.detach())
        if step % max(1, steps // 16) == 0:
            log(step, task_accuracy=accuracy(task), task_value_loss=value_loss,
                gradient_cosine=cosine, applied_update_leak=leak)
        if hasattr(log,'checkpoint') and (step+1)%log.interval==0:
            log.checkpoint(step+1,m,opt,extra=dict(g=g.get_state(),replay=replay_rng.getstate(),
                reservoir_rng=reservoir_rng.getstate(),history=(reservoir,seen,old_tasks,switch_scores),
                x=rx_store,y=ry_store,statistics=(m.expanded,parent,maxdrift,leak,cosine,value_loss),
                bases={name:protected[p] for name,p in m.named_parameters() if p in protected}))
    scores = [accuracy(t) for t in range(4)]
    with torch.no_grad():
        logits, v = m(tests[0][0])
        value_quality = 1 - float(F.binary_cross_entropy_with_logits(v, (logits.argmax(-1)==tests[0][1]).float())) / math.log(2)
    metrics.update(primary=sum(scores)/4, task0=scores[0], task1=scores[1], task2=scores[2], task3=scores[3],
                   task0_retention=scores[0]/max(parent or 0.,1e-9),
                   parent_accuracy=parent if parent is not None else 0.,
                   expansion_drift=maxdrift, applied_update_leak=leak,
                   gradient_cosine=cosine, value_loss=value_loss, value_quality=value_quality)
    for j, row in enumerate(switch_scores):
        for t, value in enumerate(row):
            metrics[f'before_switch_{j+1}_task{t}'] = value
    cases = []
    with torch.no_grad():
        for t,(x,y) in enumerate(tests):
            pred = m(x)[0].argmax(-1)
            cases.extend(dict(id=f't{t}:{i}', score=float(a==b), prediction=int(a), target=int(b))
                         for i,(a,b) in enumerate(zip(pred.cpu(),y.cpu())))
    state = {k:v.detach().cpu() for k,v in m.state_dict().items()}
    state['_expanded'] = torch.tensor(m.expanded)
    return metrics, cases, state

class MemoryRead(nn.Module):
    def __init__(self, n=8, scale='S20', steps=1024, key_dim=32):
        super().__init__()
        width, self.blocks = _blocks(scale, steps)
        self.value_input = nn.Linear(n, width)
        self.key_input = nn.Linear(key_dim, width)
        self.read = nn.Linear(width, n, bias=False)
        self.log_gain = nn.Parameter(torch.tensor(2.))
        self.log_temp = nn.Parameter(torch.tensor(3.))

    def forward(self, x, keys=None):
        if keys is None:
            keys = x.new_zeros(*x.shape[:-1], self.key_input.in_features)
        squeeze = x.ndim == 2
        if squeeze:
            x, keys = x.unsqueeze(1), keys.unsqueeze(1)
        h = self.value_input(x) + self.key_input(keys)
        y = self.read(_encode(self.blocks, h)) * self.log_gain.exp().clamp(max=30)
        return y.squeeze(1) if squeeze else y


def episodic(arm, seed, steps, device, scale, log):
    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(seed + 209)
    torch.manual_seed(seed)
    d, n, pool = 32, 8, 96
    base = F.normalize(_rand(g, pool, d), dim=-1).to(device)
    # Half the keys have a close neighbor, allowing collateral erasure tests.
    base[1::2] = F.normalize(.85 * base[::2] + .35 * base[1::2], dim=-1)
    model = MemoryRead(n, scale, steps, d).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.01)
    def episode(length, gen, batch=16, mode=None):
        ids = torch.randint(pool, (batch,length), generator=gen).to(device)
        # Repeated overwrites and erasures, with identical random draws in every arm.
        vals = torch.randint(1,n,(batch,length), generator=gen).to(device)
        erase = torch.rand(batch,length, generator=gen).to(device) < .28
        vals = vals.masked_fill(erase, 0)
        qi = torch.randint(length, (batch,3), generator=gen).to(device)
        if mode == 'stack':
            # Guarantee d+1 distinct keys, even for an unlucky draw.
            ids[:,:d+1] = torch.rand(batch,pool,generator=gen).argsort(1)[:,:d+1].to(device)
            # Pop d+1 distinct keys in reverse last-write order.
            pos = torch.arange(length,device=device)
            eq = ids[:,:,None] == ids[:,None,:]
            latest = ~(eq & (pos[None,:] > pos[:,None])).any(-1)
            qi = torch.where(latest,pos,-1).topk(d+1,dim=1).indices
        if mode == 'erase':
            # A public pointer at the end points to one of seven reserved keys.
            # The target was written, then deleted or rewritten outside the recent window.
            ids = ids.remainder(pool-n-4) + n + 1
            links = torch.rand(batch,n-1,generator=gen).argsort(1)[:,:3].to(device)+1
            ids[:,:3] = links
            vals[:,:3] = 1
            ids[:,8:11] = links
            replacement = torch.randint(1,n,(batch,3),generator=gen).to(device)
            deleted = torch.rand(batch,3,generator=gen).to(device) < .5
            vals[:,8:11] = replacement.masked_fill(deleted,0)
            ids[:,-3:] = torch.arange(pool-3,pool,device=device)
            vals[:,-3:] = links
            qi = torch.arange(length-3,length,device=device).expand(batch,-1)
        qid = ids.gather(1, qi)
        pos = torch.arange(length,device=device)
        matches = qid[:,:,None] == ids[:,None,:]
        last = (matches * (pos+1)).amax(-1)-1
        target = vals.gather(1,last.clamp_min(0))
        if mode == "erase":
            target = torch.cat((target,vals[:,8:11]),dim=1)
        return ids, vals, qid, target
    def read(ids, vals, qid):
        b, t = ids.shape
        k = base[ids]
        q = base[qid]
        v = F.one_hot(vals,n).float()
        sim = q @ k.transpose(1,2)
        if arm in ('attention','recency'):
            if arm == 'recency':
                # Exact lookup in a bounded recent context.
                sim = (qid[:,:,None] == ids[:,None,:]).float() * 100
                sim = sim.masked_fill(torch.arange(t,device=device)[None,None,:] < t-32,-100)
            bias = torch.arange(t,device=device) * .08
            weights = (sim * model.log_temp.exp().clamp(max=100) + bias).softmax(-1)
            return weights @ v
        if arm == 'additive_sham':
            weights = sim.clamp_min(0)
            return (weights @ v) / weights.sum(-1,keepdim=True).clamp_min(1)
        # Compact form of sequential delta updates with unit-norm keys.
        gram = k @ k.transpose(1,2)
        tri = torch.tril(gram, diagonal=-1) + torch.eye(t,device=device)
        # CUDA triangular solve requires FP32 under FP16 autocast.
        coeff = torch.linalg.solve_triangular(tri.float(), v.float(), upper=False, unitriangular=True)
        out = sim @ coeff
        if arm == 'delta_sparse':
            # Sparse residual cache over latest unique keys. Rank measured on
            # the key matrix controls the cache allocation.
            rank = torch.linalg.matrix_rank(k.detach(), tol=1e-4)
            latest = torch.ones_like(ids,dtype=torch.bool)
            eq = ids[:,:,None] == ids[:,None,:]
            later = torch.arange(t,device=device)[None,:] > torch.arange(t,device=device)[:,None]
            latest = ~(eq & later).any(-1)
            residual = v - gram @ coeff
            priority = residual.detach().norm(dim=-1).masked_fill(~latest,-1)
            count = min(8,t)
            chosen = priority.topk(count,dim=1).indices
            ck = k.gather(1,chosen[:,:,None].expand(-1,-1,d))
            ci = ids.gather(1,chosen)
            cv = v.gather(1,chosen[:,:,None].expand(-1,-1,n))
            hit = qid[:,:,None] == ci[:,None,:]
            enabled = (rank >= d//2)[:,None,None]
            hit = hit & enabled
            out = torch.where(hit.any(-1,keepdim=True), hit.float() @ cv, out)
        return out
    def predict(prompts):
        x = torch.zeros(len(prompts),n,device=device)
        for i,s in enumerate(prompts):
            x[i,sum(s.encode('utf8')) % n] = 1
        with torch.no_grad():
            return model(x).amax(-1).cpu().tolist()
    if hasattr(log,'bind'):
        log.bind(model,predict)
    if str(device).startswith('cuda'):
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    cursor = log.restore(model,opt) if hasattr(log,'restore') else 0
    previous_ms=0.
    if cursor:
        g.set_state(log.extra['g'])
        previous_ms=log.extra['ms']
    for step in range(cursor,steps):
        ids, vals, q, y = episode(32,g)
        opt.zero_grad()
        logits = model(read(ids,vals,q), base[q])
        loss = F.cross_entropy(logits.reshape(-1,n),y.reshape(-1))
        loss.backward()
        opt.step()
        if step % max(1,steps//8) == 0:
            log(step, loss=float(loss.detach()))
        if hasattr(log,'checkpoint') and (step+1)%log.interval==0:
            log.checkpoint(step+1,model,opt,extra=dict(g=g.get_state(),ms=previous_ms+1000*(time.perf_counter()-start)))
    if str(device).startswith('cuda'):
        torch.cuda.synchronize(device)
    elapsed_ms = (previous_ms+(time.perf_counter() - start)*1000) / max(1, steps)
    eg = torch.Generator().manual_seed(seed+200000)
    cases = []
    scores = {}
    with torch.no_grad():
        for length in (64,128):
            for mode in ('stack','erase'):
                correct = []
                marginal = []
                for batch in range(8):
                    ids, vals, q, y = episode(length,eg,mode=mode)
                    pred = model(read(ids,vals,q), base[q]).argmax(-1)
                    if mode == "erase":
                        # Never supply the true pointer to the second lookup.
                        following = model(read(ids,vals,pred), base[pred]).argmax(-1)
                        pred = torch.cat((pred,following),dim=1)
                    ok = (pred == y).all(-1)
                    marginal.extend((pred == y).float().mean(-1).cpu().tolist())
                    correct.extend(ok.float().cpu().tolist())
                    for i in range(len(ok)):
                        cases.append(dict(id=f'{length}:{mode}:{batch}:{i}',score=float(ok[i]),
                                          prediction=pred[i].cpu().tolist(),target=y[i].cpu().tolist()))
                scores[f'{mode}_{length}'] = sum(correct)/len(correct)
                scores[f'{mode}_{length}_marginal'] = sum(marginal)/len(marginal)
    scores['primary'] = sum(scores[f'{mode}_{length}'] for mode in ('stack','erase') for length in (64,128))/4
    scores['training_ms_per_update'] = elapsed_ms
    # Separate matched timing pass, after the FP32 screen. CPU runs cannot
    # establish the T4 FP16 criterion. Preserve the trained model and RNG.
    if str(device).startswith('cuda'):
        screen_model = model
        model = copy.deepcopy(screen_model)
        timing_opt = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.01)
        scaler = torch.amp.GradScaler('cuda', init_scale=1024.)
        timing_gen = torch.Generator().manual_seed(seed + 700000)
        def timing_step():
            ids, vals, q, y = episode(32,timing_gen)
            timing_opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', dtype=torch.float16):
                logits = model(read(ids,vals,q), base[q])
                loss = F.cross_entropy(logits.float().reshape(-1,n),y.reshape(-1))
            scaler.scale(loss).backward()
            scaler.step(timing_opt)
            scaler.update()
        for _ in range(5):
            timing_step()
        torch.cuda.synchronize(device)
        tick = time.perf_counter()
        for _ in range(20):
            timing_step()
        torch.cuda.synchronize(device)
        scores['fp16_ms_per_update'] = (time.perf_counter()-tick)*1000/20
        scores['timing_warmup_updates'] = 5.
        scores['timing_measured_updates'] = 20.
        scores['timing_device_is_t4'] = float('T4' in torch.cuda.get_device_name(device).upper())
        scores['timing_peak_bytes'] = float(torch.cuda.max_memory_allocated(device))
        model = screen_model
    scores['cache_bytes_per_episode'] = float(8*(d+n)*4 if arm == 'delta_sparse' else 0)
    return scores,cases,{k:v.detach().cpu() for k,v in model.state_dict().items()}


def run(block, arm, seed, steps, device, scale, log):
    if block == 'E04':
        return continual(arm,seed,steps,device,scale,log)
    if block == 'E05':
        return episodic(arm,seed,steps,device,scale,log)
    raise ValueError(block)
