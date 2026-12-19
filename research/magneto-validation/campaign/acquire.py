"""Public clause acquisition. Every model receives the same serialized world."""
import hashlib
import sys
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'hexcore-grand-validation'))
from models import build_model, post_step

N, K = 6, 3


def worlds(seed, count, depth, test=False):
    # Reserve one parity of the permutation of the first map for development.
    g = torch.Generator().manual_seed(seed)
    tables = torch.rand(count,K,N,generator=g).argsort(-1)
    first = tables[:,0]
    odd = (first[:,:,None] > first[:,None,:]).triu(1).sum((1,2)) % 2
    swap = odd != int(test)
    first[swap,:2] = first[swap,:2].flip(1)
    start = torch.randint(N,(count,),generator=g)
    ops = torch.randint(K,(count,depth),generator=g)
    y = start
    rows = torch.arange(count)
    for op in ops.T:
        y = tables[rows,op,y]
    # A key token names (op, source), followed by a destination token.
    keys = torch.arange(N*K).expand(count,-1)
    clauses = torch.stack((keys+1, tables.flatten(1)+32),-1)
    order = torch.rand(count,K*N,generator=g).argsort(-1)
    def render(index):
        return torch.cat((clauses[rows[:,None],index].flatten(1),start[:,None]+32,ops+48),1)
    return render(order), render(order.flip(1)), y


def oracle(x):
    keys = x[:,:2*K*N:2]-1
    values = x[:,1:2*K*N:2]-32
    if not torch.equal(keys.sort(1).values, torch.arange(K*N).expand_as(keys)):
        raise ValueError('Ambiguous or incomplete key list')
    table = torch.empty_like(keys).scatter(1,keys,values)
    y = x[:,2*K*N]-32
    for op in x[:,2*K*N+1:].T-48:
        y = table[torch.arange(len(x)),op*N+y]
    return y


def crossed(model,a,device):
    """Cross start state with a changed first hop on the same held-out world."""
    x=a.clone()
    x[:,-2:]=torch.tensor([49,50])
    variants=[]
    for rewire in (False,True):
        for query in (False,True):
            w=x.clone()
            if query:
                w[:,-3]=32+(w[:,-3]-31)%N
            if rewire:
                keys=w[:,:2*K*N:2]-1
                v=w[:,1:2*K*N:2]
                mask=keys//N==1
                table=torch.empty_like(keys).scatter(1,keys,v)
                v[mask]=table.gather(1,N+(keys+2)%N)[mask]
            variants.append(w)
    targets=torch.stack([oracle(w) for w in variants],1)
    assert (targets.sort(1).values.diff(dim=1)>0).all()
    logits=torch.cat([model(w.to(device)).cpu() for w in torch.cat(variants).split(32)])
    if not logits.isfinite().all():
        raise ValueError('nonfinite crossed output')
    pred=logits.argmax(1).reshape(4,-1).T
    copy=torch.stack([w[:,2*K*N-1]-32 for w in variants],1)
    return [dict(target=t.tolist(),prediction=p.tolist(),last_row=c.tolist(),
                 joint=int(t.equal(p)),copy_joint=int(t.equal(c)))
            for t,p,c in zip(targets,pred,copy)]


class Executor(nn.Module):
    def __init__(self,arm,scale):
        super().__init__()
        self.arm = arm
        self.base = build_model('rope' if arm in ('tied_executor','shuffled_witness','bypass_only') else arm,scale)
        self.key = nn.Embedding(K*N,32)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self,x,off=False):
        if hasattr(self.base,'disable_state_transport'):
            self.base.disable_state_transport = off
        logits = self.base(x)[1][:,:N]
        if self.arm not in ('tied_executor','shuffled_witness') or off:
            return logits
        key = x[:,:K*N*2:2]-1
        val = x[:,1:K*N*2:2]-32
        if self.arm == 'shuffled_witness':
            val = val.roll(1,1)
        weights = (self.key.weight @ self.key(key).transpose(1,2) / 5.66).softmax(-1)
        table = (weights @ F.one_hot(val,N).float()).reshape(-1,K,N,N)
        state = F.one_hot(x[:,2*K*N]-32,N).float()
        ops = x[:,2*K*N+1:]-48
        rows = torch.arange(len(x),device=x.device)
        transition = table[rows[:,None],ops]
        # Associative reduction, with the same learned table at every step.
        while transition.shape[1]>1:
            transition = transition[:,::2] @ transition[:,1::2]
        final = (state[:,None] @ transition[:,0]).squeeze(1)
        return logits + self.gate * 10 * final.clamp_min(1e-7).log()


def run(block,arm,seed,steps,device,scale,log):
    model = Executor(arm,scale).to(device)
    opt = torch.optim.AdamW(model.parameters(),lr=.001)
    def predict(prompts):
        seeds = [int.from_bytes(hashlib.sha256(p.encode()).digest()[:4],'big') for p in prompts]
        x = torch.cat([worlds(s,1,2)[0] for s in seeds])
        return model(x.to(device)).argmax(-1).float().tolist()
    # Fixed, public training-only batch for objective and accumulation probes.
    a,b,y = worlds(seed*100000+1,16,2)
    probe_x = torch.cat((a[:8],b[8:])).to(device)
    probe_y = y.to(device)
    def loss_fn(w):
        logits = model(probe_x).detach().double()
        bias = F.pad(w, (0, N-w.numel()))
        return F.cross_entropy(logits+bias, probe_y)
    def weighted_loss_fn(weights):
        logits = model(probe_x[:4])
        losses = F.cross_entropy(logits, probe_y[:4], reduction='none')
        return (losses * torch.tensor(weights, device=device)).mean()
    def train_step_fn(mode):
        model.zero_grad(set_to_none=True)
        if mode == 'full':
            F.cross_entropy(model(probe_x), probe_y).backward()
        elif mode == 'micro':
            for xx, yy in zip(probe_x.chunk(2), probe_y.chunk(2)):
                (F.cross_entropy(model(xx), yy, reduction='sum') / len(probe_y)).backward()
        else:
            raise ValueError(mode)
        result = torch.cat([p.grad.detach().reshape(-1) if p.grad is not None
                            else torch.zeros_like(p).reshape(-1) for p in model.parameters()])
        model.zero_grad(set_to_none=True)
        return result
    log.bind(model,predict, dataset=None, loss_fn=loss_fn,
             weighted_loss_fn=weighted_loss_fn, train_step_fn=train_step_fn)
    start = log.restore(model,opt) if hasattr(log,'restore') else 0
    for t in range(start,steps):
        a,b,y = worlds(seed*100000+t,16,(1,2,4,8)[t%4])
        x = torch.cat((a[:8],b[8:])).to(device)
        loss = F.cross_entropy(model(x),y.to(device))
        opt.zero_grad()
        loss.backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        post_step(model)
        if t%128==0 or t==steps-1:
            log(t+1,loss=loss.item(),grad=float(norm),gate=model.gate.item())
        if hasattr(log,'checkpoint'):
            log.checkpoint(t+1,model,opt)
    cases,metrics = [],{}
    model.eval()
    with torch.no_grad():
        for depth in (1,2,16,32):
            a,b,y = worlds(seed*100000+50000+depth,8 if steps<8 else 128,depth,True)
            assert torch.equal(oracle(a),y) and torch.equal(oracle(b),y)
            logits = []
            for off in (False,True):
                z = torch.cat([model(x.to(device),off).cpu() for x in torch.cat((a,b)).split(32)])
                if not torch.isfinite(z).all():
                    raise ValueError('nonfinite acquisition output')
                logits.append(z.reshape(2,len(y),N))
            pred,disabled = [z.argmax(-1) for z in logits]
            hit = pred.eq(y).all(0)
            metrics[f'd{depth}'] = hit.float().mean().item()
            metrics[f'off_d{depth}'] = disabled.eq(y).all(0).float().mean().item()
            metrics[f'flip_d{depth}'] = (pred!=disabled).float().mean().item()
            for i in range(len(y)):
                cases.append(dict(id=f'{depth}-{i}',score=int(hit[i]),target=int(y[i]),
                                  predictions=pred[:,i].tolist(),off=disabled[:,i].tolist(),
                                  prompt=a[i].tolist(),twin=b[i].tolist()))
            if depth==2:
                tests=crossed(model,a,device)
                for case,test in zip(cases[-len(y):],tests,strict=True):
                    case['crossed']=test
                for field in ('joint','copy_joint'):
                    metrics['crossed_'+field]=sum(t[field] for t in tests)/len(tests)
    metrics['primary'] = sum(c['score'] for c in cases)/len(cases)
    return metrics,cases,model.state_dict()
