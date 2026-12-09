"""Acquire successive public response rules from an independently qualified observation decoder."""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from experiments.avendi_y8.retention import ContextDecoder, examples
from experiments.avendi_y8.donors import load_voi
from experiments.avendi_y8.campaign import write

ARMS = ('unrestricted','replay','freeze','adapter','grow','consolidate')


def jobs():
    return [dict(id=f'C-adapt-{arm}-{s}',arm=arm,seed=s) for s in (7,19,41) for arm in ARMS]


def grow(model):
    old = model.delta
    a,b = old[0],old[-1]
    w = a.out_features
    new = nn.Sequential(nn.Linear(a.in_features,w*2),nn.ReLU(),nn.Linear(w*2,b.out_features)).to(a.weight.device)
    with torch.no_grad():
        new[0].weight[:w].copy_(a.weight)
        new[0].bias[:w].copy_(a.bias)
        new[-1].weight[:,:w].copy_(b.weight)
        new[-1].weight[:,w:].zero_()
        new[-1].bias.copy_(b.bias)
    model.delta = new


def run(job,output:Path,device):
    output.mkdir(parents=True,exist_ok=True)
    seed,arm=job['seed'],job['arm']
    torch.manual_seed(seed)
    parent = load_voi(job['archive'],seed,device)
    model = ContextDecoder(parent.answer).to(device)
    def batch(ctx,n,key):
        return examples(ctx,n,torch.Generator().manual_seed(seed+key),device)
    panels = [batch(i,256,911005+i) for i in range(4)]
    def evaluate():
        with torch.no_grad():
            return [model(x,t).argmax(-1).cpu().tolist() for x,t,_ in panels]
    predictions = [evaluate()]
    labels = [b[-1].cpu().tolist() for b in panels]
    if sum(a==b for a,b in zip(predictions[0][0],labels[0]))/256 < .9:
        return dict(status='GATED',reason='independent baseline failed old task',predictions=predictions,labels=labels)
    if arm in ('freeze','adapter'):
        model.base.requires_grad_(False)
        if arm=='freeze':
            model.delta[0].requires_grad_(False)
    sizes = [sum(p.numel() for p in model.parameters())]
    anchors,diagonal={},{}
    for ep in (1,2,3):
        if arm=='grow':
            with torch.no_grad():
                before=model(panels[0][0],panels[0][1]).clone()
                grow(model)
                torch.testing.assert_close(model(panels[0][0],panels[0][1]),before,atol=1e-5,rtol=1e-5)
        opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=.003)
        for step in range(job.get('updates_per_episode',128)):
            x,t,y=batch(ep,32,430001+ep*500+step)
            if arm=='replay':
                old = step%ep
                bx,bt,by=batch(old,8,17001+old*32+(step%8))
                x[:8],t[:8],y[:8]=bx,bt,by
            loss=F.cross_entropy(model(x,t),y)
            if arm=='consolidate' and anchors:
                loss=loss+10*sum((diagonal[k]*(p-anchors[k]).square()).sum() for k,p in model.named_parameters())
            opt.zero_grad()
            loss.backward()
            opt.step()
        if arm=='consolidate':
            # Diagonal empirical Fisher from individually scored examples on training-only calibration data.
            x,t,y=batch(ep,32,71209+ep)
            diag={k:torch.zeros_like(p) for k,p in model.named_parameters()}
            for i in range(32):
                opt.zero_grad()
                F.cross_entropy(model(x[i:i+1],t[i:i+1]),y[i:i+1]).backward()
                for k,p in model.named_parameters():
                    diag[k]+=p.grad.detach().square()/32
            diagonal={k:v+diagonal.get(k,0.) for k,v in diag.items()}
            anchors={k:p.detach().clone() for k,p in model.named_parameters()}
        predictions.append(evaluate())
        sizes.append(sum(p.numel() for p in model.parameters()))
        torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),episode=ep,
                        diagonal=diagonal,anchors=anchors),output/'adapt.pt')
    accuracy=[[sum(a==b for a,b in zip(pred,labels[i]))/len(pred) for i,pred in enumerate(row)] for row in predictions]
    write(output/'predictions.json',dict(labels=labels,predictions=predictions))
    return dict(scope='post-observation learned decoder, four public contexts',accuracy=accuracy,
                backward_transfer=sum(accuracy[3][i]-accuracy[i][i] for i in range(3))/3,
                forward_transfer=sum(accuracy[i-1][i]-accuracy[0][i] for i in (1,2,3))/3,
                parameters=sizes,donor=parent.donor_provenance)
