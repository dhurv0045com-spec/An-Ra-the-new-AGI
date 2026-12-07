"""One identical update from the same learned score operator at every width."""
from pathlib import Path
from zipfile import ZipFile
import hashlib
import torch
from experiments.avendi_y8.scale import _answer_loss,_episode_batch,_score
from .frozen import _donor
from .scaling import WIDTHS,_model,expand_frozen


def jobs():
    return [dict(id=f'S-drift-w{width}-{rule}-{seed}',width=width,seed=seed,stage='I6_drift',
                 rule=rule,updates=1) for width in WIDTHS for seed in (7,19,41)
            for rule in ('zero','native','width_aware')]


def matrix(model):
    emb=model.emb.weight[:64]
    return (model.q_proj(emb)@model.k_proj(emb).T)/model.width**.5


def run(job,output:Path,device):
    with ZipFile(job['archive']) as z:
        parent,_,ckpt,_=_donor(z,job['seed'],'small',device)
    w=job['width']
    model=parent if w==96 else _model(w,job['seed'],'reference').to(device)
    if w!=96:
        expand_frozen(parent,model)
    batch=_episode_batch(job['seed']+8713,2,'train')
    probe=_episode_batch(job['seed']+780019,job.get('families',128),'dev')
    def measure(m):
        rows,metrics=_score(m,probe,mode='frozen_start',arm='probe',seed=job['seed'],split='dev')
        return [r['prediction'] for r in rows],metrics
    with torch.no_grad():
        original=matrix(parent).detach()
        before=matrix(model).detach()
        torch.testing.assert_close(before,original,rtol=1e-5,atol=1e-4)
        prev,metrics=measure(model)
        if w!=96 and measure(parent)[0]!=prev:
            raise ValueError('expanded answers differ from parent before training')
    if job['rule']!='zero':
        groups=[dict(params=[p for n,p in model.named_parameters() if n.startswith(('q_proj','k_proj'))],
                     lr=.001*((96/w)**.5 if job['rule']=='width_aware' else 1.)),
                dict(params=[p for n,p in model.named_parameters() if not n.startswith(('q_proj','k_proj'))],lr=.001)]
        opt=torch.optim.AdamW(groups)
        opt.zero_grad()
        _answer_loss(model,batch).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
    with torch.no_grad():
        delta=matrix(model)-before
        pred,after=measure(model)
    return dict(parent_sha256=ckpt,width=w,rule=job['rule'],train_case_ids=[x['world_id'] for x in batch],
                logit_rms_change=float(delta.square().mean().sqrt()),max_logit_change=float(delta.abs().max()),
                changed_answers=sum(a!=b for a,b in zip(prev,pred)),development_before=metrics,development_after=after)
