"""Frozen, same-case interventions. Never consume a sealed or archived transfer panel."""
import zipfile
import torch
from .frozen import _donor, _score_panel, _paired_family
from experiments.avendi_y8.scale import _episode_batch
from experiments.avendi_y8.campaign import write


def jobs():
    return [dict(id=f'cross-{size}-{seed}',size=size,seed=seed)
            for seed in (7,19,41) for size in ('small','large')]


@torch.no_grad()
def run(job,output,device):
    seed=job['seed']
    with zipfile.ZipFile(job['archive']) as z:
        model, _, sha, _ = _donor(z,seed,job['size'],device)
    panel=_episode_batch(seed+879023,job.get('families',128),'dev')
    results={}
    baseline,_=_score_panel(model,panel,'native')
    write(output/'native.json',baseline)
    for mode in ('native_intervention','key_only','cosine','first_error_oracle','all_error_oracle'):
        rows,stats=_score_panel(model,panel,mode)
        write(output/(mode+'.json'),rows)
        results[mode]=dict(summary=stats,paired=_paired_family(baseline,rows))
        if mode=='native_intervention' and any(a['prediction']!=b['prediction'] for a,b in zip(baseline,rows)):
            raise ValueError('reference intervention failed native prediction parity')
    return dict(checkpoint=sha,development=results,scope='oracle interventions are diagnostics only')
