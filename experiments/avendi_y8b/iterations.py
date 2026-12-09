"""Bounded development decisions. All selectors consume completed development outcomes."""
import math
from . import scaling


def jobs():
    rows=[]
    for seed in (7,19,41):
        for variant in ('midpoint','address_only','optimizer_only','interaction','neither'):
            rows.append(dict(id=f'S-decision-{variant}-{seed}',seed=seed,variant=variant,updates=512,
                             stage='I1_midpoint' if variant=='midpoint' else 'I5_factorial'))
    return rows


def required(row,ledger):
    if row['variant']=='midpoint':
        stages={'I1_ladder'}
    else:
        stages={'I1_ladder','I2_addressing','I3_optimization'}
    return [k for k,r in ledger.items() if r['worker']=='scaling' and r['stage'] in stages
            and r['seed']==7 and (r['stage']=='I1_ladder' or r['width']==3091)]


def resolve(row,ledger,evidence):
    records=[(ledger[k],evidence.json(k,'RESULT.json')) for k in required(row,ledger)]
    def score(pair):
        r,observed=pair
        return (observed['dev_metrics']['complete_family_accuracy'],-observed['elapsed_seconds'],r['id'])
    base=dict(id=row['id'],stage=row['stage'],split='dev',width=3091,seed=row['seed'],
              updates=512,families=128,dev_families=128,batch_size=16,treatment='reference',data_mode='fresh',objective='endpoint_loss')
    ladder=sorted((r['width'],v['dev_metrics']['complete_family_accuracy']) for r,v in records if r['stage']=='I1_ladder')
    if row['variant']=='midpoint':
        lo,hi=max(zip(ladder,ladder[1:]),key=lambda pair:pair[0][1]-pair[1][1])
        return dict(base,width=round(math.sqrt(lo[0]*hi[0]))),dict(bracket=[lo,hi])
    native=next(pair for pair in records if pair[0]['stage']=='I1_ladder' and pair[0]['width']==3091)
    addresses=[p for p in records if p[0]['stage']=='I2_addressing']+[native]
    rates={'lr_1e4':.0001,'lr_1e3':.001,'lr_3e3':.003,'lr_3e4':.0003,'lr_3e5':.00003}
    rateset=[p for p in records if p[0]['stage']=='I3_optimization' and p[0]['treatment'] in rates]+[native]
    a=max(addresses,key=score)[0]
    o=max(rateset,key=score)[0]
    if row['variant'] in ('address_only','interaction'):
        base['treatment']=a['treatment']
    if row['variant'] in ('optimizer_only','interaction'):
        base['lr']=rates.get(o['treatment'],.001)
    return base,dict(address=a['id'],learning_rate=o['id'],selected_on_seed=7,
                     reference_family_accuracy=score(native)[0])


def run(job,output,device):
    from .campaign import registry
    from .confirmation import Evidence
    from pathlib import Path
    from experiments.avendi_y8.campaign import write
    cfg,decision=resolve(job,registry(),Evidence(output.parents[1],Path(job['inputs'])))
    write(output/'decision.json',dict(config=cfg,decision=decision))
    result=scaling.run(cfg,output,device)
    return dict(result,resolved=cfg,selection=decision)
