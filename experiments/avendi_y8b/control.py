"""Adversarial stopping tests on independently restored Y7 structured executor."""
from pathlib import Path
import torch
from torch import nn
from experiments.avendi_y8 import controller
from experiments.avendi_y8.campaign import write
from experiments.avendi_y4.models import ENT_TO_IDX
from experiments.avendi_y8.diagnostics import restore


def jobs():
    return [dict(id=f'C-control-{arm}-{s}',seed=s,arm=arm)
            for s in (7,19,41) for arm in controller.ARMS+('engineered',)]


def run(job,output:Path,device):
    seed,arm=job['seed'],job['arm']
    canary=bool(job.get('canary'))
    output.mkdir(parents=True,exist_ok=True)
    anchors=None
    if arm!='engineered':
        anchors=controller.run(arm,seed,job['archive'],device,canary,output/'control.pt')
        n=8 if arm in ('rollout_mlp','rollout_confidence') else 5
        head=(nn.Sequential(nn.Linear(n,24),nn.ReLU(),nn.Linear(24,4)) if arm=='rollout_mlp'
              else nn.Linear(n,4)).to(device)
        head.load_state_dict(torch.load(output/'control.pt',map_location=device,weights_only=True))
    model,parent=restore(job['archive'],seed,'crossed',device)
    outcomes=[]
    with torch.no_grad():
        for i in range(2 if canary else 128):
            rows,path,term,mode=controller.make(seed+911111,i,'dev')
            for fork in ('natural','inject_wrong','identity'):
                history=set()
                x=path[0]
                tool=mode=='gap'
                trace=[]
                state=torch.nn.functional.one_hot(torch.tensor(ENT_TO_IDX[x],device=device),64).float()
                for step in range(12):
                    if step==1 and fork=='inject_wrong':
                        other=next(k for k in ENT_TO_IDX if k not in path)
                        state=torch.nn.functional.one_hot(torch.tensor(ENT_TO_IDX[other],device=device),64).float()
                    if fork=='identity':
                        state=state.clone()
                    feat,x=controller.features(state,rows,term,history,tool)
                    act=controller.label(rows,term,history,x,tool) if arm=='engineered' else int(
                        head(torch.tensor(feat[:n],device=device)).argmax())
                    trace.append([x,act])
                    if act!=0:
                        break
                    history.add(x)
                    if not rows:
                        break
                    src=torch.tensor([ENT_TO_IDX[k] for k,_ in rows],device=device)
                    dst=torch.tensor([ENT_TO_IDX[v] for _,v in rows],device=device)
                    state=model._step(state[None],nn.functional.one_hot(src,64)[None].float(),
                        nn.functional.one_hot(dst,64)[None].float(),torch.ones(1,len(rows),dtype=torch.bool,device=device))[0][0]
                expected=1 if mode=='terminal' else 2 if mode=='gap' else 3
                outcomes.append(dict(case=i,mode=mode,fork=fork,rows=rows,terminals=term,query=path[0],
                    expected=expected,expected_answer=path[-1] if mode=='terminal' else None,
                    chosen=act,answer=x if act==1 else None,trace=trace,correct=act==expected and (act!=1 or x==path[-1])))
    write(output/'predictions.json',outcomes)
    return dict(parent=parent,cases=len(outcomes),actions=controller.ACTIONS,
                scope='stopping and query selection under public evidence; no paid response simulated',
                historical_training_gradients=len(anchors['gradient_norms']) if anchors else 0)
