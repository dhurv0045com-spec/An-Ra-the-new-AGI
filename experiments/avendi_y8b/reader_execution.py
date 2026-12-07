"""Cross learned parsing with a frozen Y8 executor; report missing query and graph failures."""
import zipfile
from pathlib import Path
import torch
from experiments.avendi_y4.models import ENT_TO_IDX, IDX_TO_ENT
from experiments.avendi_y7.tasks import walk_functional_graph
from experiments.avendi_y8.campaign import write
from .confirmation import Evidence
from .frozen import _donor


def jobs():
    return [dict(id=f'R-integrated-{arm}-{seed}',seed=seed,arm=arm,parent=f'Y8B-R-{arm}-{seed}')
            for arm in ('original','relation_binding','compositional','context_parser') for seed in (7,19,41)]


def run(job,output,device):
    output=Path(output)
    ev=Evidence(output.parents[1],Path(job['inputs']))
    rows=ev.json(job['parent'],'predictions.json')
    with zipfile.ZipFile(job['archive']) as z:
        model,_,cp,_=_donor(z,job['seed'],'small',device)
    raw=[]
    with torch.no_grad():
        for offset in range(0,len(rows),32):
            cases=rows[offset:offset+32]
            for fork in ('00','01','10','11'):
                parsed=[r['forks'][fork] for r in cases]
                # Publicly infer a step budget from the predicted graph. An invalid parse remains a failure.
                eligible=[]
                for i,parse in enumerate(parsed):
                    q=parse['query']
                    if q not in ENT_TO_IDX or not parse['rows']:
                        continue
                    walk=walk_functional_graph(parse['rows'],q)
                    if walk['answer'] is not None and len(walk['path'])>1:
                        eligible.append((i,len(walk['path'])-1))
                guesses={}
                if eligible:
                    depths=[d for _,d in eligible]
                    n=len(eligible)
                    pred=model.forward_rollout([parsed[i]['rows'] for i,_ in eligible],
                        [parsed[i]['query'] for i,_ in eligible],model.memory.blank_state(n,torch.device(device)),
                        [0.]*n,[False]*n,max_steps=max(depths),halt_mode='never',depth_hint=depths,
                        collect_trajectory=False)['final_logits'].argmax(-1).tolist()
                    guesses={i:IDX_TO_ENT[idx] for (i,_),idx in zip(eligible,pred)}
                for i,r in enumerate(cases):
                    exact=sorted(map(tuple,r['expected_rows']))==sorted(map(tuple,parsed[i]['rows'])) and parsed[i]['query']==r['expected_query']
                    raw.append(dict(family=r['family'],case=r['case'],cell=r['cell'],fork=fork,parse_exact=exact,
                        expected=r['expected'],predicted=guesses.get(i),parsed_query=parsed[i]['query'],
                        parsed_rows=parsed[i]['rows']))
    write(output/'predictions.json',raw)
    return dict(checkpoint=cp,reader=job['parent'],scope='learned reader and frozen learned hops with public graph-derived depth',
                cases=len(rows),fully_learned_parse_correct=sum(r['expected']==r['predicted'] for r in raw if r['fork']=='00'))
