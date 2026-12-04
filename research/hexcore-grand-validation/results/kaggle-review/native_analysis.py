"""Recompute the native campaign tables from extracted, immutable result files."""
import argparse
import csv
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median


def read(path):
    return json.loads(path.read_bytes())


def table(out, name, rows):
    with (out/name).open("w", newline="",encoding="utf-8") as file:
        writer = csv.DictWriter(file,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def score(path):
    panels = defaultdict(dict)
    with path.open("rb") as rows:
        for row in rows:
            family, task, depth, world, case, renderer, _, _, target, pred = json.loads(row)
            panel = panels[family,task,depth]
            key = world,case,renderer
            assert key not in panel
            panel[key] = target,pred
    for (family,task,depth),panel in panels.items():
        labels=Counter(t for t,p in panel.values())
        preds=Counter(p for t,p in panel.values())
        pairs = {(w,c) for w,c,r in panel}
        assert len(panel)==2*len(pairs)
        agree=both=0
        for w,c in pairs:
            t,p=panel[w,c,0]
            u,q=panel[w,c,1]
            assert t==u
            both+=int(p==q==t)
            agree+=int(p==q)
        yield dict(job=path.parent.name,stage=path.stem,family=family,task=task,depth=depth,
                   rows=len(panel), worlds=len({w for w,c in pairs}),
                   accuracy=sum(t==p for t,p in panel.values())/len(panel),both=both/len(pairs),
                   renderer_agreement=agree/len(pairs),outcomes=len(labels),distinct_predictions=len(preds),
                   largest_prediction_share=max(preds.values())/len(panel),
                   oracle_constant_accuracy=max(labels.values())/len(panel))


def analyze(root,out):
    coverage=read(root/'coverage.json')
    endpoints=[]
    ledger=[]
    runs=[]
    for job,status in sorted(coverage.items()):
        folder=root/job
        receipt=read(folder/'receipt.json') if (folder/'receipt.json').exists() else {}
        admission=read(folder/'admission.json') if (folder/'admission.json').exists() else {}
        ledger.append(dict(job=job,coverage=status,receipt_status=receipt.get('status'),step=receipt.get('step'),
                           admission=admission.get('status'),estimated_seconds=admission.get('estimated_training_seconds')))
        if not (folder/'trajectory.json').exists():
            for path in folder.glob('*predictions.jsonl'):
                endpoints.extend(score(path))
            continue
        trajectory=read(folder/'trajectory.json')
        metrics=receipt.get('development_metrics') or {}
        for path in sorted(folder.glob('*predictions.jsonl')):
            for row in score(path):
                if path.name=='public_predictions.jsonl':
                    vals=metrics['endpoints'][f"{row['family']}/{row['task']}/{row['depth']}"]
                    assert abs(vals['accuracy']-row['accuracy'])<1e-10 and abs(vals['both']-row['both'])<1e-10
                endpoints.append(row)
        norm=[r['norm'] for r in trajectory if r['norm'] is not None]
        selected=(receipt.get('optimizer_probe') or {})
        runs.append(dict(job=job,updates=receipt['step'],attempted=len(trajectory),
                         skipped=sum(not r['applied'] for r in trajectory),
                         first_loss=trajectory[0]['loss'],last_loss=trajectory[-1]['loss'],
                         first_32_mean_loss=mean(r['loss'] for r in trajectory[:32]),
                         last_32_mean_loss=mean(r['loss'] for r in trajectory[-32:]),
                         summed_update_seconds=sum(r['seconds'] for r in trajectory),
                         median_preclip_norm=median(norm),max_preclip_norm=max(norm),
                         perplexity=metrics['perplexity'],primary_in_receipt=receipt['primary_score'],
                         retrieval=receipt['retrieval_score'],**{k:v for k,v in metrics.get('retention',{}).items()
                           if isinstance(v,(float,int))}))
    table(out,'campaign_ledger.csv',ledger)
    table(out,'native_endpoints.csv',endpoints)
    table(out,'training_health.csv',runs)
    cube={r['job'].split('-')[1]:r['both'] for r in endpoints if r['job'].startswith('F-') and
          r['task']=='composition' and r['depth']==32 and r['stage']=='public_predictions'}
    assert len(cube)==8
    factors=('mandatory_transport','twin_query','structural_init')
    effects=[]
    for order in (1,2,3):
        for selected in itertools.combinations(range(3),order):
            delta=sum(val*(-1)**sum(bits[i]=='0' for i in selected) for bits,val in cube.items())/(2**(3-order))
            effects.append(dict(contrast=' x '.join(factors[i] for i in selected), difference_pp=100*delta))
    table(out,'factorial.csv',effects)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    analyze(args.root,args.out)
