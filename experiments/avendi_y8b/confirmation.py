"""Lock once from complete development receipts and reproduce scores from public edges."""
from collections import Counter, defaultdict
from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import tempfile
import zipfile
import torch

from anra_v5.palantiri import ConfirmLock
from experiments.avendi_y8.campaign import read, sha, write
from experiments.avendi_y8.scale import _score
from experiments.avendi_y7.tasks import build_executor_episodes


def independent(rows, families):
    groups = defaultdict(dict)
    for row in rows:
        g = {}
        for a,b in row['live_rows']:
            if a in g and g[a]!=b:
                raise ValueError('ambiguous typed graph')
            g[a] = b
        target = row['query']
        for _ in range(row['depth']):
            target = g[target]
        if target!=row['gold']:
            raise ValueError('independent walk disagrees')
        family = groups[row['family_id']]
        if row['case_id'] in family:
            raise ValueError('duplicate sibling')
        family[row['case_id']] = target==row['prediction']
    if len(groups)!=families or any(len(g)!=8 for g in groups.values()):
        raise ValueError('incomplete family coverage')
    return {k:all(g.values()) for k,g in groups.items()}


class Evidence:
    def __init__(self,root,inputs):
        self.root = root
        self.shards = {}
        for path in inputs.rglob('AVENDI_Y8B_*_FULL.zip'):
            with zipfile.ZipFile(path) as z:
                for key in json.loads(z.read('SESSION.json'))['local_completed']:
                    self.shards[key]=path

    @contextmanager
    def member(self,key,name):
        local = self.root/'jobs'/key/name
        if local.is_file():
            with local.open('rb') as f:
                yield f
        else:
            with zipfile.ZipFile(self.shards[key]) as z, z.open(f'jobs/{key}/{name}') as f:
                yield f

    def json(self,key,name):
        with self.member(key,name) as f:
            return json.load(f)


def select(rows,receipts,ev):
    if set(rows)!=set(receipts):
        raise ValueError('confirmation requires complete preregistered development cohort')
    by_arm = defaultdict(list)
    for key,r in rows.items():
        if r['worker'] not in ('scaling','iterations') or r['stage'] in ('I1_compute','I1_midpoint'):
            continue
        result = ev.json(key,'RESULT.json')
        width = result['width']
        if width!=3091 and r.get('size')!='large':
            continue
        if r['worker']=='iterations':
            r=dict(r,treatment=r['variant'])
        scores = result['dev_metrics']
        arch = r['treatment'] if r['stage']=='I7_architecture' else 'categorical'
        from .architectures import ARMS
        arch = ARMS.get(r['treatment'],arch)
        name = (arch,r['stage'],r['treatment'])
        by_arm[name].append((key,r['seed'],scores['complete_family_accuracy'],receipts[key]['seconds']))
    winners = {}
    for name,entries in sorted(by_arm.items()):
        if sorted(x[1] for x in entries)!=[7,19,41]:
            continue
        utility = (sum(x[2] for x in entries),-sum(x[3] for x in entries))
        arch = name[0]
        if arch not in winners or utility>winners[arch][0]:
            winners[arch]=(utility,[x[0] for x in entries])
    if set(winners)!={'categorical','multihead','continuous','hybrid','transformer'}:
        raise ValueError('incomplete five-architecture selection')
    native = [k for k,r in rows.items() if r.get('stage')=='I1_ladder' and r['width'] in (96,3091)]
    return sorted(set(native+[k for _,keys in winners.values() for k in keys]))


def score_completed(rows,receipts,ident,root,inputs,device):
    from . import scaling
    ev = Evidence(root,inputs)
    selected = select(rows,receipts,ev)
    lock = ConfirmLock(root/'confirm.lock.json')
    from .capacity_gate import choose_tier,evaluate
    tier=choose_tier(rows,ev)
    meta = {'selected':selected,'capacity_tier':list(tier) if tier else None,'panels':'y8b-new-structured-v1','families':128,
            'checkpoints':{k:ev.json(k,'RESULT.json')['checkpoint_sha256'] for k in selected}}
    locked = lock.seal(sorted(rows),source_commit=ident['source'],protocol_sha256=ident['protocol'],metadata=meta)
    if locked['metadata']!=meta or not lock.unlock_if_ready(sorted(receipts))['unlocked']:
        raise ValueError('confirmation lock identity or coverage mismatch')
    folder = root/'confirmation'
    folder.mkdir(exist_ok=True)
    evaluate(tier,rows,ev,device,folder)
    paired = {}
    for key in selected:
        cfg = rows[key]
        result = ev.json(key,'RESULT.json')
        recipe=result.get('resolved',cfg)
        model = scaling._model(result['width'],cfg['seed'],recipe['treatment'],result.get('size','small')).to(device)
        with tempfile.TemporaryDirectory() as td:
            checkpoint = Path(td)/'weights.pt'
            with ev.member(key,key+'.pt') as src, checkpoint.open('wb') as dst:
                shutil.copyfileobj(src,dst)
            if sha(checkpoint)!=meta['checkpoints'][key]:
                raise ValueError('confirmation checkpoint identity mismatch')
            cp = torch.load(checkpoint,map_location=device,weights_only=True)
            model.load_state_dict(cp['model'])
        for split in ('confirm','transfer'):
            episodes = build_executor_episodes(cfg['seed']+8831001,128,split,complete_only=True)
            preds,_ = _score(model,episodes,mode='locked',arm=key,seed=cfg['seed'],split=split)
            fam = independent(preds,128)
            write(folder/(key+'-'+split+'.json'),preds)
            record = {'families':128,'complete':sum(fam.values()),'outcomes':fam,'seed':cfg['seed']}
            paired.setdefault(split,{})[key] = record
        del model
    from anra_v5.palantiri import bootstrap_paired_families, exact_mcnemar_test, holm_bonferroni_adjust
    contrasts = {}
    pvalues = {}
    for split,records in paired.items():
        for key,r in records.items():
            ref = next(k for k in records if rows[k]['stage']=='I1_ladder' and rows[k]['width']==3091 and rows[k]['seed']==r['seed'])
            a,b = records[ref]['outcomes'],r['outcomes']
            if a.keys()!=b.keys():
                raise ValueError('unpaired confirmation families')
            cells = Counter((a[k],b[k]) for k in a)
            label = split+'/'+key
            test = exact_mcnemar_test([a[k] for k in sorted(a)],[b[k] for k in sorted(a)])
            contrasts[label] = dict(cells={str(k):v for k,v in cells.items()},paired_test=test,
                                    interval=bootstrap_paired_families(a,b,resamples=4000))
            if key!=ref:
                pvalues[label]=test['p_value']
    write(folder/'scores.json',{'selected':selected,'records':paired,'paired_vs_native_large':contrasts,'holm':holm_bonferroni_adjust(pvalues)})
