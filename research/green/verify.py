"""Independent standard-library audit of the GREEN ZIP pair. Never loads model code."""
from collections import Counter
from pathlib import Path
import argparse, hashlib, json, sys
from zipfile import ZipFile
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'magneto-validation'))
from verify_192 import check, digest, verify_stage, verify_handoff, verify_crossed


def terminal(seq):
    y=seq[0]
    for op in seq[1:]:
        y=((y+1)%6,(y+3)%6,5-y,(2*y+1)%6)[op]
    return y


def verify(full):
    with ZipFile(full) as early:
        modern=json.loads(early.read('STATUS.json'))['scope']==432
    plan=json.loads((HERE/('plan.json' if modern else 'green204.json')).read_bytes())
    nb=HERE.parents[1]/'notebooks'/('HEXCORE_MAGNETO.ipynb' if modern else 'HEXCORE_GREEN.ipynb')
    meta=json.loads(nb.read_bytes())['metadata']
    summary=full.with_name(full.name.replace('_FULL.zip','_SUMMARY.zip'))
    hashes={}
    for p in (full,summary):
        with p.open('rb') as f:
            hashes[p.name]=digest(f)
        check(hashes[p.name]==Path(str(p)+'.sha256').read_text().split()[0].lower(),str(p))
    with ZipFile(full) as z,ZipFile(summary) as brief:
        def read(n):
            return json.loads(z.read(n))
        for archive in (z,brief):
            check(len(archive.namelist())==len(set(archive.namelist())),'duplicate member')
        for name in ('REPORT.md','STATUS.json','coverage.json','stage2.json','paired_stage2.json',
                     'GAUNTLET_GPU_SCORECARD.md','GAUNTLET_GPU_SCORECARD.json','GREEN_REFERENCES.json',
                     'obligation_ledger.json','identity.json','development_plan.json','contrasts.json'):
            check(z.read(name)==brief.read(name),name)
        identity=read('identity.json')
        check(identity['source']==meta['planthir_source_commit'],'source pin')
        check(identity['revisions']==meta['green_revisions'],'upstream revisions')
        check(plan==read('development_plan.json') and identity['protocol']==plan['protocol_sha256'],'plan')
        status=read('STATUS.json')
        smoke=identity['smoke']
        check(smoke==(status['mode']=='SMOKE') and not status['scientifically_complete'],'mode')
        pending=set(status['pending'])
        jobs={j['job_id']:j for j in plan['jobs']}
        check(len(jobs)==plan["job_count"] and pending<=jobs.keys(),'pending')
        actual={p.split('/')[0] for p in z.namelist() if p.endswith('/result.json')}
        check(actual==jobs.keys()-pending and len(actual)==status['completed'],'inventory')
        if modern:
            for name in ('MAGNETO.md','MAGNETO.json','MAGNETO_SLICES.json'):
                check(z.read(name)==brief.read(name),name)
            claims=read('MAGNETO.json')['claims']
            check(len(claims)==23 and all(set(v['pending'])==set(v['jobs'])&pending for v in claims.values()),'claim coverage')
        external={}
        if 'STORAGE.json' in z.namelist():
            check(z.read('STORAGE.json')==brief.read('STORAGE.json'),'layout')
            external=read('STORAGE.json')['external_weights']
            if external:
                check(external=={j+'/weights.pt':'jobs/'+j+'/weights.pt' for j in actual},'external weight inventory')
        counts=Counter()
        parents={}
        rows=updates=0
        for jid in sorted(actual):
            j=jobs[jid]
            prefix=jid+'/'
            r=read(prefix+'result.json')
            check(r['job']==j and r['smoke']==smoke,jid)
            fixed=j['block_id'] in ('E06','E06-large') and j['architecture'] in ('price_rule','myopic')
            check(r['optimizer_updates']==(0 if fixed else 4 if smoke else j['updates']),jid+' updates')
            updates+=r['optimizer_updates']
            required={'weights.pt','curve.json','cases.json'}
            if not fixed:
                required.update(['gradient.json','stage0.json','stage1.json','diagnostics.json'])
                for stage in (0,1):
                    report=read(prefix+f'stage{stage}.json')
                    for v in verify_stage(report,stage,jid,True):
                        counts[stage,v['status']]+=1
            if jid=='X6-X6_graft-7':
                required.add('GAUNTLET_X6_HANDOFF.zip')
                verify_handoff(z.read(prefix+'GAUNTLET_X6_HANDOFF.zip'),jid,identity,r)
            check(required<=r['hashes'].keys(),jid+' receipts')
            for name,h in r['hashes'].items():
                key=prefix+name
                with ((full.parent/external[key]).open('rb') if key in external else z.open(key)) as f:
                    check(digest(f)==h,jid+name)
            cases=read(prefix+'cases.json')
            rows+=len(cases)
            check(bool(cases) and len({c['id'] for c in cases})==len(cases),jid+' cases')
            if j['block_id']=='Mx7':
                seed=j['init_seed']
                if seed not in parents:
                    with z.open(f'mx7-warm-{seed}.pt') as f:
                        parents[seed]=(digest(f),r['metrics']['warm_digest'])
                check(parents[seed]==(r['metrics']['warm_sha256'],r['metrics']['warm_digest']),jid+' warm parent')
                check(read('MAGNETO.json')['warm_parents'][str(seed)]==parents[seed][1],jid+' warm report')
            if j['block_id']=='acquire':
                verify_crossed(cases,r['metrics'],jid)
            if j['block_id'].startswith('M'):
                check(all(c['score']==int(c['prediction']==c['target']) for c in cases),jid+' native score')
                check(abs(r['metrics']['primary']-sum(c['score'] for c in cases)/len(cases))<1e-6,jid+' native mean')
                for c in cases:
                    if j['block_id'] in ('Mcore','Mscale','Mwide'):
                        table=[[1,0,2,3],[0,2,3,1],[0,1,0,1]]
                        for initial,goal in [('start','target'),('original','edited_target')]:
                            state=c[initial]
                            for op in c['program']:
                                state=table[(op-c['domain'])%3][state]
                            check(state==c[goal],jid+' operator replay')
                    if j['block_id']=='Malloc':
                        check(c['score']==int(abs(c['estimate']-c['expected'])<.25),jid+' tolerance')
                    if j['block_id']=='Mpolicy':
                        check(c['target']==int(c['quality']-c['base']>c['price']),jid+' buy decision')
            if j['block_id']=='G7':
                for c in cases:
                    check(c['target']==[terminal(c[k]) for k in ('tokens','edited')],jid+' oracle')
                    check(c['score']==(c['prediction']==c['target']),jid+' score')
        failures=[]
        paired=read('paired_stage2.json')
        for item in read('stage2.json')['reports']:
            check({v['test_id'] for v in item['verdicts']}=={'G01','G02','G03','G04'},'stage 2 inventory')
            for v in item['verdicts']:
                counts[2,v['status']]+=1
                if v['status']=='FAIL':
                    failures.append([item.get('jobs'),v['test_id'],v['reason']])
        coverage=read('coverage.json')
        for i in range(3):
            for k,n in coverage['counts'][f'stage{i}'].items():
                check(counts[i,k]==n,'coverage')
            check(not counts[i,'ADAPTER_ERROR'],'adapter error')
        check(len(read('contrasts.json'))==status['comparisons'],'contrasts')
        if not pending:
            check(status['comparisons']==plan['contrast_count'] and len(paired)==3*plan['contrast_count']-12,'scope')
        check(status['training_complete']==(not pending and not smoke),'training status')
        return dict(status=status,source=identity['source'],pins=identity['revisions'],devices=identity['devices'],
            case_rows=rows,optimizer_updates=updates,hashes=hashes,coverage=coverage['counts'],
            warnings=coverage['warnings'],stage2_failures=failures,notebook_bytes=nb.stat().st_size,
            notebook_sha256=hashlib.sha256(nb.read_bytes()).hexdigest())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('full',type=Path)
    parser.add_argument('--report',type=Path)
    args=parser.parse_args()
    text=json.dumps(verify(args.full),indent=2)
    print(text)
    if args.report:
        args.report.write_text(text+'\n',encoding='utf8')
