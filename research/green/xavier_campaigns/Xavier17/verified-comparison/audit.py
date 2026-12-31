from pathlib import Path
from statistics import mean
import json,zipfile,hashlib,csv
from collections import defaultdict
root=Path(__file__).resolve().parent
def writecsv(name,rows):
    with (root/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
arms=['rehearsal','focus','isolated']
stats=[];provenance={};panels=['rare','third','alternating','stay','switch','independent']
patterns={}
for label,path in [('T4',root.parents[1]/'XAVIER17_RESULTS.zip'),('4050',root.parent/'full-local'/'XAVIER17_full'/'XAVIER17_RESULTS.zip')]:
    z=zipfile.ZipFile(path)
    assert not z.testzip() and len(set(z.namelist()))==len(z.namelist())
    get=lambda k:json.loads(z.read(k+'.json'))
    plan=get('PLAN');summary=get('SUMMARY')
    assert plan['mode']=='full' and plan['steps']==16384 and plan['arms']==arms and len(summary['runs'])==9
    assert all(get('calibration/'+k)['passed'] for k in ['selfcheck','ivil','v4'])
    assert get('stage2/stage2')['counts']==summary['stage2']
    provenance[label]=dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),plan=plan,stage2=summary['stage2'],members=len(z.namelist()))
    for seed in plan['seeds']:
        common=None
        for arm in arms:
            p=f'x17-{seed}-{arm}/'
            b,f=get(p+'boundary'),get(p+'final')
            cfg=f['cfg']
            assert cfg['source']==plan['source'] and cfg['seed']==seed and cfg['regime']==arm and cfg['steps']==plan['steps']
            assert get(p+'replay')['exact'] and get(p+'causal')['passed'] and f['cold_reload']
            curve=[json.loads(row) for row in z.read(p+'curve.jsonl').splitlines() if row.strip()]
            assert [x['step'] for x in curve]==[1]+list(range(128,16385,128))
            for stage,expected in [('stage0',9),('before',4),('after',4)]:
                c=get(p+stage+'/GAUNTLET_GPU_SCORECARD')['counts']
                assert c['PASS']==expected and not c['FAIL'] and not c['ADAPTER_ERROR']
            assert f['boundary']==b['weights']
            if common is None:common=b
            assert b==common
            rec=next(r for r in summary['runs'] if r['seed']==seed and r['arm']==arm)
            assert rec['logic']==f['groups']['logic'] and rec['text']==f['groups']['text']
            result=dict(device=label,seed=seed,strategy=arm)
            for key,obj in [('before',b),('after',f)]:
                assert len(set(r['case'] for r in obj['rows']))==448
                for r in obj['rows']:
                    for method,expr in r['chosen'].items():assert (expr==r['target'])==r['hit'][method]
                    assert len(set(r['questions']))==3
                    signature=(r['target'],r['errors'],r['questions'],r['family'])
                    assert signature==patterns.setdefault(r['case'],signature)
                for group,s in obj['groups'].items():
                    rows=[r for r in obj['rows'] if group in [r['family'],r['domain']]]
                    assert s['n']==len(rows)
                    for method in rows[0]['hit']:assert s[method]==sum(r['hit'][method] for r in rows)
                    result[group+'_'+key]=s['neural']
                for rate in ['0','15','30']:
                    native=obj['native']
                    assert all(native[k][rate]['n']==1024 for k in panels)
                    total=sum(native[k][rate]['correct'] for k in panels)/6144
                    assert obj['native_exact'][rate]==total
                    result[f'all{rate}_{key}']=100*total
                    result[f'transfer{rate}_{key}']=100*sum(native[k][rate]['correct'] for k in panels[:3])/3072
                    for k in panels:result[f'{k}{rate}_{key}']=100*native[k][rate]['correct']/1024
            assert [r['case'] for r in b['rows']]==[r['case'] for r in f['rows']]
            lost=[]
            for d in ['logic','text']:
                pairs=[(a,c) for a,c in zip(b['rows'],f['rows']) if a['domain']==d]
                l=[a['case'] for a,c in pairs if a['hit']['neural'] and not c['hit']['neural']]
                lost+=l
                result[d+'_lost']=len(l)
                result[d+'_gained']=sum(not a['hit']['neural'] and c['hit']['neural'] for a,c in pairs)
                for m in ['committee','random','no_history','no_syntax','bounded','narrow','top32','top8','accepted','verified']:
                    result[d+'_'+m]=f['groups'][d][m]
                if arm=='isolated' and d=='logic':assert all(a==c for a,c in pairs) and b['native']==f['native']
            assert sorted(lost)==sorted(f['lost'])
            result['seconds']=f['seconds'];result['gpu']=f['gpu'];result['parameters']=f['parameters']
            stats.append(result)
assert provenance['T4']['plan']==provenance['4050']['plan']
writecsv('runs.csv',stats)
(root/'audit.json').write_text(json.dumps(provenance,indent=2))
avgs=[]
for device in ['T4','4050']:
    for arm in arms:
        a=[r for r in stats if r['device']==device and r['strategy']==arm]
        row=dict(device=device,strategy=arm,**{k:round(mean(x[k] for x in a),4) for k in a[0] if k not in ['device','strategy','gpu','seed']})
        avgs.append(row)
        print(device,arm,*[round(row[k],2) for k in 'logic_before logic_after logic_lost logic_gained text_before text_after text_lost all15_before all15_after transfer15_before transfer15_after transfer0_after transfer30_after switch15_after'.split()])
writecsv('averages.csv',avgs)
