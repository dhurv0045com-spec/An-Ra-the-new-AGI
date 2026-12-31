from pathlib import Path
import numpy as np,json,csv
here=Path(__file__).resolve().parent
data=json.loads((here/'matched.json').read_text())
out=[]
methods=['rehearsal','focus','isolated','solver','shared','features']
for protocol in ['x17','x18']:
 for rate in [0,15,30]:
    for group in ['transfer','all','stay','switch','independent','rare','third','alternating']:
        if protocol=='x18' and group!='transfer':continue
        rows=[v['per_history'] for v in data if v['protocol']==protocol and v['rate']==rate and
             (group=='all' or group==v['panel'] or (group=='transfer' and v['panel'] in ['rare','third','alternating']))]
        def score(name):
            return np.mean([np.concatenate([row[key] for row in rows]) for key in rows[0] if name in key],axis=0)*12.5
        a={m:score(m) for m in methods}
        r=dict(dataset=protocol,noise=rate,group=group,**{m:float(a[m].mean()) for m in methods})
        for name in ['rehearsal','solver','features']:
            diff=a['shared']-a[name]
            boot=np.random.default_rng(137).choice(diff,(4096,len(diff))).mean(1)
            lo,hi=np.quantile(boot,[.025,.975])
            r[name+'_delta_pp']=float(diff.mean());r[name+'_lo']=float(lo);r[name+'_hi']=float(hi)
        out.append(r)
        if group=='transfer' or (rate==15 and group in ('stay','switch','independent','all')):
            print(protocol,rate,group,*[round(x,2) for x in list(r.values())[3:]])
with (here/'contrasts.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
