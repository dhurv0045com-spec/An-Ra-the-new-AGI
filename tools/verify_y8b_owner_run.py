"""Check private Y8B owner archives against the published results without modifying them."""
import json,zipfile,pathlib,collections,hashlib,statistics as st
import sys
if not __debug__: raise RuntimeError('verification requires assertions')
d=pathlib.Path(sys.argv[1]) if len(sys.argv)>1 else pathlib.Path.home()/'Downloads'
a,z,f=[zipfile.ZipFile(d/('AVENDI_Y8B_'+n+'.zip')) for n in ['RUN_ANALYSIS','RUN_EVIDENCE','FOUNDATION (1)']]
def j(k,z=z):return json.loads(z.read(k))
s=j('SESSION.json');c=j('confirmation/scores.json');plan=j('plan.json')
R={k:j('jobs/'+k+'/RESULT.json',a) for k in plan}
import io
out=pathlib.Path('Experiment Result/Avendi-V8-Y8B/owner-run')
expected_report=json.loads((out/'verified.json').read_text(encoding='utf8'))
assert len(plan)==465 and s['confirmation']=='SCORED' and s['mode']=='historical'
assert not any(s[k] for k in ('pending','failed','blocked','gated'))
assert set(c['records'])=={'confirm','transfer'} and len(c['selected'])==21
sha=lambda data:hashlib.sha256(data).hexdigest()
digest=lambda x:sha(json.dumps(x,sort_keys=True,separators=(',',':')).encode())
L=j('confirm.lock.json')
assert digest(plan)==s['identity']['protocol']==L['protocol_sha256']
assert set(plan)==set(s['local_completed'])==set(L['required_job_ids'])
assert L['status']=='UNLOCKED' and L['source_commit']==s['identity']['source']
checks={}
for arc in [a,z]:
 sums=dict(line.split('  ',1)[::-1] for line in arc.read('SHA256SUMS').decode().splitlines())
 assert len(set(arc.namelist()))==len(arc.namelist())
 for k,h in sums.items():
  with arc.open(k) as b:assert hashlib.file_digest(b,'sha256').hexdigest()==h,k
 checks[pathlib.Path(arc.filename).name]=len(sums)
print('CHECKED',checks)
pins=json.loads(pathlib.Path('experiments/avendi_y8b/historical.json').read_text())
for name in f.namelist():
 if name.startswith('subset-'):
  expected=pins[name[7:]]['members']
  with zipfile.ZipFile(io.BytesIO(f.read(name))) as inner:
   assert sorted(inner.namelist())==sorted(expected)
   for key,(size,h) in expected.items():
    assert len(inner.read(key))==size and sha(inner.read(key))==h
  checks[name]=len(expected)
print('donors',checks)
assert all(a.read(k)==z.read(k) for k in a.namelist() if k.endswith('.json') and k!='BUNDLE_MANIFEST.json')
absent=collections.Counter()
for k,row in plan.items():
 done=j('jobs/'+k+'/DONE.json')
 assert done['identity']==s['identity'] and done['config']==digest(row)
 for member,h in done['files'].items():
  path='jobs/'+k+'/'+member
  if path in sums:assert sums[path]==h
  else:absent[pathlib.Path(member).suffix]+=1
print('absent',absent)
def rescore(rows):
 groups=collections.defaultdict(dict)
 for x in rows:
  g=dict(x['live_rows']);t=x['query']
  for _ in range(x['depth']):t=g[t]
  assert t==x['gold'] and (t==x['prediction'])==x['correct']
  fam=groups[x['family_id']]
  assert x['case_id'] not in fam
  fam[x['case_id']]=t==x['prediction']
 assert len(groups)==128 and all(len(v)==8 for v in groups.values())
 return {k:all(v.values()) for k,v in groups.items()}
assert set(c['selected'])==set(L['metadata']['selected'])
panels={}
for split,records in c['records'].items():
 assert set(records)==set(c['selected'])
 for k,r in records.items():
  assert L['metadata']['checkpoints'][k]==R[k]['checkpoint_sha256']
  rows=j(f'confirmation/{k}-{split}.json')
  x=rescore(rows)
  assert x==r['outcomes'] and sum(x.values())==r['complete']
  panel=[(v['query'],sorted(v['live_rows']),v['gold']) for v in rows]
  assert panels.setdefault((split,r['seed']),panel)==panel
print('confirmed')
for k,v in R.items():
 if 'dev_metrics' in v:
  key='jobs/'+k+'/'+k+'.predictions.jsonl'
  x=rescore(json.loads(line) for line in z.read(key).splitlines())
  assert sum(x.values())/128==v['dev_metrics']['complete_family_accuracy']
print('dev checked')
cap=j('confirmation/capacity.json')
for seed,stats in cap['per_seed'].items():
 for w,label in [(96,'small'),(3091,'large')]:
  samples=[r for r in j('confirmation/capacity_predictions.json') if r['seed']==int(seed) and r['width']==w]
  assert len(samples)==128 and sum(x['predictions']==x['answers'] for x in samples)==stats[label]
report=dict(sha256={pathlib.Path(x.filename).name:sha(pathlib.Path(x.filename).read_bytes()) for x in [a,z,f]},checks=checks,omitted_from_evidence=absent,identity=s['identity'],capacity=cap,confirmation={split:{k:r['complete'] for k,r in v.items()} for split,v in c['records'].items()},development={k:round(r['dev_metrics']['complete_family_accuracy']*128) for k,r in R.items() if 'dev_metrics' in r})


controls={}
for t in ['Y8B-A-local','Y8B-A-intermediate','Y8B-A-counterfactual','Y8B-D-paired','Y8B-D-fresh']:
 rows=[j(f'jobs/{t}-{i}/predictions.json')['rows'] for i in [7,19,41]]
 def score(fn):
  total=0
  for panel in rows:
   assert len(panel)==512
   for start in range(0,512,4):
    family=panel[start:start+4]
    assert len({r['family'] for r in family})==1
    total+=all(fn(r)==r['expected'] for r in family)
  return total
 controls[t]=dict(model=score(lambda r:r['predicted']),f=score(lambda r:r['registers']['f']),initial_query_xor_f=score(lambda r:r['registers'][r['query']]^r['registers']['f']))
report['posthoc_program_controls']=controls
report['auxiliary']={}
for tag in ['C-memory','C-control-rollout_mlp','C-control-engineered','C-acquire','R-integrated-relation_binding','R-integrated-original','R-integrated-context_parser','R-integrated-compositional']:
 g=collections.defaultdict(list)
 for seed in [7,19,41]:
  for r in j(f'jobs/{tag}-{seed}/predictions.json'):
   if 'integrated'in tag:
    if r['fork']=='00':g[r['cell']].append(r['predicted']==r['expected'])
   elif 'control' in tag:g[r['fork']].append(r['correct'])
   elif 'memory'in tag:g[r['operation']].append(r['reference']==r['predicted'])
   else:g[r['arm']].append(r['reward'])
 report['auxiliary'][tag]={k:dict(n=len(v),mean=st.mean(v)) for k,v in g.items()}
assert report==expected_report, 'Archive results or hashes differ from the published record'
print('Verified 465 jobs, 186 development sets and 42 held-out sets against verified.json')
