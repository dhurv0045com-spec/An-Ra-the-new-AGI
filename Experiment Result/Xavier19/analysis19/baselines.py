"""Recreate input distributions from the local pinned generator. Do not execute uploaded files."""
import json,sys,itertools,hashlib,zipfile
from pathlib import Path
import torch
root=Path(__file__).parent.resolve()
import tempfile,subprocess
tmp=tempfile.TemporaryDirectory()
subprocess.run([sys.executable,str(root.parents[2]/"research/green/xavier_campaigns/prepare.py"),tmp.name,"--version","Xavier19"],check=True)
src=Path(tmp.name)/"Xavier19/runtime"
sys.path.insert(0,str(src))
from tasks19 import world,batch,DOMAINS
torch.set_num_threads(1)
h=hashlib.sha256()
for f in sorted(src.rglob("*.py"),key=lambda p:p.as_posix()):
    h.update(f.relative_to(src).as_posix().encode())
    h.update(f.read_text(encoding="utf-8-sig").encode())
with zipfile.ZipFile(root.parent/"XAVIER19_RESULTS.zip") as z:
    assert h.hexdigest()==json.loads(z.read('plan.json'))['source']
data={}
for k in DOMAINS:
    a,y=batch(k,770000000+DOMAINS.index(k),128,"cpu")
    data[k]=dict(depth=round(float(a[0,-1,44])*12) if k in ("graph","binding") else int(a[0,:,32].sum())-1 if k=="language" else round(float(a[0,-1,44])*4) if k=="tools" else None,valid_bits=int((y[0]>=0).sum()),evidence=float(a[0,:,32].sum()))
for name in ["regular","stress"]:
    if name=="regular":x,y=batch("tools",770000005,128,"cpu")
    else:x,y=world("tools",773001239,128,"cpu",True,depth=3,width=16)
    moves=x[:,:4,:8]*x[:,:4,16:24]
    target=x[:,-1,:8]*x[:,-1,16:24]
    successes=[];distinct=[]
    for aa in itertools.product(range(4),repeat=3):
        achieved=(moves[:,list(aa)].cumprod(1)==target[:,None]).all(-1).any(-1)|(target==1).all(-1)
        successes.append(achieved)
        if len(set(aa))==3:distinct.append(achieved)
    counts=torch.stack(successes)
    data["tools_"+name]=dict(label_counts=y.argmax(1).bincount(minlength=5).tolist(),always_zero=float((y.argmax(1)==0).float().mean()),random_distinct=float(torch.stack(distinct).float().mean()),random_three=float(counts.float().mean()),solvable=int(counts.any(0).sum()))
x,y=world("trust",773001241,128,"cpu",True,depth=3,width=16)
for n in [1,4,16]:
    ids=(x[:,16-n:16,:2]==x[:,16-n:16,16:17]).sum(1).argmax(1)
    data[f"trust_last{n}"]=float(((x[torch.arange(128),-1,ids]>0)==y[:,0].bool()).float().mean())
x,y=world("causal",773001237,128,"cpu",False,depth=3,width=16)
j=(x[:,10,0]!=x[:,10,16]).long()
data["single_intervention_lookup"]=float(((x[torch.arange(128),-1,j]>0)==y[:,0].bool()).float().mean())
print(data)
(root/"baselines.json").write_text(json.dumps(data,indent=2))
