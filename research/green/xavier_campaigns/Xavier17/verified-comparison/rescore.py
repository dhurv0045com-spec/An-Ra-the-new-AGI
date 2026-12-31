from pathlib import Path
import json,sys,torch
here=Path(__file__).resolve().parent
v18=here.parents[1]/"Xavier18"
sys.path.insert(0,str(v18/"runtime"))
from fit18 import setup
from protocol18 import PANELS,trial,ask,byte
from belief18 import encode,prediction
from xavier17 import load_model
from neural18 import restore_model
from worker import fingerprint
from campaign18 import load_xavier
from gates import save
setup(1801)
ref=here.parent/"full-local"/"XAVIER17_full"
base=v18/"results"/"main"
@torch.inference_mode()
def run():
    models={}
    for f in sorted(ref.glob("*/final.json")):
        model=load_model(f.parent/"xavier17.pt")
        assert fingerprint(model)==json.loads(f.read_text())["weights"]
        models[f.parent.name]=model
    assert len(models)==9
    core=load_xavier(base/"XAVIER18.pt")
    learners={}
    for arm in ("shared","features"):
        for seed in [1801,1811,1823]:
            data=torch.load(base/f"{seed}-{arm}"/"adapter.pt",weights_only=True,map_location="cpu")
            m=restore_model(core.base,data["state"],"cuda")
            assert fingerprint(m)==json.loads((base/f"{seed}-{arm}"/"fit.json").read_text())["weight_digest"]
            learners[f"{arm}-{seed}"]=m
    receipts=[]
    for protocol,n,start in [("x17",128,820000000+31817*100),("x18",256,721007000)]:
        for i,panel in enumerate(PANELS if protocol=="x17" else PANELS[:3]):
            for rate in [0,15,30]:
                t=trial(start+i,n,panel,rate,"cuda")
                h,questions=ask(t)
                assert torch.equal(questions,torch.arange(3,device="cuda").expand(n,3))
                counts={}
                for key,model in models.items():
                    hits=byte(model(h,t.query)[0]>.5)==byte(t.target)
                    if protocol=="x17":
                        saved=json.loads((ref/key/"final.json").read_text())["native"][panel][str(rate)]
                        assert hits.sum().item()==saved["correct"] and hits[:,0].tolist()==saved["first"]
                    counts[key]=hits.sum(1).tolist()
                if protocol=="x17":
                    for j in range(0,n,32):
                        ev=encode(h[j:j+32])
                        for key,m in [("solver",None),*learners.items()]:
                            p=prediction(ev,t.query[j:j+32],m(ev) if m else None)
                            hit=p.argmax(-1)==byte(t.target[j:j+32])
                            counts.setdefault(key,[]).extend(hit.sum(1).tolist())
                else:
                    row=next(r for r in old if r["panel"]==panel and r["rate"]==rate)
                    for k in ["context",*learners]:
                        counts["solver" if k=="context" else k]=row["results"][k+"/fixed"]["hits"]
                receipts.append(dict(protocol=protocol,panel=panel,rate=rate,seed=start+i,per_history=counts))
            print(protocol,panel,flush=True)
    save(here/"matched.json",receipts)
old=json.loads((base/"trials.json").read_text())
run()
