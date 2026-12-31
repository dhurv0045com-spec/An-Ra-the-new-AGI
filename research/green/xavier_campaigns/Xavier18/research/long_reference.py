from pathlib import Path
import sys,json
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"runtime"))
from fit18 import setup
from worker import fingerprint
from xavier17 import load_model
from protocol18 import TRANSFER,trial,ask,byte
from gates import save

@torch.inference_mode()
def run():
    setup(1801)
    root=Path("../Xavier17/full-local/XAVIER17_full")
    output={}
    for f in sorted(root.glob("*/final.json")):
        data=json.loads(f.read_text(encoding="utf8"))
        model=load_model(f.parent/"xavier17.pt")
        if fingerprint(model)!=data["weights"]:raise ValueError("Invalid checkpoint")
        if data["cfg"]["regime"]=="isolated":
            del model.text_transfer
            if fingerprint(model)!=data["boundary"]:raise ValueError("Boundary mismatch")
        stats={}
        for rate in [0,15,30]:
            hits=[]
            for i,kind in enumerate(TRANSFER):
                t=trial(721007000+i,256,kind,rate,"cuda")
                h,_=ask(t)
                predicted=byte(model(h,t.query)[0]>.5)
                hits+=(predicted==byte(t.target)).sum(1).tolist()
            stats[str(rate)]=dict(n=len(hits)*8,correct=sum(hits),per_history=hits)
        output[f.parent.name]=dict(metrics=stats,source=data["cfg"]["source"],steps=data["cfg"]["steps"])
        print(f.parent.name,[round(100*r["correct"]/r["n"],2) for r in stats.values()])
    save("results/long_reference.json",output)
run()
