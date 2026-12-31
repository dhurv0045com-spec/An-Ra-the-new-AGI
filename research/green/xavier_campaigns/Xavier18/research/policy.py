from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"runtime"))
from fit18 import setup
from xavier17 import load_model
from neural18 import restore_model
from stream18 import *
from protocol18 import TRANSFER
from gates import save

@torch.inference_mode()
def test():
    setup(1801)
    base=load_model("../Xavier17/local-paired/REFERENCE_1701.pt")
    net=restore_model(base,torch.load('results/dev1/1801-shared/adapter.pt',map_location='cpu',weights_only=True)['state'],'cuda')
    out=stream_test(net,660000001,96)
    print("stream",[(k,round(v['correct']/v['n'],4)) for k,v in out['results'].items()])
    save('results/dev-stream.json',out)
    for rate in [15,30,0]:
        totals=defaultdict(list)
        for i,panel in enumerate(TRANSFER):
            t=trial(610100000+i,128,panel,rate,'cuda')
            for j in range(0,len(t.public),32):
                sub=t.subset(j,j+32)
                for r in [0.,.45,.75,.95]:
                    h,_=ask(sub,robust_query(net,r))
                    ev=encode(h)
                    p=prediction(ev,sub.query,net(ev))
                    totals[r].append(float((p.argmax(-1)==byte(sub.target)).float().mean()))
        print(rate,{k:round(sum(v)/len(v),4) for k,v in totals.items()})
test()
