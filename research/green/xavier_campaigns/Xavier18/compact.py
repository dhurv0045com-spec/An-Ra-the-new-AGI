"""A CPU or CUDA predictor for the Xavier 18 structured bit-world task."""
from pathlib import Path
import torch
from torch import nn
from neural18 import ContextModel
from belief18 import unpack,encode,prediction,choose

def open_model(file=None,device="cpu"):
    if file is None:file=Path(__file__).with_name("XAVIER18_COMPACT.pt")
    net=ContextModel(nn.Identity(),arm="features")
    net.project=nn.Identity()
    net.load_state_dict(torch.load(file,map_location="cpu",weights_only=True))
    return net.eval().to(device)

@torch.inference_mode()
def predict(model,history,recent,query,options=()):
    """Supply four earlier pairs and up to three recent pairs. These are integers 0 to 255."""
    if len(history)!=4 or len(recent)>3:raise ValueError("Expected 4 old and 0 to 3 recent pairs")
    if any(a.bit_count()!=b.bit_count() for a,b in history):raise ValueError("Invalid clean demonstration")
    if not all(isinstance(x,int) and 0<=x<=255 for x in [query,*options,*[j for p in list(history)+list(recent) for j in p]]):
        raise ValueError("Expected 8-bit integers")
    device=next(model.parameters()).device
    def bits(x):return 2*unpack(torch.tensor(x,device=device)).float()-1
    h=torch.zeros(1,13,20,device=device)
    for offset,examples in ((0,history),(10,recent)):
        for j,(a,b) in enumerate(examples,offset):
            h[0,j,:8]=bits(a)
            h[0,j,8:16]=bits(b)
            h[0,j,17]=1
    ev=encode(h)
    score=model(ev)
    p=prediction(ev,bits([[query]]),score)[0,0]
    q=sorted(set(options)-{query}-set(a for a,_ in list(history)+list(recent)))
    suggestion=None
    if q and len(recent)<3:
        ix=choose(prediction(ev,bits([q]),score),torch.zeros((1,len(q)),device=device,dtype=torch.bool))
        suggestion=q[int(ix)]
    return dict(best=int(p.argmax()),mass=float(p.max()),ask=suggestion,
                decision=int(p.argmax()) if float(p.max())>.8 else None)

if __name__=="__main__":
    torch.set_num_threads(1)
    net=open_model()
    past=[(1,1),(2,2),(4,4),(8,8)]
    now=[(85,170),(51,204),(15,240)]
    print(predict(net,past,now[:2],37,[15,17,19,21,23,25]))
    print(predict(net,past,now,37))
