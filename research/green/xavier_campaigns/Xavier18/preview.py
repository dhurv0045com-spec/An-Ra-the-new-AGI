# A mapping with a recent change. Only the observed input and output pairs are supplied.
history = [(1, 1), (2, 2), (4, 4), (8, 8)]
recent = [(85,170), (51,204), (15,240)]
query = 37
question_pool = [3,5,9,11,18,24,63,81]

import torch
sys.path.insert(0,str(source))
from campaign18 import load_xavier
from belief18 import encode, unpack, prediction, choose
from experiments.janus_unified.lessons import teach

@torch.inference_mode()
def preview(history, recent, query, question_pool):
    if len(history)!=4 or len(recent)>3:
        raise ValueError("Use four old pairs and up to three new pairs.")
    values=[v for p in history+recent for v in p]+[query]+question_pool
    if not all(isinstance(x,int) and 0<=x<256 for x in values):
        raise ValueError("Use integers between 0 and 255.")
    if any(a.bit_count()!=b.bit_count() for a,b in history):
        raise ValueError("Old pairs must be compatible with a bit permutation.")
    net=load_xavier(output/"XAVIER18.pt")
    def bits(v):
        return 2*unpack(torch.tensor(v,device="cuda")).float()-1
    h=torch.zeros(1,13,20,device="cuda")
    for i,(a,b) in enumerate(history):
        h[:,i,:8],h[:,i,8:16],h[:,i,17]=bits(a),bits(b),1
    for i,(a,b) in enumerate(recent):
        teach(h,i,bits(a),bits(b))
    e=encode(h)
    scores=net(e)
    p=prediction(e,bits([[query]]),scores)[0,0]
    prob,word=p.topk(3)
    print("Predictions",[(int(w),round(float(v),4)) for w,v in zip(word,prob)])
    print("Decision",int(word[0]) if prob[0]>.8 else "Uncertain")
    pool=sorted(set(question_pool)-{a for a,b in history+recent}-{query})
    if pool and len(recent)<3:
        answers=prediction(e,bits([pool]),scores)
        i=choose(answers,torch.zeros((1,len(pool)),dtype=torch.bool,device="cuda"))
        print("Next input to try",pool[int(i)])
preview(history,recent,query,question_pool)
