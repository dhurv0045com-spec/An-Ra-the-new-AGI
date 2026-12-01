"""Matched development-only learning-rate selection for the optimizer contrast."""
import time
import torch
from torch.nn import functional as F
from learner import initialize, train_step, training_rows, collate
from public_machine import example

def choose_lr(job, device, cutoff):
    scores=[]
    for rate in (1e-4,3e-4,1e-3):
        if time.time()>=cutoff: raise TimeoutError("optimizer pilot cutoff")
        start=time.monotonic()
        model,opt,scaler=initialize(job,device,lr=rate)
        for step in range(32):
            if time.time()>=cutoff: raise TimeoutError("optimizer pilot cutoff")
            loss,ok,_=train_step(model,opt,scaler,training_rows(job,step),device,4)
            if not ok: break
        else:
            with torch.no_grad():
                batch=[example("register","dev",w,0,2,"composition") for w in range(16)]
                x,y=collate(batch,device)
                _,logits=model(x)
                val=float(F.cross_entropy(logits.float(),y))
            if torch.isfinite(torch.tensor(val)):
                scores.append({"rate":rate,"loss":val,"examples":512,"seconds":time.monotonic()-start})
        del model,opt,scaler
    if not scores: raise FloatingPointError("no finite optimizer pilot")
    matrix=torch.eye(4,device=device)*.9
    matrix+=torch.diag(torch.full((3,),2.,device=device),diagonal=1)
    return min(scores,key=lambda row:(row["loss"],row["rate"]))["rate"],{
        "pilots":scores,"criterion":"development answer cross entropy","non_normal_witness_16_step_norm":float(torch.linalg.matrix_norm(torch.linalg.matrix_power(matrix,16),2))}
