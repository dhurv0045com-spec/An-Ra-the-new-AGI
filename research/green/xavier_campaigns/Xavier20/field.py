"""Bounded file execution lab. Operates only inside its own temporary directory."""
import csv, json, random, sys, tempfile
from pathlib import Path
import torch
from train20 import load_checkpoint
from model20 import actions

def read_flags(path):
    with path.open(newline="",encoding="utf-8") as f:
        return [int(row["active"]) for row in csv.DictReader(f)]

def write_flags(path, flags):
    with path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f)
        writer.writerow(["row_id","active"])
        writer.writerows(enumerate(flags))

def transform(path, mask):
    flags=read_flags(path)
    write_flags(path,[x^m for x,m in zip(flags,mask,strict=True)])

def scenario(tmp,seed,width):
    rng=random.Random(seed)
    def bits():return [rng.randrange(2) for _ in range(width)]
    masks=[bits() for _ in range(4)]
    demo=tmp/"demo.csv"
    work=tmp/"work.csv"
    request=tmp/"requested.csv"
    observations=[]
    for mask in masks:
        before=bits()
        write_flags(demo,before)
        transform(demo,mask)
        observations.append([before,read_flags(demo)])
    start=bits()
    write_flags(work,start)
    write_flags(request,start)
    for idx in rng.sample(range(4),3):
        transform(request,masks[idx])
    # Only the environment can apply a tool. No masks or solution indices go to the policy.
    def apply(index):transform(work,masks[index])
    return observations,work,request,apply


@torch.no_grad()
def task(net,tmp,seed,width):
    obs,work,request,apply=scenario(tmp,seed,width)
    # This head is pointwise. Widths beyond the training width require no resizing.
    def encode(bits):return 2*torch.tensor(bits,device="cuda",dtype=torch.float32)-1
    inferred=net.transition(encode(obs).transpose(1,2)).squeeze(-1)
    predicted=torch.where(inferred>0,1.,-1.)[None]
    goal=encode(read_flags(request))[None]
    trace=[]
    for _ in range(3):
        current=encode(read_flags(work))[None]
        valid,_=actions(predicted,current,goal)
        if not valid.any() or valid[0,4]:break
        action=int(valid[0].long().argmax())
        apply(action)
        trace.append(action)
        observed=encode(read_flags(work))[None]*current
        predicted[0,action]=observed[0]
    return dict(width=width,seed=seed,trace=trace,verified=work.read_bytes()==request.read_bytes())


def run(root):
    torch.set_num_threads(1)
    plan=json.loads((root/"plan.json").read_text())
    all_rows={}
    with tempfile.TemporaryDirectory() as td:
        for size,seed in plan["tasks"]:
            for arm in plan["arms"]:
                key=f"x20-{size}-{seed}/{arm}"
                model=load_checkpoint(root/(key+".pt"))
                rows=[task(model,Path(td),961000000+width*1000+i,width)
                      for width in (8,24,64) for i in range(32 if plan["mode"]=="full" else 4)]
                all_rows[key]=rows
                print("CSV flags",key,sum(r["verified"] for r in rows),"/",len(rows),flush=True)
                del model
    path=root.parent/("XAVIER20_"+plan["mode"].upper()+"_CSV_TASKS.json")
    tmp=path.with_suffix(".partial")
    tmp.write_text(json.dumps(all_rows),encoding="utf-8")
    tmp.replace(path)


if __name__=="__main__":run(Path(sys.argv[1]))
