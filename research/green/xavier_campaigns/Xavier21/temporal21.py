"""Neon DIA-86. Distill observed-transition plans, then remove the teacher."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from experiments.nova.temporal_world_model import eval_key_door_planning
from check20 import save
from train20 import atomic


def propagate(table, reward, student=None, iterations=28):
    if isinstance(student,Direct):
        return student(table,reward)
    # Unknown edges receive the same exploration bonus as the original planner.
    v = torch.zeros_like(reward[:,:,0])
    idx = torch.arange(len(table))[:,None,None]
    for _ in range(iterations):
        successor = v[idx,table.clamp_min(0)]
        if student is None:
            values = reward+.90*successor
        else:
            values = student(torch.stack((reward,successor),-1)).squeeze(-1)
        q = torch.where(table>=0,values,.15)
        v = q.amax(-1)
    return q


def random_maps(g,n):
    # Random independent maps can collapse many states and need not commute.
    table = torch.randint(16,(n,16,4),generator=g)
    table.masked_fill_(torch.rand(table.shape,generator=g)<.1,-1)
    reward = (torch.rand(table.shape,generator=g)<.04).double()
    return table,reward


def student_fit(mode):
    torch.manual_seed(210086)
    g = torch.Generator().manual_seed(210087)
    # Learn a shared local update, then unroll it over a new observed graph.
    model = nn.Linear(2,1).double()
    opt = torch.optim.Adam(model.parameters(),lr=.04)
    steps = dict(smoke=30,pilot=160,full=600)[mode]
    for _ in range(steps):
        edges,r = random_maps(g,32)
        trials = torch.rand((32,16),generator=g,dtype=torch.float64)*10
        s = trials[torch.arange(32)[:,None,None],edges.clamp_min(0)]
        x = torch.stack((r,s),-1)
        pred = model(x).squeeze(-1)
        target = r+.90*s
        loss = F.mse_loss(pred[edges>=0],target[edges>=0])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval(),steps


class Direct(nn.Module):
    """One feedforward call. No value iteration, future observations or oracle labels at use."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(16*4*18,128),nn.SiLU(),nn.Linear(128,64))

    def forward(self,table,reward):
        features = torch.cat((F.one_hot(table+1,17).float(),(reward*(table>=0)).float()[...,None]),3)
        return self.net(features.flatten(1)).view(-1,16,4)


def train_direct(steps):
    net = Direct()
    opt = torch.optim.AdamW(net.parameters(),lr=.003)
    g = torch.Generator().manual_seed(210089)
    for _ in range(steps):
        table,reward = random_maps(g,64)
        expert = propagate(table,reward)
        valid = expert>=expert.amax(-1,keepdim=True)-1.e-7
        logp = net(table,reward).log_softmax(-1)
        loss = -logp.masked_fill(~valid,-torch.inf).logsumexp(-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def corridor(seed,student,online):
    # Reproduce the random tape of BALAH 15441f4e. Only the simulator sees hidden positions.
    rng = np.random.default_rng(seed)
    key,door = map(int,rng.integers(0,8,2))
    while key==door:
        door = int(rng.integers(0,8))
    def env(state,a):
        p,h = divmod(state,2)
        if a==0:
            return max(0,p-1)*2+h,0.
        if a==1:
            return min(7,p+1)*2+h,0.
        if a==2 and p==key:
            return 2*p+1,.1*(1-h)
        return state,float(a==3 and p==door and h==1)
    table = torch.full((1,16,4),-1)
    reward = torch.zeros(1,16,4,dtype=torch.float64)
    tape = np.random.default_rng(seed*29+7)
    evidence = 0
    for _ in range(40):
        s = int(tape.integers(0,8))*2
        for _ in range(24):
            a = int(tape.integers(0,4))
            nxt,r = env(s,a)
            table[0,s,a],reward[0,s,a] = nxt,r
            evidence += 1
            s = nxt
            if r==1:
                break
    p = int(rng.integers(0,8))
    while p in (key,door):
        p = int(rng.integers(0,8))
    s = p*2
    trace = []
    q = propagate(table,reward,student)
    for _ in range(20):
        a = int(q[0,s].argmax())
        nxt,r = env(s,a)
        trace.append([s,a,nxt,r])
        if r==1:
            break
        if online and table[0,s,a]<0:
            table[0,s,a],reward[0,s,a] = nxt,r
            q = propagate(table,reward,student)
        s = nxt
    return dict(solved=r==1,trace=trace,evidence=evidence)


def run(root,mode):
    torch.set_num_threads(1)
    model,steps = student_fit(mode)
    direct = train_direct(steps)
    atomic(root/"temporal.pt",dict(direct=direct.state_dict(),state=model.state_dict(),steps=steps))
    with torch.no_grad():
        fresh = random_maps(torch.Generator().manual_seed(210088),256)
        teacher = propagate(*fresh)
        policy = propagate(*fresh,model).argmax(-1)
        success = teacher.gather(-1,policy[:,:,None])[:,:,0]>=teacher.amax(-1)-1.e-7
        act = direct(*fresh).argmax(-1)
        direct_ok = teacher.gather(-1,act[:,:,None])[:,:,0]>=teacher.amax(-1)-1.e-7
        rows = []
        for i in range(dict(smoke=3,pilot=12,full=128)[mode]):
            seed = 218600+i
            ref = eval_key_door_planning("latent_world_model_planner",seed)
            baseline = corridor(seed,None,True)
            if baseline["solved"]!=(ref["success_pct"]==100):
                raise ValueError("DIA-86 reproduction disagrees")
            rows.append(dict(seed=seed,planner=baseline,direct=corridor(seed,direct,True),student=corridor(seed,model,True),
                             frozen=corridor(seed,model,False)))
        save(root/"temporal.json",dict(rows=rows,parameters=sum(p.numel() for p in model.parameters()),
             steps=steps,random_state_actions=len(success.flatten()),optimal=int(success.sum()),direct_optimal=int(direct_ok.sum()),
             weights=model.weight.tolist(),bias=model.bias.tolist()))
