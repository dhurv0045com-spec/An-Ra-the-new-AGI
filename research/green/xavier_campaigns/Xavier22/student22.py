"""DIA-86 extension. Share learned messages across states instead of flattening state IDs."""
import torch
from torch import nn
from torch.nn import functional as F
from temporal21 import Direct,random_maps,propagate,corridor,train_direct
from train20 import atomic
from check20 import save


class MessagePolicy(Direct):
    """Permutation-equivariant recurrent policy. Training uses a planner, inference does not."""
    def __init__(self):
        nn.Module.__init__(self)
        self.update = nn.Sequential(nn.Linear(3,24),nn.SiLU(),nn.Linear(24,1))
        self.rounds = 28

    def forward(self,table,reward):
        present = table>=0
        r = (reward*present).float()
        rows = torch.arange(len(r),device=r.device)[:,None,None]
        hidden = torch.zeros_like(r[:,:,0])
        for _ in range(self.rounds):
            neighbor = hidden[rows,table.clamp_min(0)]*present
            edges = torch.stack((present.float(),r,neighbor),-1)
            score = self.update(edges).squeeze(-1)
            hidden = score.amax(-1)
        return score


def train(steps):
    torch.manual_seed(220086)
    model = MessagePolicy()
    opt = torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=.001)
    g = torch.Generator().manual_seed(210089)
    # Distill both long and short horizon decisions with a frozen teacher.
    # Sampling a single horizon per state avoids backpropagating through a search tree.
    for i in range(steps):
        edges,r = random_maps(g,64)
        if i%2:
            r = torch.where(r.bool(),torch.rand(r.shape,generator=g,dtype=r.dtype),r)
        horizon = 1+i%28
        values = propagate(edges,r,iterations=horizon-1).amax(-1) if horizon>1 else torch.zeros_like(r[:,:,0])
        present = edges>=0
        future = values[torch.arange(len(r))[:,None,None],edges.clamp_min(0)]*present
        seen = r*present
        target = torch.where(present,r+.90*future,.15).float()
        predictions = model.update(torch.stack((present,seen,future),-1).float()).squeeze(-1)
        loss = F.smooth_l1_loss(predictions,target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


def run(root,mode):
    torch.set_num_threads(1)
    steps = dict(smoke=20,pilot=180,full=600)[mode]
    model = train(steps)
    saved = torch.load(root/"temporal.pt",map_location="cpu",weights_only=True)
    baseline = Direct()
    baseline.load_state_dict(saved["direct"])
    atomic(root/"messages.pt",dict(weights=model.state_dict(),steps=steps))
    with torch.inference_mode():
        g = torch.Generator().manual_seed(220087)
        edges,r = random_maps(g,256)
        optimal = propagate(edges,r)
        def correct(net):
            actions = net(edges,r).argmax(-1)
            return int((optimal.gather(2,actions[:,:,None])[:,:,0]>=optimal.amax(-1)-1.e-7).sum())
        perm = torch.randperm(16,generator=g)
        inv = perm.argsort()
        changed = torch.where(edges>=0,inv[edges],-1)[:,perm]
        torch.testing.assert_close(model(edges,r)[:,perm],model(changed,r[:,perm]))
        # Unknown rewards must stay invisible even when the hidden simulator is changed.
        torch.testing.assert_close(model(edges,r),model(edges,r.masked_fill(edges<0,97)))
        rows = []
        for j in range(dict(smoke=3,pilot=12,full=128)[mode]):
            key = 228600+j
            rows.append(dict(seed=key,planner=corridor(key,None,True),
                feedforward=corridor(key,baseline,True),recurrent=corridor(key,model,True),
                frozen=corridor(key,model,False)))
        save(root/"messages.json",dict(rows=rows,n=optimal.shape[0]*16,steps=steps,
            parameters=sum(p.numel() for p in model.parameters()),permutation_check=True,
            hidden_reward_check=True,correct=correct(model),baseline=correct(baseline)))
