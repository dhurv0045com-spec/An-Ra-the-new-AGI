"""X7B P-Ref+ warm-parent quartet with a CDCE output graft."""
import random
import os
import tempfile
import hashlib
import torch
from torch import nn
from torch.nn import functional as F
from anra.core.hexcore_state import LatentInternalizedCDCE
from x6vend.experiments.x7b.models import build_x7b_model
from x6vend.anra_v5.elendril.representation import UTF8, SpecialToken
from x6vend.v5_model.core import packed_layout

ARMS=('parent','cdce','sham','dense')


def examples(seed,n, evaluation=False):
    r=random.Random(seed); rows=[]
    for i in range(n):
        if not evaluation or i % 2 == 0:
            a=r.randrange(8); ops=[(r.choice(('add','sub','xor')),r.randrange(8)) for _ in range(3 if evaluation else r.randrange(1,4))]
            original=list(ops)
        else:
            ops=original[:-1]+[(original[-1][0], (original[-1][1]+1)%8)]
        value=a
        for op,k in ops:
            value=({'add':lambda:(value+k)%8,'sub':lambda:(value-k)%8,'xor':lambda:value^k}[op])()
        if evaluation:
            prompt=f'Begin with {a}; '+', then '.join(f'{op} {k}' for op,k in ops)+'; result modulo eight?'
        else:
            prompt=f'initial={a} | '+' | '.join(f'{op}:{k}' for op,k in ops)+' | answer:'
        rows.append((prompt,value))
    return rows


def encode(rows,device):
    encoded=[[UTF8.bos_id,*UTF8.encode(p),UTF8.special(SpecialToken.ANSWER)] for p,_ in rows]
    width=max(map(len,encoded)); x=torch.full((len(rows),width),UTF8.pad_id,dtype=torch.long,device=device)
    for i,row in enumerate(encoded): x[i,:len(row)]=torch.tensor(row,device=device)
    return x,torch.tensor([len(row)-1 for row in encoded],device=device)


class Graft(nn.Module):
    def __init__(self,arm,scale,seed):
        super().__init__(); self.arm=arm
        self.parent=build_x7b_model('P-Ref+',scale,seed=seed)
        width=self.parent.d_model
        if arm in ('cdce','sham'):
            self.donor=LatentInternalizedCDCE(width,8,4,8,hidden_dim=16)
        elif arm=='dense':
            probe=LatentInternalizedCDCE(width,8,4,8,hidden_dim=16)
            target=sum(p.numel() for p in probe.parameters())
            hidden=max(1,round((target-8)/(width+9)))
            self.donor=nn.Sequential(nn.Linear(width,hidden),nn.Tanh(),nn.Linear(hidden,8))
        self.register_buffer('warm_digest',torch.zeros(32,dtype=torch.uint8))
        self.register_buffer('digits',torch.tensor([UTF8.encode(str(i))[0] for i in range(8)]))

    def forward(self,x,end,enabled):
        positions,mask=packed_layout((x!=UTF8.pad_id).long()-1,torch_module=torch)
        out=self.parent(x,positions,mask,prompt_end_positions=end)
        base=out['log_p_unified'][torch.arange(len(x),device=x.device),end][:,self.digits].float()
        if not enabled or self.arm=='parent': return base
        h=out['decision_hidden']
        # Include the varying operands rather than a constant four-byte prefix.
        idx=(torch.arange(1,5,device=x.device)[None,:]*(end[:,None]-1)//4).long()
        emb=self.parent.core.embedding(x.gather(1,idx))
        if self.arm=='dense': delta=self.donor(h)
        else:
            if self.arm=='sham': h=torch.zeros_like(h); emb=torch.zeros_like(emb)
            delta=self.donor(h,emb)['terminal_logits']
        return base+.1*delta


def warm_path(root,seed):
    return root/f'mx7-warm-{seed}.pt'


def share_parent(path,model,opt,seed,warm,scale):
    """Publish one complete parent per seed, even with simultaneous GPU workers."""
    names=list(dict(model.parent.named_parameters()))
    identity=(seed,warm,scale,names)
    # AdamW has one group. Only the parent has gradients before graft activation.
    params=list(model.parent.parameters())
    group=opt.param_groups[0]['params']
    if len(opt.param_groups)!=1 or any(a is not b for a,b in zip(group,params)):
        raise RuntimeError('Unexpected X7 optimizer parameter order')
    if not path.exists():
        state=opt.state_dict()['state']
        if any(i>=len(params) for i in state):
            raise RuntimeError('Donor updated during parent warm-up')
        with tempfile.NamedTemporaryFile(dir=path.parent,suffix='.tmp',delete=False) as f:
            tmp=f.name
        try:
            torch.save(dict(identity=identity,parent=model.parent.state_dict(),adam=state),tmp)
            try:
                os.link(tmp,path)  # Atomic create, never replace the winning checkpoint.
            except FileExistsError:
                pass
        finally:
            os.unlink(tmp)
    shared=torch.load(path,map_location='cpu',weights_only=True)
    if shared['identity']!=identity:
        raise ValueError('Incompatible X7 warm checkpoint')
    model.parent.load_state_dict(shared['parent'],strict=True)
    opt.load_state_dict(dict(state=shared['adam'],param_groups=opt.state_dict()['param_groups']))
    h=hashlib.sha256()
    for p in params:
        h.update(p.detach().cpu().numpy().tobytes())
    model.warm_digest.copy_(torch.tensor(list(h.digest()),dtype=torch.uint8))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(block,arm,seed,steps,device,scale,log):
    if block!='Mx7' or arm not in ARMS: raise ValueError((block,arm))
    torch.manual_seed(seed)
    model=Graft(arm,'tiny' if steps<=4 else scale,seed).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0003)
    warm=max(1,steps//4)
    def predict(prompts):
        rows=[(str(p),0) for p in prompts]; x,e=encode(rows,device)
        with torch.no_grad(): return model(x,e,True).argmax(-1).float().cpu().tolist()
    log.bind(model,predict); start=log.restore(model,opt)
    path=warm_path(log.folder.parent,seed)
    if start>=warm:
        checkpoint_sha=hashlib.sha256(path.read_bytes()).hexdigest()
        if log.extra.get('warm_sha256')!=checkpoint_sha:
            raise ValueError('Restored X7 checkpoint refers to another warm parent')
    for t in range(start,steps):
        torch.manual_seed(seed*100000+t)
        rows=examples(seed*100000+t,16); x,e=encode(rows,device)
        target=torch.tensor([v for _,v in rows],device=device)
        loss=F.cross_entropy(model(x,e,t>=warm),target)
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step()
        if t+1==warm:
            checkpoint_sha=share_parent(path,model,opt,seed,warm,scale)
        if t%64==0 or t+1==steps: log(t+1,loss=float(loss.detach()))
        log.checkpoint(t+1,model,opt,extra={'warm_sha256':checkpoint_sha} if t+1>=warm else {})
    model.eval(); rows=examples(9000000+seed,16 if steps<=4 else 128,evaluation=True); x,e=encode(rows,device)
    with torch.no_grad():
        pred=model(x,e,True).argmax(-1).cpu().tolist()
        off=model(x,e,False).argmax(-1).cpu().tolist()
    cases=[dict(id=f'{seed}-{i}',prompt=p,prediction=v,target=y,score=int(v==y),utility=int(v==y),donor_off=o) for i,((p,y),v,o) in enumerate(zip(rows,pred,off))]
    return {'primary':sum(c['score'] for c in cases)/len(cases),'warm_sha256':checkpoint_sha,'warm_steps':warm,'parent_origin':'trained_from_scratch','warm_digest':bytes(model.warm_digest.cpu().tolist()).hex(),
            'donor_parameters':sum(p.numel() for p in model.donor.parameters()) if arm!='parent' else 0},cases,model.state_dict()
