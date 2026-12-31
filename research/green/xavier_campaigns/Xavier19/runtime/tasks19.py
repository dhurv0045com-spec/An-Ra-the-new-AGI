"""Procedural worlds. All tests use independent random streams. No candidate library."""
import torch
import torch.nn.functional as F
from lessons import episode, teach
WIDTH=16
LEN=18
FIELDS=96
OLD=("native","logic","binding","graph")
NEW=("causal","tools","language","shift")
DOMAINS=OLD+NEW+("strings","trust")
OLD+=("strings",)
NEW+=("trust",)
def empty(n,k,dev):
    a=torch.zeros(n,LEN,FIELDS,device=dev)
    a[:,-1,35]=1
    a[:,-1,36+DOMAINS.index(k)+int(k in ("strings","trust"))]=1
    return a
def target(y):
    return F.pad(y.float(),(0,16-y.size(-1)),value=-1.)
def category(y):
    return F.one_hot(y.long(),16).float()+2
def native(h,q):
    b=len(h)
    a=empty(b,"native",h.device)
    a[:,:13,:8]=h[:,:,:8]
    a[:,:13,16:24]=h[:,:,8:16]
    a[:,:4,33]=h[:,:4,17]
    a[:,4:10,34]=h[:,4:10,18]
    a[:,10:13,32]=h[:,10:,17]
    a[:,-1,:8]=q
    return a

def world(k,seed,n,dev,hard=False,depth=1,width=8):
    g=torch.Generator().manual_seed(seed)
    def rand(*s):return torch.rand(*s,generator=g)
    def index(m,*s):return torch.randint(m,s,generator=g)
    def sign(*s):return 2*index(2,*s).float()-1
    if k=="native":
        h,pool,replies,q,y=episode(seed,n,("stay","switch","two")[seed%3])
        noise=rand(n,1)*.38
        for i in range(3):
            v=torch.where(rand(n,8)<noise,-replies[:,i],replies[:,i])
            teach(h,i,pool[:,i],v)
        h[:,10:] *= (torch.arange(3)<index(4,n,1))[:,:,None]
        return native(h,q[:,0]).to(dev),target(y[:,0]).to(dev)
    a=empty(n,k,"cpu")
    rows=torch.arange(n)
    if k in ("logic","shift"):
        w=width
        x=sign(n,17,w)
        rule=rand(n,w).argsort(1)
        out=x.gather(-1,rule[:,None].expand(-1,17,-1))
        if k=="logic":
            # Pairwise logic. Test reuses operands at a new separation and composes operations.
            b=out.roll(2 if hard else 1,-1)
            op=index(3,n,1,1)
            out=torch.where(op==0,-out*b,torch.where(op==1,torch.minimum(out,b),torch.maximum(out,b)))
            if hard:out=-out*out.roll(1,-1)
        else:
            bias=sign(n,1,w)
            out=out*bias
            if hard:out=torch.where(x[:,:,:1]>0,out,out.roll(1,-1))
        a[:,:16,:w]=x[:,:16]
        a[:,:16,16:16+w]=out[:,:16]
        a[:,:16,32]=1
        a[:,-1,:w]=x[:,16]
        y=target((out[:,16]+1)/2)
    elif k in ("graph","binding"):
        # Each world is independently relabeled. An edge means key -> value.
        nodes=rand(n,16).argsort(1)
        graph=torch.empty_like(nodes)
        graph.scatter_(1,nodes,nodes.roll(-1,1))
        order=rand(n,16).argsort(1)
        key=index(16,n)
        if k=="binding":
            graph=index(16,n,16)
        val=graph.gather(1,order)
        a[:,:16,:16]=F.one_hot(order,16).float()
        a[:,:16,16:32]=F.one_hot(val,16).float()
        a[:,:16,32]=1
        a[:,-1,:16]=F.one_hot(key,16).float()
        if k=="binding":
            overwrite=torch.ones(n,dtype=torch.bool) if hard else rand(n)<.5
            dest=torch.where(overwrite,key,(key+1+index(15,n))%16)
            new=(graph[rows,dest]+1+index(15,n))%16
            a[:,16,:16]=F.one_hot(dest,16).float()
            a[:,16,16:32]=F.one_hot(new,16).float()
            a[:,16,32]=1
            graph[rows,dest]=new
        a[:,-1,44]=depth/12
        for _ in range(depth):key=graph[rows,key]
        y=category(key)
    elif k=="causal":
        # Correlated observational predictors followed by diagnostic interventions.
        cause=index(2,n,1)
        x=sign(n,13,2)
        x[:,:10,1]=x[:,:10,0]
        x[:,10:,1]=-x[:,10:,0]
        answer=x.gather(-1,cause[:,:,None].expand(-1,13,1)).squeeze(-1)
        a[:,:12,:2]=x[:,:12]
        a[:,:12,16]=answer[:,:12]
        a[:,:10,33]=1
        a[:,10:12,32]=1
        if hard:a[:,10:12]=0
        a[:,-1,:2]=x[:,12]
        y=target((answer[:,-1:]+1)/2)
    elif k=="tools":
        # Four unknown tool effects are random bit toggles. Infer the first tool
        # in the shortest unordered set, breaking ties by tool index.
        masks=sign(n,4,8)
        x=sign(n,4,8)
        a[:,:4,:8]=x
        a[:,:4,16:24]=x*masks
        a[:,:4,32]=1
        a[:,:4,8:12]=torch.eye(4)
        start=sign(n,8)
        selected=rand(n,4).argsort(1)[:,:depth]
        move=masks[rows[:,None],selected].prod(1)
        goal=start*move
        a[:,-1,:8]=start
        a[:,-1,16:24]=goal
        a[:,-1,44]=depth/4
        # Canonical shortest solution among the 15 nonempty subsets.
        combos=((torch.arange(16)[:,None]>>torch.arange(4))&1).bool()
        possible=torch.where(combos[None,:,:,None],masks[:,None],1.).prod(2)
        costs=combos.sum(1)[None,:].expand(n,-1).masked_fill((possible!=move[:,None]).any(-1),10)
        chosen=combos[costs.argmin(1)]
        label=torch.where(chosen.any(1),chosen.float().argmax(1),4)
        y=category(label)
    elif k=="strings":
        # Four symbols from a,A,_,. coded as four one-hot groups. Input strings
        # are distinct within an episode. Infer composition from demonstrations.
        codes=rand(n,256).argsort(1)[:,:17]
        x=(codes[:,:,None]>>(2*torch.arange(4)))&3
        out=x.clone()
        for pos in range(2):
            op=index(4,n,1,1)
            converted=torch.where(out<2,1-out,out)
            dot=torch.where(out==3,2,out)
            out=torch.where(op==0,converted,torch.where(op==1,dot,torch.where(op==2,out.flip(-1),out.roll(1,-1))))
        # Unseen operation exchanges letter and punctuation classes.
        if hard:out=out^2
        a[:,:16,:16]=F.one_hot(x[:,:16],4).flatten(2).float()
        a[:,:16,16:32]=F.one_hot(out[:,:16],4).flatten(2).float()
        a[:,:16,32]=1
        a[:,-1,:16]=F.one_hot(x[:,16],4).flatten(1).float()
        y=F.one_hot(out[:,16],4).flatten(1).float()
    elif k=="trust":
        # Earlier questions have verified outcomes. At test the sources may trade roles.
        truth=sign(n,17)
        best=index(2,n,1)
        flip=(rand(n,1)<.35) if not hard else torch.ones(n,1,dtype=torch.bool)
        reliable=best^((torch.arange(17)[None]>=12)&flip).long()
        errors=rand(n,17,2)<torch.where(torch.arange(2)==reliable[:,:,None],.04,.75)
        reports=torch.where(errors,-truth[:,:,None],truth[:,:,None])
        a[:,:16,:2]=reports[:,:16]
        a[:,-1,:2]=reports[:,16]
        a[:,:16,16]=truth[:,:16]
        a[:,:16,32]=1
        y=target((truth[:,-1:]+1)/2)
    elif k=="language":
        # A constrained instruction vocabulary. Query the final result of ordered operations.
        # 'start N then add/subtract/double/reflect ...' over integers modulo 16.
        state=index(16,n)
        a[:,0,:16]=F.one_hot(state,16).float()
        a[:,0,32]=1
        for i in range(depth):
            op=index(4,n)
            a[:,i+1,16:20]=F.one_hot(op,4).float()
            a[:,i+1,32]=1
            state=torch.stack([state+1,state-1,2*state,15-state],1)[rows,op]%16
        y=category(state)
    else:raise ValueError(k)
    return a.to(dev),y.to(dev)

def batch(k,seed,n,dev):
    depth=1
    if k in ("language","tools"):depth=1+seed%2
    if k=="graph":depth=1+((seed//4)%4==0)
    return world(k,seed,n,dev,depth=depth,width=8 if seed%3 else 12)

def instruction(text,dev):
    words=text.lower().replace(","," ").split()
    if len(words)<3 or words[0]!="start":raise ValueError("Use start N add double reflect")
    state=int(words[1])
    ops=[w for w in words[2:] if w!="then"]
    if not (0<=state<16 and 1<=len(ops)<=16):raise ValueError(text)
    a=empty(1,"language",dev)
    a[0,0,state]=1
    a[0,:len(ops)+1,32]=1
    for i,op in enumerate(ops):
        a[0,i+1,16+("add","subtract","double","reflect").index(op)]=1
    return a
