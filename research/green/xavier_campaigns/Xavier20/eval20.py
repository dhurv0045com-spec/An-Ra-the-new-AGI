"""Independent execution tasks. Never pass a hidden target to an action policy."""
import itertools
import torch
from torch.nn import functional as F
from tasks19 import world, episode, native, teach
from model20 import actions
from belief18 import prediction, encode, byte
from eval19 import infer, choose, scores


def outcome(hit, **kw):
    return dict(n=len(hit), correct=int(hit.sum()), exact=float(hit.float().mean()),
                hits=hit.byte().tolist(), **kw)


def tool_episode(net, x, mode, drift=False):
    """Simulate observed transitions. Search only over predicted effects; replan after feedback."""
    x=x.clone()
    state=x[:,-1,:8]
    goal=x[:,-1,16:24]
    true=x[:,:4,:8]*x[:,:4,16:24]
    predicted=torch.where(net.effects(x)>0,1.,-1.)
    if mode=="oracle_search":predicted=true.clone()
    rows=torch.arange(len(x),device=x.device)
    initial=(predicted==true).all(-1).float().mean()
    mistakes=torch.zeros(len(x),device=x.device,dtype=torch.long)
    steps=mistakes.clone()
    trace=[]
    # Drift hypothesis bank. No access to which reassignment occurred.
    perms=torch.tensor(list(itertools.permutations(range(4))),device=x.device)
    alternatives=predicted[:,perms]
    possible=torch.ones(len(x),len(perms),dtype=torch.bool,device=x.device)
    for i in range(6 if drift else 3):
        alive=(state!=goal).any(-1)
        if not alive.any():break
        x[:,-1,44]=max(1,3-i)/4
        logits=infer(net,x)[:,:16]
        if mode=="direct":
            act=logits.argmax(1)
        else:
            valid,_=actions(predicted,state,goal)
            act=logits[:,:5].masked_fill(~valid,-torch.inf).argmax(1)
            act=torch.where(valid.any(1),act,logits[:,:4].argmax(1))
        if drift and i==0:
            # An unannounced swap. The reachable set does not change.
            true=true.roll(1,1)
        trace.append(torch.where(alive,act,-1).cpu().tolist())
        chosen=act.clamp_max(3)
        move=alive & (act<4)
        before=state.clone()
        state.mul_(torch.where(move[:,None],true[rows,chosen],1.))
        observed=before*state
        mismatch=(observed!=predicted[rows,chosen]).any(1)&move
        mistakes+=mismatch
        steps+=alive
        if mode=="repair":
            # Only update from the observed before/after pair, never from the simulator table.
            if drift:
                agree=(alternatives[rows,:,chosen]==observed[:,None]).all(-1)
                possible &= agree | ~move[:,None]
                idx=possible.long().argmax(1)
                predicted=torch.where(possible.any(1)[:,None,None],alternatives[rows,idx],predicted)
            predicted[rows[move],chosen[move]]=observed[move]
    return outcome((state==goal).all(1),initial_effect_accuracy=float(initial),
                   steps=steps.tolist(),mismatches=mistakes.tolist(),trace=trace)


def marked_graph(net, seed, n, depth, verify):
    # Task: walk until a landmark is reached, then return its successor.
    # The landmark is visible, its distance and the target label are not.
    x,y=world("graph",seed,n,"cuda",depth=depth)
    edge=x[:,:16,:16].transpose(1,2) @ x[:,:16,16:32]
    marker=x[:,-1,:16].clone()
    for _ in range(depth-1):
        marker=(marker[:,None]@edge).squeeze(1)
    x[:,-1,44]=1/12
    active=torch.ones(n,dtype=torch.bool,device=x.device)
    steps=torch.zeros(n,dtype=torch.long,device=x.device)
    corrections=steps.clone()
    for _ in range(16):
        current=x[:,-1,:16].clone()
        halt=net.halt(current,marker)>0
        nxt=F.one_hot(infer(net,x)[:,:16].argmax(1),16).float()
        if verify:
            # Magneto-inspired local consistency check, using only the shown relation.
            witness=(current[:,None]@edge).squeeze(1)
            corrections+=active & (nxt!=witness).any(1)
            nxt=torch.where((nxt==witness).all(1,keepdim=True),nxt,witness)
            halt=(current==marker).all(1)
        x[:,-1,:16]=torch.where(active[:,None],nxt,current)
        steps+=active
        active &= ~halt
        if not active.any():break
    hit=(x[:,-1,:16].argmax(1)==y.argmax(1)) & ~active & (steps==depth)
    return outcome(hit,steps=steps.tolist(),corrected=corrections.tolist(),timeouts=int(active.sum()))


@torch.no_grad()
def challenge(net,n):
    net.eval()
    out={}
    x,y=world("tools",773001239,n,"cuda",True,3,16)
    for mode in ("direct","repair","oracle_search"):
        out[mode]=tool_episode(net,x,mode)
    for mode in ("frozen","repair"):
        out["drift_"+mode]=tool_episode(net,x,mode,True)
    moves=x[:,:4,:8]*x[:,:4,16:24]
    distinct=torch.tensor(list(itertools.permutations(range(4),3)),device=x.device)
    ok=(moves[:,distinct].cumprod(2)==(x[:,-1,:8]*x[:,-1,16:24])[:,None,None]).all(-1).any(-1)
    rand=(ok|(x[:,-1,:8]==x[:,-1,16:24]).all(1)[:,None]).float().mean(1)
    out["random_distinct"]=rand.tolist()
    for d in (1,3,8,12,16):
        for verify in (False,True):
            key="certified" if verify else "learned"
            out[f"landmark_{key}_{d}"]=marked_graph(net,831020110+d,n,d,verify)
        x,y=world("language",831020188+d,n,"cuda",depth=d)
        out[f"command_direct_{d}"]=scores(infer(net,x),y)
        z=x.clone()
        z[:,1:17]=0
        for i in range(1,d+1):
            z[:,1]=x[:,i]
            logits=infer(net,z)
            z[:,0,:16]=F.one_hot(logits[:,:16].argmax(1),16).float()
        out[f"command_step_{d}"]=outcome(z[:,0,:16].argmax(1)==y.argmax(1))
    # Confidence threshold calibrated on disjoint examples; all rejections are visible.
    x,y=world("language",835012345,n,"cuda",depth=3)
    cal=infer(net,x)
    p=cal[:,16].sigmoid()
    correct=cal[:,:16].argmax(1)==y.argmax(1)
    threshold=1.01
    for level in (.5,.6,.7,.8,.9,.95,.99):
        keep=p>=level
        if int(keep.sum())>=16 and float(correct[keep].float().mean())>=.9:
            threshold=level
            break
    x,y=world("language",773001238,n,"cuda",True,3,16)
    z=infer(net,x)
    keep=z[:,16].sigmoid()>=threshold
    out["command_calibration"]=dict(threshold=threshold,n=n,accepted=int(keep.sum()),
        accepted_correct=int((keep & (z[:,:16].argmax(1)==y.argmax(1))).sum()))
    net.mix.enabled=False
    try:
        for task in ("strings","graph","shift","language","tools"):
            x,y=world(task,837771223,n,"cuda",depth=2 if task in ("graph","language","tools") else 1)
            out["without_beliefs_"+task]=scores(infer(net,x),y)
    finally:
        net.mix.enabled=True
    for task in ("strings","graph","shift","language","tools"):
        x,y=world(task,837771223,n,"cuda",depth=2 if task in ("graph","language","tools") else 1)
        out["with_beliefs_"+task]=scores(infer(net,x),y)
    return out


@torch.no_grad()
def combined(net,n):
    """Same three evidence purchases as X19. Score solver and a joint distribution separately."""
    results={}
    for i,panel in enumerate(("rare","third","alternating")):
        seed=820000000+31817*100+i
        h,pool,truth,q,y=(t.cuda() for t in episode(seed,n,panel))
        rng=torch.Generator().manual_seed(seed+100000)
        noise=torch.cat([torch.rand(n,m,8,generator=rng) for m in [3,5]],1).cuda()
        order=torch.rand(n,8,generator=rng).argsort(1).cuda()
        rows=torch.arange(n,device="cuda")
        for rate in (0,15,30):
            for policy in ("fixed","random","active"):
                x=h.clone()
                used=torch.zeros(n,8,dtype=torch.bool,device="cuda")
                picks=[]
                for t in range(3):
                    idx=rows*0+t if policy=="fixed" else order[:,t] if policy=="random" else choose(net,x,pool,used)
                    if used[rows,idx].any():raise ValueError("Duplicate question")
                    used[rows,idx]=True
                    picks.append(idx.tolist())
                    answer=torch.where(noise[rows,idx]<rate/100,-truth[rows,idx],truth[rows,idx])
                    teach(x,t,pool[rows,idx],answer)
                analytic=torch.cat([prediction(encode(a),b) for a,b in zip(x.split(16),q.split(16))])
                z=infer(net,native(x.repeat_interleave(8,0),q.flatten(0,1))).reshape(n,8,17)
                word=byte(z[:,:,:8])
                # A bounded residual vote. The neural candidate can break uncertain ties.
                mix=analytic.clone()
                mix.scatter_add_(2,word.unsqueeze(2),.05*z[:,:,16:17].sigmoid())
                target=byte(y)
                results[f"{panel}/{rate}/{policy}"]=dict(
                    solver=outcome((analytic.argmax(2)==target).flatten()),
                    hybrid=outcome((mix.argmax(2)==target).flatten()),
                    direct=outcome((word==target).flatten()),queries=picks)
    return results
