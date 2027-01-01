"""Isolated policy consolidation. No new demonstration worlds or backbone updates."""
from pathlib import Path
import torch
import torch.nn.functional as F
from check20 import save,read
from train22 import load_checkpoint,stamp,atomic
from tasks19 import world
from model21 import examples
from eval20 import tool_episode


@torch.no_grad()
def training_set(model,seed,count):
    # Recreate exact mixed-phase tool batches. The generator is deterministic per visit.
    # Simulate a new goal for each subset using only effects in the public demonstrations.
    inputs,targets = [],[]
    take = model.bits
    for visit in range(count):
        x,_ = examples("tools",visit,seed,False,"x22")
        known = x[:,:4,:8]*x[:,:4,16:24]
        inferred = (model.effects(x)*.5).tanh()
        def subsets(effects):
            return torch.where(take[None,:,:,None],effects[:,None],1.).prod(2)
        goals = subsets(known)
        proposals = subsets(inferred)
        same = (goals[:,:,None]==goals[:,None]).all(-1)
        # Correct canonical ties and collisions, including the empty set.
        order = take.sum(1)*16+torch.arange(16,device=x.device)
        best = order[None,None].masked_fill(~same,1000).argmin(-1)
        flags = take[best]
        truth = torch.where(flags.any(-1),flags.float().argmax(-1),4)
        inputs.append(((goals@proposals.transpose(1,2))/8).flatten(0,1))
        targets.append(truth.flatten())
    return torch.cat(inputs),torch.cat(targets)


@torch.no_grad()
def test(model,keys,n):
    results = {}
    for key,depth in keys:
        x,y = world("tools",key,n,"cuda",depth=depth)
        pred = model.policy_logits(x).argmax(1)
        state = x[:,-1,:8]
        true = x[:,:4,:8]*x[:,:4,16:24]
        hits = (state==x[:,-1,16:24]).all(1)
        rows = torch.arange(n,device=x.device)
        for turn in range(depth):
            idx = pred if turn==0 else model.policy_logits(x).argmax(1)
            move = true[rows,idx.clamp_max(3)]
            state.mul_(torch.where(((idx<4)&~hits)[:,None],move,1.))
            hits |= (state==x[:,-1,16:24]).all(1)
        results[str(depth)] = dict(correct=int(hits.sum()),first=int((pred==y.argmax(1)).sum()),n=n)
    return results


def load_repaired(checkpoint,patch):
    net = load_checkpoint(checkpoint)
    data = torch.load(patch,map_location="cpu",weights_only=True)
    if data["parent"]!=stamp(net):
        raise ValueError("Patch not for these weights")
    if data["adopted"]:
        net.policy.load_state_dict(data["head"])
    if stamp(net)!=data["selected"]:
        raise RuntimeError("Patch replay mismatch")
    return net


def repair(root,size,seed,mode,recipe='x22'):
    dest = root/f"x22-{size}-{seed}"/recipe
    base = dest/"last.pt"
    parent = read(dest/"complete.json")
    model = load_checkpoint(base)
    original = stamp(model)
    if original!=parent["last"]:
        raise ValueError("Checkpoint provenance")
    count = min(parent["counts"]["0/tools"],256)
    # Fit only the small decoder on CPU. The rest of the model stays unmodified.
    torch.manual_seed(seed+222)
    data,truth = training_set(model,seed,count)
    data,truth = data.cpu(),truth.cpu()
    validation = [(936500000+i,i) for i in range(1,5)]
    holdout = [(946500000+i,i) for i in range(1,5)]
    n = 32 if mode=="smoke" else 512
    baseline = test(model,validation,n)
    baseline_test = test(model,holdout,n)
    before = {k:v.detach().cpu().clone() for k,v in model.policy.state_dict().items()}
    model.policy.cpu()
    opt = torch.optim.AdamW(model.policy.parameters(),lr=.009,weight_decay=.001)
    steps = dict(full=2400,pilot=1200,smoke=20)[mode]
    for step in range(steps):
        idx = torch.randint(len(data),(256,))
        loss = F.cross_entropy(model.policy(data[idx]),truth[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.policy.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    model.policy.cuda()
    candidate = test(model,validation,n)
    # No validation depth may lose more than 1 point. Require stronger three-step success.
    adopted = (candidate["3"]["correct"]>baseline["3"]["correct"] and
               all(candidate[d]["correct"]>=baseline[d]["correct"]-.01*n for d in baseline))
    selected = stamp(model) if adopted else original
    patch = dest/"policy.pt"
    atomic(patch,dict(head=model.policy.state_dict(),parent=original,selected=selected,adopted=adopted))
    candidate_test = test(model,holdout,n)
    model.policy.load_state_dict(before)
    if stamp(model)!=original:
        raise ValueError("Head restoration failed")
    del model
    loaded = load_repaired(base,patch)
    final = test(loaded,holdout,n)
    if final!=(candidate_test if adopted else baseline_test):
        raise ValueError("Selected replay mismatch")
    x,_ = world("tools",946500003,n,"cuda",depth=3)
    with torch.no_grad():
        end = tool_episode(loaded,x,"direct")["correct"]
    if end!=final["3"]["correct"]:
        raise ValueError("Policy and model disagree")
    from fresh22 import measure
    from check20 import postflight
    source = read(root/f"extra-{seed}-{recipe}.json")
    parent_cases = source["receipts"][str(size)]
    audit = {}
    for key,rng in (("last",998210000),("replication",987654000)):
        audit[key] = measure(loaded,source["n"],rng)
        for domain,record in audit[key]["domains"].items():
            if domain!="tools" and record!=parent_cases[key]["domains"][domain]:
                raise ValueError("Tool patch changed an unrelated task")
    if adopted:
        audit["stage1"] = postflight(loaded,f"x22-{size}-{seed}-{recipe}-repaired",dest/"repaired")
    save(dest/"retested.json",audit)
    print("Before and after tool repair",recipe,size,seed,
          parent_cases["last"]["summary"]["balanced"],audit["last"]["summary"]["balanced"],flush=True)
    save(dest/"policy.json",dict(parent=original,selected=selected,adopted=adopted,
         batches=count,derived_examples=len(data),optimizer_steps=steps,batch_size=256,
         validation_before=baseline,validation_after=candidate,holdout_before=baseline_test,
         holdout_candidate=candidate_test,holdout_selected=final,model_replay=end))
    print("Tool consolidation",recipe,size,seed,adopted,baseline_test["3"]["correct"],end,n,flush=True)


def run(root):
    import hashlib
    from launch22 import pack
    torch.set_num_threads(1)
    plan = read(root/"plan.json")
    files = read(root/"WEIGHTS.json")
    for size,seed,recipe in plan["jobs"]:
        repair(root,size,seed,plan["mode"],recipe)
        k = f"x22-{size}-{seed}/{recipe}/policy.pt"
        raw = (root/k).read_bytes()
        files[k] = dict(size=len(raw),sha256=hashlib.sha256(raw).hexdigest())
        if recipe=="x22":
            from fallback import run_one
            run_one(root,size,seed,plan["mode"])
            k = f"x22-{size}-{seed}/{recipe}/fallback.pt"
            raw = (root/k).read_bytes()
            files[k] = dict(size=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    save(root/"WEIGHTS.json",files)
    save(root/"STATUS.json",dict(completed=True,scientifically_complete=False,
                                mode=plan["mode"],consolidation=True))
    pack(root)


if __name__=="__main__":
    import sys
    run(Path(sys.argv[1]))
