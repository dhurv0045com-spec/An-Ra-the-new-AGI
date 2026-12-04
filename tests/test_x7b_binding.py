import torch
from experiments.x7b.models import build_x7b_model,binding_intervention
from experiments.x7.objectives import _encode
from experiments.x7.stimuli import special_batch


def test_matched_binding_routes_are_causal_and_trainable():
    torch.set_num_threads(1)
    cases=special_batch(7,0,"belief",4)
    ids,eligible,pos,mask,ends=_encode(cases,max_length=640,device=torch.device("cpu"))
    mods=[build_x7b_model(k,"tiny",seed=19) for k in ("BindingRead","BindingRead-Parallel")]
    assert sum(p.numel() for p in mods[0].parameters())==sum(p.numel() for p in mods[1].parameters())
    mods[1].load_state_dict(mods[0].state_dict())
    out=[]
    for model in mods:
        lp=model(ids,pos,mask,prompt_end_positions=ends)["log_p_unified"]
        out.append(lp.detach())
        assert torch.allclose(lp.logsumexp(-1),torch.zeros_like(lp[:,:,0]),atol=1e-5)
        loss=-lp[:,:-1].gather(-1,ids[:,1:,None]).squeeze(-1)[eligible[:,1:]].mean()
        loss.backward()
        assert model.binding_step.weight.grad.abs().max()>0
        assert binding_intervention(model,cases)["max_abs_change"]>0
        changed=ids.clone()
        for i,k in enumerate(ends.tolist()):changed[i,k+2:]=42
        altered=model(changed,pos,mask,prompt_end_positions=ends)["log_p_unified"]
        for i,k in enumerate(ends.tolist()):
            torch.testing.assert_close(lp[i,k:k+2],altered[i,k:k+2])
    assert not torch.allclose(*out)

