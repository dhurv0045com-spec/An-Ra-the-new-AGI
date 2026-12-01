import torch
from models import MemorylessDSRLayer
from retention import consolidate, expand

def test_optimizer_migration_preserves_moments_and_function_on_protected_inputs():
    torch.manual_seed(17)
    layer=MemorylessDSRLayer(8,4,3)
    opt=torch.optim.AdamW(layer.parameters(),lr=.001)
    x=torch.eye(8)[:2]
    layer(x).sum().backward()
    opt.step()
    consolidate(layer,x)
    old=layer(x).detach()
    moment=opt.state[layer.w1]["exp_avg"].clone()
    assert expand(layer,opt,extra_units=2,min_nullity=5)
    assert torch.allclose(old,layer(x),atol=1e-5)
    assert torch.equal(moment,opt.state[layer.w1]["exp_avg"][:4])
    assert opt.state[layer.w1]["exp_avg"][4:].count_nonzero()==0
