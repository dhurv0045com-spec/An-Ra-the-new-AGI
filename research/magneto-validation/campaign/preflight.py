"""Fail fast on known defects, without reading a sealed evaluation."""
import csv
import json
import sys
from pathlib import Path

import torch

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'research'/d) for d in ('gen_c_v10_nextgen','hexcore-grand-validation')]
from hexblock_v8 import FastDeltaKVMemory
from hexcore_muon_v4 import RefHexCoreMuonV4, spectral_guard_norm
from historical_worker import verified_x2_result
from acquire import worlds, oracle


def checks():
    torch.set_num_threads(1)
    from recovery import parity
    print("Verified next-step recovery",parity())
    torch.manual_seed(73)
    model=FastDeltaKVMemory(2,2).double()
    x=torch.randn(2,65,2,dtype=torch.float64,requires_grad=True)
    worst=0.
    for bias in (0.,-1000.,8.):
        with torch.no_grad():
            model.gates.weight.zero_()
            model.gates.bias.fill_(bias)
        for size in (1,16,20,32,64):
            model.chunk_size=size
            y=model(x)
            grads=torch.autograd.grad(y.square().sum(),[x,*model.parameters()],allow_unused=True)
            values=[y.detach(),*[g for g in grads if g is not None]]
            if size==1:
                reference=values
            for v,r in zip(values,reference,strict=True):
                torch.testing.assert_close(v,r,atol=1e-9,rtol=1e-9)
                worst=max(worst,float((v-r).abs().max()))
    name='layer.state_scan.weight'
    for invalidated in (False,True):
        w=[[1.,-1.],[-1.,1.]]
        opt=RefHexCoreMuonV4({name:w})
        if invalidated:
            opt.state[name]['weyl_last_sigma']=None
        opt.step({name:[[0.,0.],[0.,0.]]})
        assert spectral_guard_norm(w)<=1+1e-10
    csv_path=ROOT/'research/hexcore-grand-validation/results/kaggle-review/b_x2_episode_rescore.csv'
    with csv_path.open(encoding='utf-8-sig') as f:
        records=list(csv.DictReader(f))
    totals={a:sum(verified_x2_result(dict(correct=r['rescored_single_action']=='True'))['exact']
                  for r in records if r['arm']==a) for a in ('P','R')}
    assert len(records)==80 and totals=={'P':30,'R':29}
    for bad in ({},{'correct':'False'},{'correct':False,'exact':True}):
        try:
            verified_x2_result(bad)
        except (KeyError,ValueError):
            continue
        raise AssertionError('invalid verdict accepted')
    a,b,y=worlds(17,128,32,True)
    assert torch.equal(oracle(a),y) and torch.equal(oracle(b),y)
    a[:,0]=a[:,2]
    try:
        oracle(a)
    except ValueError:
        pass
    else:
        raise AssertionError('ambiguous clauses accepted')
    print(json.dumps(dict(max_scan_gradient_or_value_error=worst,x2_saved_verdicts=totals,
                          guard='PASS',ambiguity='PASS')))


if __name__=='__main__':
    checks()
