import json
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.avendi_y8b import campaign, cognition
from experiments.avendi_y8b.objectives import log_destinations
from experiments.avendi_y8.mechanisms import sequential_information_dp


def test_log_semiring_duplicate_mask_and_backward():
    src = torch.tensor([[.4,-.8,1.,1e3],[0.,0.,0.,0.]],dtype=torch.double,requires_grad=True)
    dst = torch.tensor([[1,1,3,0],[0,1,2,3]])
    mask = torch.tensor([[1,1,1,0],[0,0,0,0]],dtype=torch.bool)
    prior = torch.tensor([[-torch.inf,0.,-torch.inf,-torch.inf]]*2,dtype=torch.double)
    result = log_destinations(src,dst,mask,4,prior)
    p = src[0,:3].softmax(-1)
    assert torch.allclose(result[0,[1,3]].exp(),torch.stack([p[:2].sum(),p[2]]))
    assert torch.isneginf(result[0,[0,2]]).all()
    assert torch.equal(result[1],prior[1])
    assert torch.autograd.gradcheck(lambda x:log_destinations(x,dst,mask,4,prior)[0,[1,3]],(src,))


def test_dp_matches_independent_reference():
    p,r,c,*_ = cognition.scenario(np.random.default_rng(291))
    mats = cognition.channels(r)
    ref = sequential_information_dp(p.copy(),[dict(likelihood=m.tolist(),cost=cost) for m,cost in zip(mats,c)],
                                    horizon=2,abstain_reward=0.)
    expected = next(v for k,v in ref.items() if k in ('value','expected_value','optimal_value'))
    assert abs(cognition.action_values(p,mats,c,np.ones(3,bool),2).max()-expected)<1e-8


def test_cognition_mini_lifecycle(tmp_path):
    result = cognition.run(dict(task='acquire',seed=7,updates=1,families=3),tmp_path,'cpu')
    assert result['families']==3
    records = json.loads((tmp_path/'predictions.json').read_text())
    for r in records:
        assert r['summed_conditional_regret']>=-1e-12
        if r['arm']=='exact':
            assert r['summed_conditional_regret']==0.
    assert torch.load(tmp_path/'policy.pt',weights_only=True)['optimizer']['state']


def test_receipt_rejects_modified_weights(tmp_path):
    row = dict(id='x',seed=7)
    ident = dict(source='a',protocol='b')
    member = tmp_path/'weights.bin'
    member.write_bytes(b'abc')
    campaign.write(tmp_path/'DONE.json',dict(identity=ident,config=campaign.digest(row),
                                             files={'weights.bin':campaign.sha(member)}))
    campaign.validate_done(tmp_path,row,ident)
    member.write_bytes(b'other')
    with pytest.raises(ValueError,match='hash mismatch'):
        campaign.validate_done(tmp_path,row,ident)
