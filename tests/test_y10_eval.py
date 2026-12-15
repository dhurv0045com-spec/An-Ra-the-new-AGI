import sys, types
import torch
from experiments.avendi_y10 import evaluation

class Tiny:
    training=False
    def eval(self): return self
    def __call__(self,batch,cut=None,slot=None,donor=None):
        y=batch['y']; logits=torch.nn.functional.one_hot(y,2).float()*4
        return {'logits':logits,'states':torch.zeros((len(y),batch['trace'].shape[1],batch['trace'].shape[2],2)), 'slots':torch.zeros((len(y),batch['trace'].shape[1],batch['trace'].shape[2],3))}

def fake_worlds():
    w=types.ModuleType('experiments.avendi_y10.worlds')
    def panel(world,seed,split,depth,count,offset=0):
        y=(torch.arange(count*6)%2)
        return {'y':y,'trace':torch.zeros((count*6,2,1),dtype=torch.long)}
    def swaps(world,seed,split,depth,count,offset=0):
        y=torch.arange(count)%2; x={'y':y,'trace':torch.zeros((count,2,1),dtype=torch.long)}
        return x,x,1,0,-1,y,y
    w.panel=panel; w.swaps=swaps; return w

def test_evaluate_writes_replayable_predictions(tmp_path, monkeypatch):
    import experiments.avendi_y10 as package
    monkeypatch.setattr(package, 'worlds', fake_worlds(), raising=False)
    result=evaluation.evaluate(Tiny(),{'id':'Y10-register-dense-s7','world':'register','arm':'dense','seed':7,'updates':0},'dev',tmp_path,smoke=True)
    assert result['depths']['4']['accuracy']==1
    assert len(result['depths']['4']['family_outcomes'])==2
    replay=evaluation.replay(tmp_path)
    assert len(replay['files'])==1 and replay['files'][0]['scores']['d4']['accuracy']==1
    assert result['evidence']['sha256']==replay['files'][0]['sha256']

def test_replay_fails_on_missing_or_corrupt_evidence(tmp_path):
    import pytest
    with pytest.raises(FileNotFoundError): evaluation.replay(tmp_path)
    (tmp_path/'bad.npz').write_bytes(b'not npz')
    with pytest.raises(ValueError): evaluation.replay(tmp_path)
