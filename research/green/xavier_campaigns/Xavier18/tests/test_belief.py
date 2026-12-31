"""Independent checks of the finite world posterior and the information boundary."""
from pathlib import Path
import itertools,sys,unittest,copy
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"runtime"))
from belief18 import (RATES,N,BINS,unpack,byte,tables,history_partitions,
                      encode,prediction,truth_counts,bit_decision)
from protocol18 import ask,trial,PANELS
from experiments.meridian.extension import robustness,flip
from experiments.janus_unified.lessons import episode,teach

def brute(h,query):
    """No cached word table, mask transform, scatter or optimized partition routine."""
    source=(h[:,:8].numpy()>0).astype(np.int16)
    shown=(h[:,8:16].numpy()>0).astype(np.int16)
    assignments=np.array(list(itertools.permutations(range(8))))
    expected=source[:,assignments]
    equal=(expected==shown[:,None,:]).all(-1)
    allowed=np.ones(N,dtype=bool)
    for i in range(4,10):
        if h[i,18]>0:allowed&=equal[i]
        if h[i,18]<0:allowed&=~equal[i]
    prob=np.zeros(N)
    def visit(prefix,probability):
        if len(prefix)==5:
            likelihood=probability
            support=allowed.copy()
            for k in set(prefix):
                rows=[i for i,v in enumerate(prefix[:4]) if v==k]
                keep=equal[rows].all(0)
                if k!=prefix[4]:likelihood*=keep.mean()
                else:support&=keep
            prob[support]+=likelihood
        else:
            ks=list(range(max(prefix)+2))
            old=[sum(.25+.45**i for i,e in enumerate(reversed(prefix)) if e==k) for k in ks[:-1]]
            masses=old+[.75]
            for k,p in zip(ks,masses):visit(prefix+[k],probability*p/sum(masses))
    visit([0],1.)
    noisy=np.flatnonzero(h[10:,17].numpy())+10
    weights=np.zeros(N)
    for rate in RATES:
        obs=np.where(expected[noisy]==shown[noisy,None,:],1-rate,rate)
        weights+=obs.prod((0,2))
    prob*=weights
    prob/=prob.sum()
    val=(query.numpy()>0)[assignments]@(2**np.arange(8))
    return np.bincount(val,weights=prob,minlength=256)

class TestBelief(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
    def test_bijections(self):
        table,_,_=tables(torch.device("cpu"))
        self.assertEqual(table.shape,(256,N))
        self.assertTrue(torch.equal(byte(unpack(torch.arange(256))),torch.arange(256)))
        self.assertEqual(torch.unique(table[[1,2,4,8,16,32,64,128]].T,dim=0).size(0),N)
        check=unpack(table.long()[:,::37]).sum(-1)
        self.assertTrue(torch.all(check==unpack(torch.arange(256)).sum(-1)[:,None]))
        self.assertEqual(len(history_partitions()),52)
    def test_brute(self):
        for i,kind in enumerate(PANELS):
            t=trial(8100100+i,1,kind,15,"cpu")
            h,_=ask(t,budget=i%4)
            e=encode(h)
            p=prediction(e,t.query[:,:1])
            np.testing.assert_allclose(p[0,0].numpy(),brute(h[0],t.query[0,0]),atol=2e-6,rtol=3e-5)
            hists=truth_counts(e,t.query,t.target)
            rel=(e.scores()-e.scores().amax((1,2),keepdim=True)).exp()
            mass=(hists*rel[:,None]).sum((2,3))/(rel*e.histogram).sum((1,2))[:,None]
            torch.testing.assert_close(mass[:,0],p[:,0].gather(1,byte(t.target[:,:1]))[:,0],atol=1e-6,rtol=1e-4)
    def test_fixed_parity(self):
        for i,panel in enumerate(PANELS):
            seed=70012+i
            t=trial(seed,8,panel,30,"cpu")
            h,chosen=ask(t)
            old,pool,labels,q,y=episode(seed,8,panel)
            for j in range(3):teach(old,j,pool[:,j],labels[:,j])
            torch.testing.assert_close(h,flip(old,seed+100000,.30),rtol=0,atol=0)
            self.assertTrue(torch.equal(q,t.query) and torch.equal(y,t.target))
    def test_no_lookahead(self):
        t=trial(9701,6,"switch",15,"cpu")
        h,chosen=ask(t,"active")
        self.assertTrue((chosen.sort(1).values.diff(dim=1)>0).all())
        poison=copy.deepcopy(t)
        poison.target=1-poison.target
        poison.query=-poison.query
        poison.replies=-poison.replies
        row=torch.arange(len(h))[:,None]
        poison.replies[row,chosen]=t.replies[row,chosen]
        new,picks=ask(poison,"active")
        self.assertTrue(torch.equal(new,h) and torch.equal(chosen,picks))
    def test_normalized_and_consistent(self):
        for kind in ("bit","stuck","burst","paired"):
            t=trial(1907,4,"independent",30,"cpu",kind)
            h,_=ask(t)
            ev=encode(h)
            p=prediction(ev,t.query)
            torch.testing.assert_close(p.sum(-1),torch.ones_like(p[:,:,0]))
            self.assertTrue(torch.all(unpack(p.argmax(-1)).sum(-1)==(t.query>0).sum(-1)))
    def test_invalid_feedback(self):
        t=trial(100,1,"rare",0,"cpu")
        h,_=ask(t)
        h[:,4:6,18]=1
        with self.assertRaises(ValueError):encode(h)
    @unittest.skipUnless(torch.cuda.is_available(),"CUDA unavailable")
    def test_cpu_gpu_agreement(self):
        t=trial(900,10,"third",15,"cpu")
        h,_=ask(t)
        p=prediction(encode(h),t.query)
        p2=prediction(encode(h.cuda()),t.query.cuda()).cpu()
        torch.testing.assert_close(p,p2,rtol=1e-4,atol=5e-6)

if __name__=="__main__":unittest.main(verbosity=2)
